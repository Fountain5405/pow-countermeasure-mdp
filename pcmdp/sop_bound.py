"""SoP (MRL #146) revenue: the exact window, and an UPPER bound on the attacker, by race-level DP.

sop_revenue.py relaxes #146's window in the attacker's favour (the honest side counts as past the
window at its second block, `--honest-pass 2`), and its caps force a settlement. Its optimum is
therefore neither a lower nor an upper bound, and the relaxation is so generous that the optimum
exceeds alpha down to 0.30 (2026-11-22). This module removes both problems.

The exact honest window
-----------------------
In the exact game (sop_rules) the honest branch's weight past its first block, xh, grows by 1 + ph
at each honest block after the first, where ph counts the honest shares since the previous honest
block. So at every honest block arrival xh equals c, the number of honest objects (shares and blocks)
mined since the honest branch's first block, and the honest side passes the window at the first
honest block arrival with c >= 32. One counter c in 0..31 (31 = "at least 31") therefore tracks the
honest window exactly; sop_revenue needed the honest pending shares for that and gave up. With
`window="exact"` the model below is sop_revenue's state plus c, exact up to its caps and clamps.
`window="cap"` with honest_cap C < 32 lets the honest side pass at c + 1 >= C, a relaxation in the
attacker's favour (passing early only adds reveal options); `window="hpass"` is sop_revenue's
`--honest-pass` rule and `window="none"` drops the window (both for cross-checks).

Races and the backward pass
---------------------------
Every settlement (reveal, publish, give-up) returns to a race start R_q: no blocks since the fork,
x = pa = q, where q is the attacker's carried pending shares. Within a race every object moves the
state forward: blocks only increase a or h; an attacker share raises pa; an honest share lowers x at
the same pa (or, at a = h = 0 and x <= 0, joins the attacker's pending: pa + 1). So for a fixed rho
and fixed values of the race starts, all state values follow from ONE backward pass (a + h
descending, then pa descending, then x ascending, c descending), with the self-loops at the x_min
clamp solved in closed form. The few cycles of the lower model (the pa = p_max row, where an
attacker share moves x up at the same pa) are iterated to convergence within that row.

The objective is the attacker's share of main-chain blocks, g = E[att blocks]/E[all blocks]. For a
trial rho the per-settlement reward is (1 - rho) a for a reveal or publish and -rho h for a give-up,
and g > rho iff the long-run reward per settlement is positive. Counting time in settlements, the
races form a finite MDP on the race starts; one backward pass is one value-iteration step on it,
and min_q / max_q of (TV - V)(q) bracket its optimal gain (Odoni's bounds). So a run certifies the
SIGN of the gain at rho: "g < rho" once the upper bracket is below 0. Bisection on rho brackets g.

The over-paying boundary (bound="upper")
----------------------------------------
Transitions that leave the caps (a > a_max, h > h_max, x > x_max, pa > p_max) end the race with an
award and the attacker then picks ANY race start (the most valuable). The award is (1 - rho) B with
B = a' + (attacker objects the attacker can still mine while the race is winnable) / w:

  h' >= 1: a reveal needs x >= 0 (x = 0 with a won tie), and x is a +-1 walk (+1 per attacker
           object, -1 per honest object); attacker objects mined before the walk's last visit to
           >= 0 are g(x) (sop_mdp.award_tables, Sapirshtein-Sompolinsky-Zohar's over-paying MDP).
  h' == 0, a' >= 1: the attacker may publish at any time until the first honest block; F0(x)
           counts its objects until then plus g at the walk's value after that block.
  a' == h' == 0: before any block an honest share at x <= 0 joins the attacker (x stays); Faa(x).

Each attacker object is a block with probability 1/w independently of the walk, so objects / w is
the expected number of blocks. Every win pays at most (1 - rho) times the blocks it settles, a
give-up pays -rho h <= 0, and the next race starts from some R_q, whose value is at most the
largest; the race counts one settlement either way. So the award dominates every continuation from
the boundary, and for every rho below the true share the relaxed gain is >= the true gain >= 0:
the bisection root of the relaxed model is an UPPER bound on the attacker's share in the exact
game, for every policy (the caps tighten it as they grow; SSZ 2016, section 4.2 and Proposition 3).

Two further relaxations make the bound model monotone without a proof of monotonicity. At every
settlement the attacker may discard carried pending shares (keep any q' <= q; withholding a share
forever is a legal strategy), so the value of R_q is non-decreasing in q. The x_min clamp raises x
(a smaller deficit), which only adds options away from a = h = 0, and x never drops below 0 at
a = h = 0. The window is ignored inside the award (reveals allowed whenever x >= 0).

bound="lower" is sop_revenue's convention (hold is illegal at a cap: forced settlement; x and pa
are clamped), for cross-checks against sop_revenue + howard; its policies are judged by replay in
the exact game (exact_share), which is what they earn.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

try:  # numba makes a pass over 10^8-10^9 states take seconds; without it only tiny models are usable
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only where numba is missing
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda f: f

    prange = range

WINDOW = 32          # K - w objects past a branch's first block (sop_rules.WINDOW)
HOLD, PUBLISH, REVEAL, GIVE_UP = 0, 1, 2, 3
WMODES = {"none": 0, "hpass": 1, "exact": 2, "cap": 2}


# ---------------------------------------------------------------------------------------------
# Award tables (objects the attacker can still mine while a race is winnable)
# ---------------------------------------------------------------------------------------------

def award_g(alpha: float, lo: int, hi: int):
    """(p_ret, g) over x = lo..hi: p_ret(x) = P(the +-1 walk from x, up with probability alpha, is
    >= 0 at some t >= 1); g(x) = E[up-steps before the walk's last visit to >= 0]. Copied from
    monerosim studies/sop/scripts/sop_mdp.py award_tables (2026-10-28), unchanged."""
    if not 0 < alpha < 0.5:
        raise ValueError("award tables need 0 < alpha < 0.5")
    q = alpha / (1 - alpha)
    r = lambda y: 1.0 if y >= 0 else q ** (-y)
    B = max(-lo, 1) + max(600, int(np.ceil(40 / -np.log(q))))
    A = np.zeros((B, B)); b = np.zeros(B)
    c0 = alpha / (1 - 2 * alpha)
    A[0, 0] = 1 - alpha; A[0, 1] = -(1 - alpha); b[0] = alpha * (1 + c0)
    for i in range(1, B):
        x = -(i + 1)
        A[i, i] = 1.0; A[i, i - 1] = -alpha
        if i + 1 < B:
            A[i, i + 1] = -(1 - alpha)
        b[i] = alpha * r(x + 1)
    u = np.linalg.solve(A, b)
    xs = np.arange(lo, hi + 1)
    g = np.empty(len(xs)); p_ret = np.empty(len(xs))
    for j, x in enumerate(xs):
        if x >= 0:
            g[j] = alpha * (x + 1) / (1 - 2 * alpha) + u[0]
            p_ret[j] = 1.0 if x >= 1 else 2 * alpha
        else:
            g[j] = u[-x - 1]
            p_ret[j] = q ** (-x)
    return p_ret, g


def _g_of(alpha: float, lo: int, hi: int):
    """g(x) as a callable on lo..hi (vectorised lookup)."""
    _, g = award_g(alpha, lo, hi)
    return lambda x: g[np.asarray(x) - lo]


def award_phase0(alpha: float, w: int, lo: int, hi: int, margin: int = 800):
    """F0(x), x = lo..hi: E[attacker objects mined before the first honest block, plus g(x_T)] where
    x_T = x after that block (h = 0, a >= 1: the attacker may publish at any time before it).
    F0(x) = alpha (1 + F0(x+1)) + (1-alpha)(1-pb) F0(x-1) + (1-alpha) pb g(x-1), solved on a range
    widened by `margin` on both sides with asymptotic boundary values (checked by widening)."""
    pb = 1.0 / w
    L, U = lo - margin, hi + margin
    gt = _g_of(alpha, L - 1, U)
    n = U - L + 1
    A = np.zeros((3, n))  # banded: upper, diag, lower
    b = np.empty(n)
    ph = (1 - alpha) * pb
    obj0 = alpha / ph                                   # E[attacker objects in the phase]
    drift = (alpha - (1 - alpha) * (1 - pb)) / ph - 1   # E[x_T - x]
    slope = alpha / (1 - 2 * alpha)                     # g's slope for x >= 0
    _, gfull = award_g(alpha, 0, 0)
    u0 = gfull[0] - slope                               # g(x) = slope (x + 1) + u0 for x >= 0
    for i in range(n):
        x = L + i
        A[1, i] = 1.0
        b[i] = alpha + ph * gt(x - 1)
        if i + 1 < n:
            A[0, i + 1] = -alpha
        else:   # top: F0 linear (x_T >= 0 almost surely)
            b[i] += alpha * (obj0 + slope * (x + 1 + drift + 1) + u0)
        if i - 1 >= 0:
            A[2, i - 1] = -(1 - alpha) * (1 - pb)
        else:   # bottom: g(x_T) ~ 0, only the phase's own objects
            b[i] += (1 - alpha) * (1 - pb) * obj0
    from scipy.linalg import solve_banded
    F = solve_banded((1, 1), A, b)
    return F[lo - L: hi - L + 1]


def award_pre(alpha: float, w: int, lo: int, hi: int, margin: int = 800):
    """Faa(x), x = lo..hi (x >= 0 at a = h = 0): E[attacker objects mined while the race is still
    winnable] from a race start with no blocks. An attacker share: x + 1; an honest share: x - 1, or
    x stays if x <= 0 (it joins the attacker's pending); an attacker block: the object counts and
    the phase-0 race follows (F0(x+1)); an honest block: g(x-1)."""
    pb = 1.0 / w
    lo0 = max(lo, 0)
    U = hi + margin
    F0 = award_phase0(alpha, w, 0, U + 1, margin)
    gt = _g_of(alpha, -1, U)
    n = U - lo0 + 1
    A = np.zeros((3, n)); b = np.empty(n)
    pas, phs, pab, phb = alpha * (1 - pb), (1 - alpha) * (1 - pb), alpha * pb, (1 - alpha) * pb
    slope_top = None
    for i in range(n):
        x = lo0 + i
        A[1, i] = 1.0
        b[i] = pas + pab * (1 + F0[x + 1]) + phb * gt(x - 1)
        if i + 1 < n:
            A[0, i + 1] = -pas
        else:   # top: Faa(U+1) = Faa(U) + F0's slope there (the walk is far above 0)
            slope_top = F0[x + 1] - F0[x]
        if x <= 0:
            A[1, i] -= phs            # x stays: honest share joins the attacker's pending
        elif i - 1 >= 0:
            A[2, i - 1] = -phs
    # top boundary: Faa(U+1) ~ Faa(U) + slope; fold into the last row as Faa(U+1) = Faa(U) + s
    A[1, n - 1] -= pas
    b[n - 1] += pas * slope_top
    from scipy.linalg import solve_banded
    F = solve_banded((1, 1), A, b)
    out = np.empty(hi - lo + 1)
    for x in range(lo, hi + 1):
        out[x - lo] = F[max(x, 0) - lo0]
    return out


# ---------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------

@dataclass
class BoundSoP:
    alpha: float
    w: int = 16
    a_max: int = 8
    h_max: int = 8
    x_min: int = -48
    x_max: int = 48
    p_max: int = 48
    ties: str = "v9"            # "v9" (the higher tip, then the hash) or "honest" (ties to the honest chain)
    window: str = "exact"       # "exact", "cap" (honest_cap), "hpass" (honest_pass), "none"
    honest_cap: int = WINDOW    # window="cap": the honest side passes at c + 1 >= honest_cap
    honest_pass: int = 2        # window="hpass": sop_revenue's --honest-pass
    bound: str = "upper"        # "upper" (over-paying boundary) or "lower" (sop_revenue's caps)
    shape: tuple = field(init=False)

    def __post_init__(self):
        if self.ties not in ("v9", "honest"):
            raise ValueError("ties must be 'v9' or 'honest'")
        if self.window not in WMODES:
            raise ValueError("window must be exact, cap, hpass or none")
        if self.bound not in ("upper", "lower"):
            raise ValueError("bound must be upper or lower")
        if self.p_max > self.x_max:
            raise ValueError("p_max must be <= x_max (a race start has x = pa)")
        if self.window == "exact":
            self.honest_cap = WINDOW
        if not 1 <= self.honest_cap <= WINDOW:
            raise ValueError("honest_cap must be in 1..32")
        self.wmode = WMODES[self.window]
        self.nc = self.honest_cap if self.wmode == 2 else 1
        self.nt = 2 if self.ties == "v9" else 1
        self.nx = self.x_max - self.x_min + 1
        self.k0 = WINDOW if self.window == "none" else 0
        self.shape = (self.a_max + 1, self.h_max + 1, WINDOW + 1, self.nc, self.nx, self.p_max + 1, self.nt)
        self.upper = self.bound == "upper"
        if self.upper:
            if not 0 < self.alpha < 0.5:
                raise ValueError("the upper bound needs 0 < alpha < 0.5")
            if self.p_max != self.x_max:
                raise ValueError("the upper model needs p_max == x_max (race starts have x = pa <= x_max, "
                                 "and a reveal's carry can reach x_max)")
            hi = self.x_max + 1
            self.pR, self.gH = (v.astype(np.float64) for v in award_g(self.alpha, self.x_min, hi))
            self.F0 = award_phase0(self.alpha, self.w, self.x_min, hi)
            self.Faa = award_pre(self.alpha, self.w, self.x_min, hi)
        else:
            z = np.zeros(self.nx + 1)
            self.gH = self.pR = self.F0 = self.Faa = z

    # -- state validity (the kernel uses the same rules) --
    def k_values(self, a, h):
        if self.wmode == 0 or (self.wmode == 1 and h >= self.honest_pass):
            return [WINDOW]
        pre = [0] if a <= 1 else list(range(a - 1, WINDOW))
        return pre + [WINDOW]

    def c_values(self, h, k):
        if self.wmode != 2 or h == 0 or k == WINDOW:
            return [0]
        return list(range(h - 1, self.nc)) if h - 1 < self.nc else []

    def n_states(self) -> int:
        n = 0
        for a in range(self.a_max + 1):
            for h in range(self.h_max + 1):
                for k in self.k_values(a, h):
                    n += len(self.c_values(h, k))
        return n * self.nx * (self.p_max + 1) * self.nt

    def start_index(self, q: int):
        return (0, 0, self.k0, 0, q - self.x_min, q, 0)


@njit(cache=True)
def _award(a2, h2, x2, rho, w, x_min, gH, pR, F0, Faa, Emax):
    """The over-paying boundary (module docstring). h2 >= 1: SSZ's award, with the attacker's a2
    blocks credited only on paths where the walk returns to >= 0 (probability pR) and the h2 honest
    blocks charged on the others (a reveal is then impossible: the attacker can only give up)."""
    i = x2 - x_min
    if h2 >= 1:
        return (1.0 - rho) * (pR[i] * a2 + gH[i] / w) - rho * (1.0 - pR[i]) * h2 + Emax
    if a2 >= 1:
        return (1.0 - rho) * (a2 + F0[i] / w) + Emax
    return (1.0 - rho) * Faa[i] / w + Emax


@njit(cache=True)
def _state(V, pol, store, a, h, k, c, t, pa, xi, E, Emax, gH, pR, F0, Faa, alpha, w, rho,
           a_max, h_max, x_min, x_max, p_max, nc, upper, wmode, hpass, v9, nt):
    """Value of one state given its successors' values (the pa = p_max row of the lower model reads
    the stale V(x+1) and is iterated by the caller)."""
    pb = 1.0 / w
    p_as = alpha * (1 - pb); p_hs = (1 - alpha) * (1 - pb); p_ab = alpha * pb; p_hb = (1 - alpha) * pb
    x = x_min + xi
    best = -1e300; act = -1
    tw = 0
    if v9 and (a > h or (a == h and t == 1)):
        tw = 1
    passed = k == 32
    # upper model, h >= 1: pa = p_max means "at least p_max" (pa then matters only through the
    # window increment and the reveal's carry, both read as for an unbounded pile: in the attacker's
    # favour, and exact once p_max >= max(31, x_max))
    pa_eff = pa
    if upper and h >= 1 and pa == p_max:
        pa_eff = 1000000
    if a >= 1 and h >= 1 and passed and (x > 0 or (x == 0 and tw == 1)):
        q = min(pa_eff, x - 1 + tw)
        if q < 0:
            q = 0
        v = (1.0 - rho) * a + E[q]
        if v > best:
            best = v; act = 2
    if a >= 1 and h == 0:
        v = (1.0 - rho) * a + E[pa]
        if v > best:
            best = v; act = 1
    if a >= 1 or h >= 1:
        v = -rho * h + E[0]
        if v > best:
            best = v; act = 3
    if upper or (a < a_max and h < h_max):
        R = 0.0; pself = 0.0
        # attacker share
        x2 = x + 1; pa2 = pa + 1
        if upper and (x2 > x_max or (h == 0 and pa2 > p_max)):
            R += p_as * _award(a, h, x2, rho, w, x_min, gH, pR, F0, Faa, Emax)
        elif upper:
            if pa2 > p_max:
                pa2 = p_max
            R += p_as * V[a, h, k, c, x2 - x_min, pa2, t]
        else:
            if x2 > x_max:
                x2 = x_max
            if pa2 > p_max:
                pa2 = p_max
            if x2 == x and pa2 == pa:
                pself += p_as
            else:
                R += p_as * V[a, h, k, c, x2 - x_min, pa2, t]
        # honest share
        if a == 0 and h == 0 and x <= 0:
            pa2 = pa + 1
            if pa2 > p_max:
                if upper:
                    R += p_hs * _award(0, 0, x, rho, w, x_min, gH, pR, F0, Faa, Emax)
                else:
                    pself += p_hs
            else:
                R += p_hs * V[a, h, k, c, xi, pa2, t]
        else:
            x2 = x - 1
            if x2 < x_min:
                x2 = x_min
            c2 = c
            if wmode == 2 and h >= 1 and k < 32 and c + 1 < nc:
                c2 = c + 1
            if x2 == x and c2 == c:
                pself += p_hs
            else:
                R += p_hs * V[a, h, k, c2, x2 - x_min, pa, t]
        # attacker block
        a2 = a + 1; x2 = x + 1
        k2 = k
        if k < 32 and a >= 1:
            k2 = k + 1 + pa_eff
            if k2 > 32:
                k2 = 32
        c2 = c
        if k2 == 32:
            c2 = 0
        if upper and (a2 > a_max or x2 > x_max):
            R += p_ab * _award(a2, h, x2, rho, w, x_min, gH, pR, F0, Faa, Emax)
        else:
            if x2 > x_max:
                x2 = x_max
            for t2 in range(nt):
                R += p_ab / nt * V[a2, h, k2, c2, x2 - x_min, 0, t2]
        # honest block
        h2 = h + 1; x2 = x - 1
        if x2 < x_min:
            x2 = x_min
        k2 = k; c2 = 0
        if k < 32:
            if wmode == 2:
                if h >= 1:
                    if c + 1 >= nc:
                        k2 = 32
                    else:
                        c2 = c + 1
            elif wmode == 1:
                if h2 >= hpass:
                    k2 = 32
        if upper and h2 > h_max:
            R += p_hb * _award(a, h2, x2, rho, w, x_min, gH, pR, F0, Faa, Emax)
        else:
            for t2 in range(nt):
                R += p_hb / nt * V[a, h2, k2, c2, x2 - x_min, pa, t2]
        v = R / (1.0 - pself)
        if v > best or act < 0:
            best = v; act = 0
    V[a, h, k, c, xi, pa, t] = best
    if store:
        pol[a, h, k, c, xi, pa, t] = act
    return best


@njit(cache=True, parallel=True)
def race_pass(V, pol, store, E, Emax, gH, pR, F0, Faa, alpha, w, rho, a_max, h_max, x_min, x_max, p_max,
              nc, upper, wmode, hpass, v9, nt, k0, row_tol):
    """One backward pass: every state's value given the race-start values E (the exits)."""
    nx = x_max - x_min + 1
    for s in range(a_max + h_max, -1, -1):
        for a in range(min(s, a_max), -1, -1):
            h = s - a
            if h > h_max:
                continue
            for kt in prange(33 * nt):
                k = kt // nt; t = kt % nt
                # valid k
                if a == 0 and h == 0:
                    if k != k0:
                        continue
                elif wmode == 0 or (wmode == 1 and h >= hpass):
                    if k != 32:
                        continue
                elif k < 32:
                    if a <= 1 and k != 0:
                        continue
                    if a >= 2 and k < a - 1:
                        continue
                # valid c
                c_lo = 0; c_hi = 0
                if wmode == 2 and h >= 1 and k < 32:
                    c_lo = h - 1; c_hi = nc - 1
                for c in range(c_hi, c_lo - 1, -1):
                    for pa in range(p_max, -1, -1):
                        if pa == p_max and (not upper or h >= 1):
                            # the top row: an attacker share moves x up at the same pa; iterate
                            for it in range(100000):
                                delta = 0.0
                                for xi in range(nx):
                                    old = V[a, h, k, c, xi, pa, t]
                                    new = _state(V, pol, store, a, h, k, c, t, pa, xi, E, Emax, gH, pR, F0, Faa,
                                                 alpha, w, rho, a_max, h_max, x_min, x_max, p_max, nc, upper,
                                                 wmode, hpass, v9, nt)
                                    d = abs(new - old)
                                    if d > delta:
                                        delta = d
                                if delta <= row_tol:
                                    break
                        else:
                            for xi in range(nx):
                                _state(V, pol, store, a, h, k, c, t, pa, xi, E, Emax, gH, pR, F0, Faa, alpha, w,
                                       rho, a_max, h_max, x_min, x_max, p_max, nc, upper, wmode, hpass, v9, nt)
    out = np.empty(p_max + 1)
    for q in range(p_max + 1):
        out[q] = V[0, 0, k0, 0, q - x_min, q, 0]
    return out


def solve_rho(m: BoundSoP, rho: float, V=None, Vreg=None, max_passes: int = 400, tol: float = 1e-13,
              store_policy: bool = False, verbose: bool = False):
    """Value iteration on the race starts at a fixed rho. Returns a dict with the bracket [lo, hi] on
    the optimal gain per settlement (its sign certifies g vs rho), the passes, and the arrays (for
    warm starts). Stops as soon as the bracket excludes 0, or when it is narrower than tol."""
    if V is None:
        V = np.zeros(m.shape)
    pol = np.zeros(m.shape if store_policy else (1, 1, 1, 1, 1, 1, 1), dtype=np.int8)
    if Vreg is None:
        Vreg = np.zeros(m.p_max + 1)
    lo = hi = float("nan")
    t0 = time.time()
    for n in range(1, max_passes + 1):
        E = np.maximum.accumulate(Vreg) if m.upper else Vreg.copy()
        TV = race_pass(V, pol, store_policy, E, float(E.max()), m.gH, m.pR, m.F0, m.Faa, m.alpha, m.w, rho,
                       m.a_max, m.h_max, m.x_min, m.x_max, m.p_max, m.nc, m.upper, m.wmode, m.honest_pass,
                       m.ties == "v9", m.nt, m.k0, 1e-14)
        diff = TV - Vreg
        if m.upper:   # with discarding, a race start is worth its best smaller carry too
            TV = np.maximum.accumulate(TV)
            diff = TV - Vreg
        lo, hi = float(diff.min()), float(diff.max())
        Vreg = TV - TV[0]
        if verbose:
            print(f"  rho {rho:.8f} pass {n}: gain in [{lo:.3e}, {hi:.3e}] ({time.time() - t0:.0f} s)", flush=True)
        if lo > 0 or hi < 0 or hi - lo < tol:
            break
    return {"rho": rho, "lo": lo, "hi": hi, "passes": n, "V": V, "Vreg": Vreg, "pol": pol,
            "sign": 1 if lo > 0 else (-1 if hi < 0 else 0), "s": time.time() - t0}


def bisect_share(m: BoundSoP, lo: float, hi: float, tol: float = 1e-6, verbose: bool = False, **kw):
    """Bracket the model's optimal share by bisection on rho. Returns (lo, hi, log). hi only ever
    moves to a rho where the gain is certified < 0, so the model's share is < hi (the upper bound
    is certified). An undecided step (sign 0: the gain's bracket shrank below tol around 0) moves
    lo, so lo is certified only if no step in the log has sign 0."""
    V = Vreg = None
    log = []
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        r = solve_rho(m, mid, V=V, Vreg=Vreg, verbose=verbose, **kw)
        V, Vreg = r["V"], r["Vreg"]
        log.append({k: r[k] for k in ("rho", "lo", "hi", "passes", "sign", "s")})
        if r["sign"] < 0:
            hi = mid
        else:
            lo = mid
    return lo, hi, log


# ---------------------------------------------------------------------------------------------
# Replay in the exact game (lower model policies)
# ---------------------------------------------------------------------------------------------

def from_exact(m: BoundSoP, s, t: int = 0):
    """Model index of an exact sop_rules state (a, D, xa, pa, h, xh, ph) with tie bit t."""
    a, D, xa, pa, h, xh, ph = s
    a_, h_ = min(a, m.a_max), min(h, m.h_max)
    passed = max(xa, xh) >= WINDOW
    c = 0
    if m.wmode == 0:
        k = WINDOW
    elif m.wmode == 1:
        k = WINDOW if (passed or h >= m.honest_pass) else (0 if a_ <= 1 else max(xa, a_ - 1))
    else:
        # with honest_cap C < 32 the model's honest side passed at the first honest block whose
        # weight past the first block (xh) reached C
        if passed or (h >= 2 and xh >= m.nc):
            k = WINDOW
        else:
            k = 0 if a_ <= 1 else max(xa, a_ - 1)
            if h >= 1:
                c = min((xh if h >= 2 else 0) + ph, m.nc - 1)
                c = max(c, h_ - 1) if h_ - 1 < m.nc else m.nc - 1
    x = max(m.x_min, min(m.x_max, D + pa - ph))
    return (a_, h_, k, c, x - m.x_min, min(pa, m.p_max), t if m.nt == 2 else 0)


def exact_share(m: BoundSoP, pol, objects: int, seed: int = 1) -> dict:
    """The attacker's share under `pol` in the exact SoP game (sop_rules, no caps, the true window).
    Forbidden actions become hold, as in sop_revenue.exact_share."""
    from pcmdp import sop_rules as M

    caps = M.Caps(a_max=10 ** 9, h_max=10 ** 9, d_max=10 ** 9, p_max=10 ** 9, deficit=10 ** 9)
    rng = np.random.default_rng(seed)
    events = rng.choice(4, size=objects, p=np.array(M.event_probs(m.alpha)))
    coins = rng.integers(0, 2, size=objects)
    s, t = M.START, 0
    ra = rh = reveals = 0
    for e, coin in zip(events, coins):
        is_att, is_blk = M.EVENTS[e]
        s = M.event(s, is_att, is_blk, caps, honest_shares=True)
        if is_blk and m.nt == 2:
            t = int(coin)
        a, D, xa, pa, h, xh, ph = s
        if a == 0 and h == 0:
            continue
        act = int(pol[from_exact(m, s, t)])
        tie = m.ties == "v9" and (a > h or (a == h and t == 1))
        lead = D + pa - ph
        ok = a >= 1 and h >= 1 and M.past_window(s) and (lead > 0 or (lead == 0 and tie))
        if act == REVEAL and not ok:
            act = HOLD
        if act == PUBLISH and not (a >= 1 and h == 0):
            act = HOLD
        if act == REVEAL:
            s, got, _ = M.do_reveal(s, True, tie_win=tie)
            ra += got; reveals += 1; t = 0
        elif act == PUBLISH:
            s, got, _ = M.do_publish(s, True)
            ra += got; t = 0
        elif act == GIVE_UP:
            s, _, lost = M.do_give_up(s, True)
            rh += lost; t = 0
    return {"objects": objects, "attacker_blocks": ra, "honest_blocks": rh, "reveals": reveals,
            "share": ra / (ra + rh) if ra + rh else float("nan")}


def main(argv=None) -> int:
    import argparse
    import json
    import sys

    p = argparse.ArgumentParser(description="SoP revenue with the exact window: certified upper bound "
                                            "(or lower-model policy) by race-level DP; one JSON line.")
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--a-max", type=int, default=8)
    p.add_argument("--h-max", type=int, default=8)
    p.add_argument("--x-min", type=int, default=-48)
    p.add_argument("--x-max", type=int, default=48)
    p.add_argument("--p-max", type=int, default=48)
    p.add_argument("--ties", choices=["v9", "honest"], default="v9")
    p.add_argument("--window", choices=["exact", "cap", "hpass", "none"], default="exact")
    p.add_argument("--honest-cap", type=int, default=WINDOW)
    p.add_argument("--honest-pass", type=int, default=2)
    p.add_argument("--bound", choices=["upper", "lower"], default="upper")
    p.add_argument("--mode", choices=["bisect", "certify"], default="bisect",
                   help="bisect: bracket the model's share; certify: only the sign of the gain at rho = alpha")
    p.add_argument("--lo", type=float, default=None)
    p.add_argument("--hi", type=float, default=None)
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--max-passes", type=int, default=400)
    p.add_argument("--exact-objects", type=int, default=0, help="lower model: replay its policy in the exact game")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--save-policy")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    m = BoundSoP(args.alpha, a_max=args.a_max, h_max=args.h_max, x_min=args.x_min, x_max=args.x_max,
                 p_max=args.p_max, ties=args.ties, window=args.window, honest_cap=args.honest_cap,
                 honest_pass=args.honest_pass, bound=args.bound)
    out = {"model": "sop_bound", **vars(args), "states": m.n_states(), "dense": int(np.prod(m.shape)),
           "numba": HAVE_NUMBA}
    t0 = time.time()
    if args.mode == "certify":
        r = solve_rho(m, args.alpha, max_passes=args.max_passes, verbose=args.verbose)
        out.update({"rho": args.alpha, "gain_lo": r["lo"], "gain_hi": r["hi"], "passes": r["passes"],
                    "sign": r["sign"],
                    "verdict": {1: "share > alpha (profitable in this model)",
                                -1: "share < alpha (unprofitable in this model)",
                                0: "undecided"}[r["sign"]]})
    else:
        # honest mining earns alpha in every model here, so the share is >= alpha; at rho = 1 the gain
        # is negative (no reward, give-ups cost)
        lo = args.lo if args.lo is not None else max(0.0, args.alpha - 0.001)
        hi = args.hi if args.hi is not None else 1.0
        lo, hi, log = bisect_share(m, lo, hi, tol=args.tol, max_passes=args.max_passes, verbose=args.verbose)
        out.update({"share_lo": lo, "share_hi": hi, "steps": log})
        if args.exact_objects or args.save_policy:
            r = solve_rho(m, hi, max_passes=args.max_passes, store_policy=True)
            if args.save_policy:
                np.savez_compressed(args.save_policy, policy=r["pol"], args=json.dumps(vars(args)))
            if args.exact_objects:
                out["exact_window"] = exact_share(m, r["pol"], args.exact_objects, seed=args.seed)
    out["solve_s"] = round(time.time() - t0, 1)
    json.dump(out, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
