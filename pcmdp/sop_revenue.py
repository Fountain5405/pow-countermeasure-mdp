"""SoP (MRL #146) for the revenue objective: the attacker's share of main-chain blocks.

The disruption model (sop_tight.py) needs only "has the attacker a block"
and the honest blocks up to min_depth. Revenue needs both block counts at
settlement: a reveal or a publish adds the attacker's a blocks to the main
chain, a give-up the honest h. The state is sop_tight's under MRL #146's
reading (own pending shares count, honest shares on the fork point, q_max 0)
with the counts made explicit:

  a, h  blocks since the fork, each up to a cap (a_max, h_max); at a cap the
        attacker must settle (reveal if accepted, publish, or give up), so a
        capped optimum is a lower bound in the caps, as in SSZ's bounded MDP;
  k     the window state (below);
  x     the attacker's object lead D + pa - ph, clamped to [x_min, x_max];
  pa    the attacker's pending shares, up to p_max;
  t     the tie bit (as sop_tight's "deterministic"; under "v9" the block lead
        is a - h, exact here, so only the hash bit is needed).

The honest pending shares are not kept: under "count" with honest shares a
reveal is accepted iff x > 0 (or x = 0 with a won tie), and the honest
shares enter only through x. sop_tight at q_max 0 is the same reduction
(stubborn_check: q_max 0 equals q_max 48 to 1e-13, 2026-11-21).

The window (no reveal until a branch has 32 objects of weight past its first
block, either_window) is what the disruption model could ignore and this one
cannot: it is SoP's defence against shallow races. Tracking both sides'
window weights exactly needs the honest pending shares and multiplies the
states by about 10^5. `window` chooses a relaxation, each in the attacker's
favour:

  "none"      no window: every reveal the scores allow;
  "attacker"  the attacker's side exactly (k = its weight past its first
              block, capped at 32; k = 32 means past the window) and the
              honest side optimistically: past the window as soon as the
              honest branch has a second block (its weight past the first
              block can reach 32 only then).

`honest_pass` (2026-11-21, default 2) is the honest block count at which
"attacker" counts the honest side past the window. Only 2 is a relaxation;
3 or 4 are heuristics (the honest side passes with about 30 objects of
weight per two blocks), which may yield policies that rely less on reveals
the true window forbids. Whatever model a policy comes from, its replay in
the exact game is what it earns.

The model's optimum is therefore an optimistic estimate of the attacker's
revenue (the window relaxation; the caps and the x clamp act both ways and
are checked by widening them). exact_share runs the optimal policy in the
exact game with the true window: what that attacker really earns, a lower
bound on the optimum. Together they bracket the optimal attacker.

`announce` (2026-12-04, off by default; with it off the tables are those of
commit 182f012) adds a reveal inside the window, which neither window choice
has. Inside the window #146 scores a fork subjectively (sections 3.4 and
5.1, Tables 3-5): shares embedded in the attacker's blocks past its first
count if the attacker announces them level by level ahead of the blocks.
While the honest branch has one block, the attacker's subjective lead is
k - u, with one more state variable:

  u     the honest fork-point shares that the honest first block embeds and
        the attacker's first block does not: 0..31, and 32 (U_OUT) for "this
        model accepts no in-window reveal" (32 or more such shares, or the
        honest first block came before the attacker's; see the limits).
        Kept only where h <= 1 and k < 32; every race starts with u = 0.

Under hold: an honest share before either first block adds 1 to u if the
attacker holds that slot privately (x > 0: the share does not join the
attacker's pending shares; `shared` is the other case); an honest share
after the attacker's first block and before the honest one adds 1; an honest
block with a = 0 sets u = 32; shares after the honest first block leave u
(the honest pending shares score nothing, as do the attacker's first block's
own shares); u is dropped at the honest second block and when k reaches 32.

The in-window reveal is the REVEAL action in the states with h = 1, a >= 1
and k < 32, where the ordinary reveal is never legal. It is legal iff k > u,
or k = u with a won tie (tie_win: under "v9" more blocks, so a >= 2, or
a = 1 with u = 0 and the hash bit, a win that needs no announcement). It
settles the attacker's a blocks and starts the next race as a publish does
(all pa stay private, x = pa). Shadow's per-node decision records agree with
"k > u at h = 1" (135 decisions in 65 forks) and with the tie going to the
taller chain (one fork), 2026-12-04; the equal-height hash tie at a = 1 is
#146's text and was not seen there, so `match_tie` = False removes it alone
(the tie at a >= 2 and the ties past the window stay).

Limits of this first version. In the attacker's favour:
  - #146's d-second gaps between the announcements of successive levels are
    free: the attacker neither waits nor risks an honest block during them;
  - the announcements are taken to reach every node (#146 section 2.3 does
    not relay alternate shares; the Shadow attacker sends them itself).
Against the attacker (each removes something #146 allows):
  - an honest share within d of its block scores nothing in #146 and counts
    in u here;
  - only h = 1: no in-window reveal once the honest branch has a second
    block;
  - no in-window reveal when the honest first block came before the
    attacker's (u = 32). In #146 only the attacker's first block is then
    late, and its later blocks still score;
  - the attacker cannot publish its fork-point shares. They score nothing in
    the window and each costs one u when an honest share takes its slot;
  - the pending shares stay private at an in-window reveal.
Neither way: every object weighs 1, so per-height difficulty differences
are ignored (they decided one exact tie in the Shadow records).
So the option's optimum is an estimate, not a bound. exact_share replays an
announce policy in the exact game with the true window and this same
in-window rule (u is tracked beside the exact state); that number is what
the policy earns under the rule, with the first two limits still in it.
u multiplies the states on its slices by 33: 2,710,500 states where 182f012
has 89,700 (caps 3, x in [-12, 12], p_max 12). That is beyond howard's LU
(no result in 3 minutes, 2026-12-04); ratio_vi.solve_tables_vi (--solver vi)
solves it by sweeps.

The objective is the ratio g = E[attacker main-chain blocks] / E[main-chain
blocks], solved by howard.solve_tables with r = attacker blocks and d = all
blocks settled by a transition.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .sop_tight import ACTION_NAMES, GIVE_UP, HOLD, PUBLISH, REVEAL, profile  # noqa: F401

WINDOW = 32      # sop_rules.WINDOW: K - w objects past a branch's first block
U_OUT = WINDOW   # announce: the value of u at which no in-window reveal can be accepted (k < WINDOW)


@dataclass
class RevenueSoP:
    alpha: float
    w: int = 16
    a_max: int = 12
    h_max: int = 12
    x_min: int = -48
    x_max: int = 48
    p_max: int = 48
    ties: str = "v9"          # "honest", "deterministic" (#146 of 2026-11-18) or "v9" (of 2026-11-20)
    window: str = "attacker"  # "none" or "attacker" (see the module docstring)
    honest_pass: int = 2      # "attacker": the honest side counts as past the window at this many blocks
    announce: bool = False    # in-window reveals by share announcement (state u; see the module docstring)
    match_tie: bool = True    # announce: the in-window hash tie at a = 1 (u = 0) is a win

    def __post_init__(self):
        if self.ties not in ("honest", "deterministic", "v9"):
            raise ValueError("ties must be 'honest', 'deterministic' or 'v9'")
        if self.window not in ("none", "attacker"):
            raise ValueError("window must be 'none' or 'attacker'")
        if self.announce and self.window == "none":
            raise ValueError("announce needs window='attacker' (window='none' has no in-window states)")
        self.nt = 1 if self.ties == "honest" else 2
        # the valid (a, h, k) triples; k = WINDOW is "past the window"
        tri = []
        for a in range(self.a_max + 1):
            for h in range(self.h_max + 1):
                if self.window == "none" or h >= self.honest_pass:
                    ks = [WINDOW]
                elif a <= 1:
                    ks = [0]                           # nothing past the attacker's first block yet
                else:
                    ks = range(a - 1, WINDOW + 1)      # each block past the first weighs at least 1
                tri += [(a, h, k) for k in ks]
        self.tri = np.array(tri, dtype=np.int64).reshape(-1, 3)
        self.tri_index = np.full((self.a_max + 1, self.h_max + 1, WINDOW + 1), -1, dtype=np.int64)
        self.tri_index[self.tri[:, 0], self.tri[:, 1], self.tri[:, 2]] = np.arange(len(self.tri))
        self.tri_u = np.zeros(len(self.tri), dtype=np.int64)
        if self.announce:
            # a triple with h <= 1 and k < WINDOW becomes U_OUT + 1 consecutive rows, one per u;
            # tri_index points at its u = 0 row, so index(...) without u is unchanged in meaning
            reps = np.where(self._has_u(self.tri[:, 1], self.tri[:, 2]), U_OUT + 1, 1)
            first = np.cumsum(reps) - reps
            self.tri_index[self.tri[:, 0], self.tri[:, 1], self.tri[:, 2]] = first
            self.tri_u = np.arange(reps.sum()) - np.repeat(first, reps)
            self.tri = np.repeat(self.tri, reps, axis=0)
        self.k0 = WINDOW if self.window == "none" else 0
        self.nx, self.np_ = self.x_max - self.x_min + 1, self.p_max + 1
        self.n = len(self.tri) * self.nx * self.np_ * self.nt

    @staticmethod
    def _has_u(h, k):
        return (np.asarray(h) <= 1) & (np.asarray(k) < WINDOW)

    def index(self, a, h, k, x, pa, t=0, u=0):
        """u is used only with announce and only where the state has it (h <= 1, k < WINDOW)."""
        tri = self.tri_index[a, h, k]
        if self.announce:
            tri = tri + np.where((tri >= 0) & self._has_u(h, k), u, 0)
        return ((tri * self.nx + (np.asarray(x) - self.x_min)) * self.np_ + pa) * self.nt + t

    def decode(self, idx):
        """(a, h, k, x, pa, t)."""
        idx = np.asarray(idx)
        t = idx % self.nt; idx = idx // self.nt
        pa = idx % self.np_; idx = idx // self.np_
        x = idx % self.nx + self.x_min
        tri = self.tri[idx // self.nx]
        return tri[..., 0], tri[..., 1], tri[..., 2], x, pa, t

    def decode_u(self, idx):
        """u of each state (0 where the state has none, and always without announce)."""
        return self.tri_u[np.asarray(idx) // (self.nt * self.np_ * self.nx)]

    @property
    def start(self) -> int:
        return int(self.index(0, 0, self.k0, 0, 0))

    def tie_win(self, a, h, t):
        a, h, t = np.asarray(a), np.asarray(h), np.asarray(t)
        if self.ties == "deterministic":
            return t == 1
        if self.ties == "v9":
            return (a > h) | ((a == h) & (t == 1))
        return np.zeros(np.broadcast(a, h, t).shape, bool)

    def accept(self, a, h, k, x, t):
        return (a >= 1) & (h >= 1) & (k == WINDOW) & ((x > 0) | ((x == 0) & self.tie_win(a, h, t)))

    def accept_in_window(self, a, h, k, u, t):
        """announce: the in-window reveal, one honest block against the attacker's announced weight."""
        tie = self.tie_win(a, h, t) & ((np.asarray(a) >= 2) | self.match_tie)
        return (a >= 1) & (h == 1) & (k < WINDOW) & ((k > u) | ((k == u) & tie))

    def tables(self):
        """P (list of csr, one per action), r, d, legal (arrays actions x n)."""
        t0 = time.time()
        n = self.n
        a, h, k, x, pa, t = self.decode(np.arange(n))
        clamp = lambda v: np.clip(v, self.x_min, self.x_max)
        al, pb = self.alpha, 1.0 / self.w
        can_hold = (a < self.a_max) & (h < self.h_max)
        a1, h1 = np.minimum(a + 1, self.a_max), np.minimum(h + 1, self.h_max)
        # an honest share before either side's first block also fits the attacker's rival first block
        # (its slot free: ph >= pa, which with D = 0 is x <= 0); sop_tight's honest_shares
        shared = ((h == 0) & (a == 0) & (x <= 0)).astype(int)
        # the window: an attacker block past its first adds 1 + pa to k; an honest second block
        # passes the window (relaxed); k = WINDOW stays
        if self.window == "none":
            k_att = k_hon = k
        else:
            k_att = np.where(a >= 1, np.minimum(k + 1 + pa, WINDOW), k)
            k_hon = np.where(h + 1 >= self.honest_pass, WINDOW, k)
        coins = [(0, 1.0)] if self.nt == 1 else [(0, 0.5), (1, 0.5)]   # a block redraws the tie bit
        # announce: u after an honest share (u_hs) and after an honest block (u_hb); the attacker's
        # objects leave it. index() drops u where the next state has none (h = 2 or k = WINDOW)
        u = u_hs = u_hb = 0
        if self.announce:
            u = self.decode_u(np.arange(n))
            u_hs = np.where((h == 0) & ((a >= 1) | (shared == 0)), np.minimum(u + 1, U_OUT), u)
            u_hb = np.where((h == 0) & (a == 0), U_OUT, u)
        nxt = [
            (self.index(a, h, k, clamp(x + 1), np.minimum(pa + 1, self.p_max), t, u), al * (1 - pb)),
            (self.index(a, h, k, clamp(x - 1 + shared), np.minimum(pa + shared, self.p_max), t, u_hs),
             (1 - al) * (1 - pb)),
        ]
        for tb, pz in coins:
            nxt.append((self.index(a1, h, k_att, clamp(x + 1), 0, tb, u), al * pb * pz))
            nxt.append((self.index(a, h1, k_hon, clamp(x - 1), pa, tb, u_hb), (1 - al) * pb * pz))
        rows = np.arange(n)
        cols = np.concatenate([np.where(can_hold, c, rows) for c, _ in nxt])
        vals = np.concatenate([np.broadcast_to(p, (n,)) for _, p in nxt])
        P_hold = csr_matrix((vals, (np.concatenate([rows] * len(nxt)), cols)), shape=(n, n))
        P_hold.sum_duplicates()
        P_hold.eliminate_zeros()
        zeros = np.zeros(n, dtype=np.int64)
        k0 = np.full(n, self.k0)
        # a reveal publishes the pending shares it needs and keeps pa' = min(pa, x - 1) private, one
        # more with a won tie (sop_tight's carry); a publish keeps all pa (the honest shares on the
        # old fork point drop); a give-up adopts the honest tip and its shares, level (q_max 0)
        pa_r = np.clip(np.minimum(pa, x - 1 + self.tie_win(a, h, t).astype(int)), 0, None)
        if self.announce:
            # an in-window reveal announces embedded shares only: all pa stay private, as in a publish
            pa_r = np.where((a >= 1) & (h == 1) & (k < WINDOW), pa, pa_r)
        one = lambda to: csr_matrix((np.ones(n), (rows, to)), shape=(n, n))
        P = [P_hold,
             one(self.index(zeros, zeros, k0, clamp(pa_r), pa_r)),
             one(self.index(zeros, zeros, k0, zeros, zeros)),
             one(self.index(zeros, zeros, k0, clamp(pa), pa))]
        legal = np.zeros((4, n), bool)
        legal[HOLD] = can_hold
        legal[REVEAL] = self.accept(a, h, k, x, t)
        if self.announce:
            legal[REVEAL] |= self.accept_in_window(a, h, k, u, t)
        legal[GIVE_UP] = (a >= 1) | (h >= 1)
        legal[PUBLISH] = (a >= 1) & (h == 0)
        r = np.zeros((4, n))
        d = np.zeros((4, n))
        r[REVEAL] = d[REVEAL] = a
        r[PUBLISH] = d[PUBLISH] = a
        d[GIVE_UP] = h
        self.build_s = time.time() - t0
        return P, r, d, legal

    def initial_policy(self):
        """Honest mining: publish a block at once, adopt every honest block (share = alpha)."""
        a, h, k, x, pa, t = self.decode(np.arange(self.n))
        pol = np.full(self.n, HOLD)
        pol[(a >= 1) & (h == 0)] = PUBLISH
        pol[h >= 1] = GIVE_UP
        return pol

    def from_exact(self, s, t: int = 0, u: int = 0) -> int:
        """Index of an exact sop_rules state (a, D, xa, pa, h, xh, ph) with tie bit t (and, with
        announce, the caller's u: the exact state does not carry it)."""
        a, D, xa, pa, h, xh, ph = s
        if not 0 <= u <= U_OUT:
            raise ValueError(f"u must be in 0..{U_OUT}")
        a_, h_ = min(a, self.a_max), min(h, self.h_max)
        if self.window == "none" or h_ >= self.honest_pass or max(xa, xh) >= WINDOW:
            k = WINDOW
        elif a_ <= 1:
            k = 0
        else:
            k = max(xa, a_ - 1)
        if self.tri_index[a_, h_, k] < 0:
            k = WINDOW
        x = max(self.x_min, min(self.x_max, D + pa - ph))
        return int(self.index(a_, h_, k, x, min(pa, self.p_max), t if self.nt == 2 else 0, u))


def exact_share(model: RevenueSoP, policy, objects: int, seed: int = 1, window: bool = True) -> dict:
    """The attacker's main-chain share under `policy` in the exact SoP game (sop_rules), by simulation.

    The exact game has the true window (window=False drops it, for a like-for-like check of the
    "none" model) and no caps. Actions it forbids (a reveal before the window or one the network
    rejects, a publish with honest blocks) become hold.

    With announce the replay keeps u beside the exact state, by tables()'s rules, and accepts the
    model's in-window reveal where the exact window is not passed: one honest block, and the
    attacker's exact weight past its first block (xa) above u, or equal with a won tie. It
    settles as a publish does. The result then has the key in_window_reveals.
    """
    from pcmdp import sop_rules as M

    if model.w != M.W_SHARES:
        raise ValueError(f"exact_share needs w = {M.W_SHARES}")
    caps = M.Caps(a_max=10 ** 9, h_max=10 ** 9, d_max=10 ** 9, p_max=10 ** 9, deficit=10 ** 9)
    rng = np.random.default_rng(seed)
    events = rng.choice(4, size=objects, p=np.array(M.event_probs(model.alpha)))
    coins = rng.integers(0, 2, size=objects)
    s, t, u = M.START, 0, 0
    ra = rh = reveals = in_window = 0
    for e, coin in zip(events, coins):
        is_att, is_blk = M.EVENTS[e]
        if model.announce:
            u = _u_after(u, s, is_att, is_blk)
        s = M.event(s, is_att, is_blk, caps, honest_shares=True)
        if is_blk and model.nt == 2:
            t = int(coin)
        a, D, xa, pa, h, xh, ph = s
        if a == 0 and h == 0:
            continue
        act = int(policy[model.from_exact(s, t, u)])
        tie = bool(model.tie_win(a, h, t))
        lead = D + pa - ph
        ok = a >= 1 and h >= 1 and (M.past_window(s) or not window) and (lead > 0 or (lead == 0 and tie))
        ok_in = (model.announce and not ok and not M.past_window(s)
                 and bool(model.accept_in_window(a, h, xa, u, t)))
        if act == REVEAL and not ok:
            act = _IN_WINDOW if ok_in else HOLD
        if act == PUBLISH and not (a >= 1 and h == 0):
            act = HOLD
        if act == REVEAL:
            s, got, _ = M.do_reveal(s, True, tie_win=tie)
            ra += got
            reveals += 1
            t = u = 0
        elif act == _IN_WINDOW:
            s, got, _ = M.do_publish(s, True)
            ra += got
            reveals += 1
            in_window += 1
            t = u = 0
        elif act == PUBLISH:
            s, got, _ = M.do_publish(s, True)
            ra += got
            t = u = 0
        elif act == GIVE_UP:
            s, _, lost = M.do_give_up(s, True)
            rh += lost
            t = u = 0
    out = {"objects": objects, "attacker_blocks": ra, "honest_blocks": rh, "reveals": reveals,
           "share": ra / (ra + rh) if ra + rh else float("nan")}
    if model.announce:
        out["in_window_reveals"] = in_window
    return out


_IN_WINDOW = -1   # exact_share: an accepted in-window reveal (not a table action)


def _u_after(u: int, s, is_attacker: bool, is_block: bool) -> int:
    """announce: u after one object, from the exact state s before it (tables()'s u_hs and u_hb)."""
    a, D, xa, pa, h, xh, ph = s
    if is_attacker or h >= 1:
        return u
    if is_block:
        return U_OUT if a == 0 else u
    if a >= 1 or pa > ph:   # the share does not join the attacker's first block (sop_rules.event)
        return min(u + 1, U_OUT)
    return u


def main(argv=None) -> int:
    import argparse
    import contextlib
    import json
    import sys

    from .howard import solve_tables

    p = argparse.ArgumentParser(description="Solve the SoP revenue model (one JSON line on stdout).")
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--a-max", type=int, default=12)
    p.add_argument("--h-max", type=int, default=12)
    p.add_argument("--x-min", type=int, default=-48)
    p.add_argument("--x-max", type=int, default=48)
    p.add_argument("--p-max", type=int, default=48)
    p.add_argument("--ties", choices=["honest", "deterministic", "v9"], default="v9")
    p.add_argument("--window", choices=["none", "attacker"], default="attacker")
    p.add_argument("--honest-pass", type=int, default=2,
                   help="attacker window: honest blocks at which the honest side counts as past (2 = relaxation)")
    p.add_argument("--announce", action="store_true",
                   help="in-window reveals by share announcement (state u; about 30 times the states)")
    p.add_argument("--no-match-tie", action="store_true",
                   help="announce: the in-window hash tie at a = 1 is not a win (it was not seen in Shadow)")
    p.add_argument("--solver", choices=["howard", "vi"], default="howard",
                   help="vi: ratio_vi's sweeps, for models beyond howard's LU")
    p.add_argument("--threads", type=int, default=0, help="vi: numba threads (0 = numba's default)")
    p.add_argument("--save-policy")
    p.add_argument("--no-profile", action="store_true", help="skip the stationary-distribution check of g")
    p.add_argument("--exact-objects", type=int, default=0,
                   help="also run the policy in the exact game, with and without the window")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    if args.announce and args.window == "none":
        p.error("--announce needs --window attacker")
    if args.no_match_tie and not args.announce:
        p.error("--no-match-tie needs --announce")

    m = RevenueSoP(args.alpha, a_max=args.a_max, h_max=args.h_max, x_min=args.x_min, x_max=args.x_max,
                   p_max=args.p_max, ties=args.ties, window=args.window, honest_pass=args.honest_pass,
                   announce=args.announce, match_tie=not args.no_match_tie)
    P, r, d, legal = m.tables()
    out = {"model": "sop_revenue", **vars(args), "states": m.n, "build_s": round(m.build_s, 1)}
    t0 = time.time()
    with contextlib.redirect_stdout(sys.stderr):   # the iteration log; stdout carries the JSON
        if args.solver == "vi":
            from .ratio_vi import solve_tables_vi

            policy, g, info = solve_tables_vi(P, r, d, legal, m.start, rho0=args.alpha,
                                              threads=args.threads, verbose=True)
            it = info["outer"]
            out["vi"] = info
        else:
            policy, g, it = solve_tables(P, r, d, legal, m.start, cur=m.initial_policy(), verbose=True)
    out.update({"share": g, "iterations": it, "solve_s": round(time.time() - t0, 1)})
    if args.save_policy:
        np.savez_compressed(args.save_policy, policy=policy.astype(np.int8), args=json.dumps(vars(args)))
    if not args.no_profile:
        t0 = time.time()
        try:
            out["profile"] = profile(P, r, d, policy, m.start)
        except MemoryError as e:
            out["profile"] = {"error": f"MemoryError: {e}"}
        out["profile_s"] = round(time.time() - t0, 1)
    if args.exact_objects:
        for window in (True, False):
            t0 = time.time()
            res = exact_share(m, policy, args.exact_objects, seed=args.seed, window=window)
            res["s"] = round(time.time() - t0, 1)
            out["exact_window" if window else "exact_no_window"] = res
    json.dump(out, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
