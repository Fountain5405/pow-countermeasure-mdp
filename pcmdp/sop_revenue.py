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

    def __post_init__(self):
        if self.ties not in ("honest", "deterministic", "v9"):
            raise ValueError("ties must be 'honest', 'deterministic' or 'v9'")
        if self.window not in ("none", "attacker"):
            raise ValueError("window must be 'none' or 'attacker'")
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
        self.k0 = WINDOW if self.window == "none" else 0
        self.nx, self.np_ = self.x_max - self.x_min + 1, self.p_max + 1
        self.n = len(self.tri) * self.nx * self.np_ * self.nt

    def index(self, a, h, k, x, pa, t=0):
        tri = self.tri_index[a, h, k]
        return ((tri * self.nx + (np.asarray(x) - self.x_min)) * self.np_ + pa) * self.nt + t

    def decode(self, idx):
        """(a, h, k, x, pa, t)."""
        idx = np.asarray(idx)
        t = idx % self.nt; idx = idx // self.nt
        pa = idx % self.np_; idx = idx // self.np_
        x = idx % self.nx + self.x_min
        tri = self.tri[idx // self.nx]
        return tri[..., 0], tri[..., 1], tri[..., 2], x, pa, t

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
        nxt = [
            (self.index(a, h, k, clamp(x + 1), np.minimum(pa + 1, self.p_max), t), al * (1 - pb)),
            (self.index(a, h, k, clamp(x - 1 + shared), np.minimum(pa + shared, self.p_max), t),
             (1 - al) * (1 - pb)),
        ]
        for tb, pz in coins:
            nxt.append((self.index(a1, h, k_att, clamp(x + 1), 0, tb), al * pb * pz))
            nxt.append((self.index(a, h1, k_hon, clamp(x - 1), pa, tb), (1 - al) * pb * pz))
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
        one = lambda to: csr_matrix((np.ones(n), (rows, to)), shape=(n, n))
        P = [P_hold,
             one(self.index(zeros, zeros, k0, clamp(pa_r), pa_r)),
             one(self.index(zeros, zeros, k0, zeros, zeros)),
             one(self.index(zeros, zeros, k0, clamp(pa), pa))]
        legal = np.zeros((4, n), bool)
        legal[HOLD] = can_hold
        legal[REVEAL] = self.accept(a, h, k, x, t)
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

    def from_exact(self, s, t: int = 0) -> int:
        """Index of an exact sop_rules state (a, D, xa, pa, h, xh, ph) with tie bit t."""
        a, D, xa, pa, h, xh, ph = s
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
        return int(self.index(a_, h_, k, x, min(pa, self.p_max), t if self.nt == 2 else 0))


def exact_share(model: RevenueSoP, policy, objects: int, seed: int = 1, window: bool = True) -> dict:
    """The attacker's main-chain share under `policy` in the exact SoP game (sop_rules), by simulation.

    The exact game has the true window (window=False drops it, for a like-for-like check of the
    "none" model) and no caps. Actions it forbids (a reveal before the window or one the network
    rejects, a publish with honest blocks) become hold.
    """
    from pcmdp import sop_rules as M

    if model.w != M.W_SHARES:
        raise ValueError(f"exact_share needs w = {M.W_SHARES}")
    caps = M.Caps(a_max=10 ** 9, h_max=10 ** 9, d_max=10 ** 9, p_max=10 ** 9, deficit=10 ** 9)
    rng = np.random.default_rng(seed)
    events = rng.choice(4, size=objects, p=np.array(M.event_probs(model.alpha)))
    coins = rng.integers(0, 2, size=objects)
    s, t = M.START, 0
    ra = rh = reveals = 0
    for e, coin in zip(events, coins):
        is_att, is_blk = M.EVENTS[e]
        s = M.event(s, is_att, is_blk, caps, honest_shares=True)
        if is_blk and model.nt == 2:
            t = int(coin)
        a, D, xa, pa, h, xh, ph = s
        if a == 0 and h == 0:
            continue
        act = int(policy[model.from_exact(s, t)])
        tie = bool(model.tie_win(a, h, t))
        lead = D + pa - ph
        ok = a >= 1 and h >= 1 and (M.past_window(s) or not window) and (lead > 0 or (lead == 0 and tie))
        if act == REVEAL and not ok:
            act = HOLD
        if act == PUBLISH and not (a >= 1 and h == 0):
            act = HOLD
        if act == REVEAL:
            s, got, _ = M.do_reveal(s, True, tie_win=tie)
            ra += got
            reveals += 1
            t = 0
        elif act == PUBLISH:
            s, got, _ = M.do_publish(s, True)
            ra += got
            t = 0
        elif act == GIVE_UP:
            s, _, lost = M.do_give_up(s, True)
            rh += lost
            t = 0
    return {"objects": objects, "attacker_blocks": ra, "honest_blocks": rh, "reveals": reveals,
            "share": ra / (ra + rh) if ra + rh else float("nan")}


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
    p.add_argument("--save-policy")
    p.add_argument("--no-profile", action="store_true", help="skip the stationary-distribution check of g")
    p.add_argument("--exact-objects", type=int, default=0,
                   help="also run the policy in the exact game, with and without the window")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)

    m = RevenueSoP(args.alpha, a_max=args.a_max, h_max=args.h_max, x_min=args.x_min, x_max=args.x_max,
                   p_max=args.p_max, ties=args.ties, window=args.window, honest_pass=args.honest_pass)
    P, r, d, legal = m.tables()
    out = {"model": "sop_revenue", **vars(args), "states": m.n, "build_s": round(m.build_s, 1)}
    t0 = time.time()
    with contextlib.redirect_stdout(sys.stderr):   # the iteration log; stdout carries the JSON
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
