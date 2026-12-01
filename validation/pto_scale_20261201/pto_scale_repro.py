#!/usr/bin/env python3
"""Reward-scale invariance check of pto-selfish-mining's PTOSolver (2026-12-01).

Multiplying every reward of an MDP by a constant c > 0 does not change its optimal policy, and the
optimal value scales by c. This solves pto's own BitcoinModel with PTOSolver after scaling the reward
matrices by c, then evaluates the returned policy on a freshly built, unscaled MDP:
  - reach: states reachable from the initial state under the policy;
  - illegal: reachable states where the policy takes an action pto marks illegal (its transitions go
    to the final state with error_penalty);
  - diff: reachable states where the action differs from the c = 1 policy;
  - rev: the policy's revenue (pto's own calc_policy_revenue), only when no illegal action is reachable;
  - pto_value/c: PTO's reported value, rescaled; should equal rev up to PTO's ~1/H horizon bias.

Run from a clone of github.com/roibarzur/pto-selfish-mining (89c4086):
  python pto_scale_repro.py [alpha gamma max_fork]
"""
import sys
import time
from collections import deque
from importlib.metadata import version

import numpy as np

from blockchain_mdps import BitcoinModel, PTOSolver
from blockchain_mdps.base.blockchain_mdps.sparse_blockchain_mdp import SparseBlockchainMDP


class ScaledPTO(PTOSolver):
    """PTOSolver on the same model with every reward multiplied by `scale`."""

    def __init__(self, model, scale, **kw):
        super().__init__(model, **kw)
        self.scale = scale

    def get_pt_mdp(self):
        p_mats, r_mats = super().get_pt_mdp()
        return p_mats, [r * self.scale for r in r_mats]


def audit(model, policy):
    mdp = SparseBlockchainMDP(model)
    mdp.build_mdp()
    P = [m.tocsr() for m in mdp.P.get_data()]
    final, start = mdp.final_state_index, mdp.initial_state_index
    seen, queue, illegal = {start}, deque([start]), []
    while queue:
        s = queue.popleft()
        row = P[int(policy[s])].getrow(s)
        if row[0, final] > 0:
            illegal.append(s)
            continue
        for t in row.indices:
            if t != final and t not in seen:
                seen.add(t)
                queue.append(t)
    return mdp, seen, illegal


def main():
    alpha, gamma, max_fork = (float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 \
        else (0.35, 0.0, 20)
    epsilon = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-5
    print(f"pymdptoolbox-roi {version('pymdptoolbox-roi')}, numpy {np.__version__}; "
          f"BitcoinModel(alpha={alpha}, gamma={gamma}, max_fork={max_fork}); PTOSolver H=1e5, epsilon={epsilon:g}")
    base = None
    for c in (1.0, 1e-4, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10):
        model = BitcoinModel(alpha, gamma, max_fork)
        t0 = time.time()
        policy, value, iters, _ = ScaledPTO(model, c).calc_opt_policy(epsilon=epsilon)
        dt = time.time() - t0
        policy = np.asarray(policy)
        mdp, reach, illegal = audit(model, policy)
        if base is None:
            base = policy
        diff = sum(1 for s in reach if policy[s] != base[s])
        rev = mdp.calc_policy_revenue(tuple(int(x) for x in policy)) if not illegal else float("nan")
        print(f"c={c:7.0e}  iters={iters:4d}  reach={len(reach):5d}  illegal={len(illegal):5d}  diff={diff:5d}  "
              f"rev={rev:.6f}  pto_value/c={value / c:.6f}  ({dt:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
