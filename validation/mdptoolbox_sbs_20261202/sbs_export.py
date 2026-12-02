#!/usr/bin/env python3
"""sbs_export.py <out dir>: one small #146 revenue model, solved by pcmdp's howard, exported for Octave.

Side-by-side of pcmdp's solver (exact policy iteration, howard.solve_tables) with MDPtoolbox's
mdp_relative_value_iteration, the solver of the published selfish-mining MATLAB codes (2026-12-02;
Rucknium: "in theory, it should arrive at the same answer regardless of the chosen algorithm").

Model: pcmdp.sop_revenue.RevenueSoP, alpha 0.45, v9 ties, window "attacker" (honest_pass 2), caps of 3
blocks per side, x in [-12, 12], pending shares up to 12. The objective is the attacker's share of
main-chain blocks, g = (attacker blocks) / (all blocks), as tables r (attacker blocks settled) and d
(all blocks settled) per state and action.
"""
import json
import sys
import time

import numpy as np
import scipy.io as sio

from pcmdp.howard import solve_tables
from pcmdp.sop_revenue import RevenueSoP

out = sys.argv[1]
ARGS = dict(alpha=0.45, a_max=3, h_max=3, x_min=-12, x_max=12, p_max=12, ties="v9", window="attacker")
m = RevenueSoP(**ARGS)
P, r, d, legal = m.tables()
A, n = r.shape
t0 = time.time()
policy, g, it = solve_tables(P, r, d, legal, m.start, cur=m.initial_policy())
solve_s = time.time() - t0
assert legal[policy, np.arange(n)].all()
for a in range(A):
    assert np.allclose(np.asarray(P[a].sum(axis=1)).ravel(), 1.0), f"action {a}: rows do not sum to 1"
cell = np.empty((A,), dtype=object)
for a in range(A):
    cell[a] = P[a].tocsc().astype(np.float64)
sio.savemat(f"{out}/sbs.mat", {"P": cell, "r": r.T.astype(np.float64), "d": d.T.astype(np.float64),
                               "legal": legal.T.astype(np.float64), "start": float(m.start + 1),
                               "g_howard": float(g), "policy_howard": (policy + 1).astype(np.float64)},
            do_compression=True)
res = {"model": "sop_revenue", **ARGS, "states": int(n), "actions": int(A), "g_howard": float(g),
       "howard_iterations": int(it), "howard_solve_s": round(solve_s, 1),
       "legal_state_actions": int(legal.sum()), "r_max": float(r.max()), "d_max": float(d.max())}
json.dump(res, open(f"{out}/howard.json", "w"))
print(json.dumps(res))
