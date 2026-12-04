"""ratio_vi.solve_tables_vi against howard on sop_revenue tables, 2026-12-04."""
import numpy as np
import pytest
from scipy.sparse import diags

from pcmdp import ratio_vi
from pcmdp.howard import evaluate, solve_tables
from pcmdp.ratio_vi import solve_tables_vi
from pcmdp.sop_revenue import RevenueSoP

SMALL_ANNOUNCE = dict(alpha=0.45, a_max=2, h_max=2, x_min=-3, x_max=3, p_max=3, ties="v9", announce=True)
SMALL_OFF = dict(alpha=0.45, a_max=2, h_max=2, x_min=-6, x_max=6, p_max=6)


def howard_g(m, tables):
    P, r, d, legal = tables
    return solve_tables(P, r, d, legal, m.start, cur=m.initial_policy())[1]


def test_vi_reproduces_howard_off():
    m = RevenueSoP(0.45, a_max=3, h_max=3, x_min=-12, x_max=12, p_max=12)
    assert m.n == 89700
    P, r, d, legal = m.tables()
    g_h = howard_g(m, (P, r, d, legal))
    pol, g, info = solve_tables_vi(P, r, d, legal, m.start, rho0=0.45)
    assert abs(g - g_h) < 1e-8 and abs(g - 0.4944773) < 5e-8
    rows = np.arange(m.n)
    P_pi = sum(diags((pol == a).astype(float)) @ P[a] for a in range(4)).tocsr()
    g_pi, _ = evaluate(P_pi, r[pol, rows], d[pol, rows], m.start)
    assert abs(g_pi - g_h) < 1e-8


def test_vi_reproduces_howard_announce():
    m = RevenueSoP(**SMALL_ANNOUNCE)
    P, r, d, legal = m.tables()
    g_h = howard_g(m, (P, r, d, legal))
    _, g, _ = solve_tables_vi(P, r, d, legal, m.start, rho0=0.45)
    assert abs(g - g_h) < 1e-8


@pytest.mark.parametrize("backend", ["numpy"] + (["numba"] if ratio_vi.HAVE_NUMBA else []))
def test_backends_agree(backend):
    m = RevenueSoP(**SMALL_OFF)
    P, r, d, legal = m.tables()
    g_h = howard_g(m, (P, r, d, legal))
    _, g, info = solve_tables_vi(P, r, d, legal, m.start, rho0=0.45, backend=backend)
    assert info["backend"] == backend
    assert abs(g - g_h) < 1e-9
