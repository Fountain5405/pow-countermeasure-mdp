"""sop_bound: the race-level DP against sop_revenue + howard, and the bound's orderings."""
import numpy as np
import pytest

from pcmdp.howard import solve_tables
from pcmdp.sop_bound import BoundSoP, award_g, award_phase0, award_pre, bisect_share, solve_rho
from pcmdp.sop_revenue import RevenueSoP

SMALL = dict(a_max=3, h_max=3, x_min=-10, x_max=10, p_max=10)


def howard_share(**kw):
    m = RevenueSoP(**kw)
    P, r, d, legal = m.tables()
    _, g, _ = solve_tables(P, r, d, legal, m.start, cur=m.initial_policy())
    return g


def dp_share(m, tol=1e-10):
    lo, hi, _ = bisect_share(m, m.alpha - 0.01, 1.0, tol=tol)
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("alpha", [0.35, 0.45])
@pytest.mark.parametrize("ties", ["v9", "honest"])
@pytest.mark.parametrize("window,hp", [("none", 2), ("hpass", 2), ("hpass", 3)])
def test_lower_model_matches_sop_revenue(alpha, ties, window, hp):
    """bound='lower' is sop_revenue's model; one backward pass per value-iteration step on the race
    starts must give howard's exact ratio."""
    g = howard_share(alpha=alpha, ties=ties, window="none" if window == "none" else "attacker",
                     honest_pass=hp, **SMALL)
    m = BoundSoP(alpha, ties=ties, window=window, honest_pass=hp, bound="lower", **SMALL)
    assert dp_share(m) == pytest.approx(g, abs=1e-8)


@pytest.mark.parametrize("alpha", [0.35, 0.42, 0.45])
def test_orderings(alpha):
    """Relaxations only add attacker options: hpass 2 >= exact (lower); a smaller honest cap >= the
    exact window (upper); the upper bound >= the lower model at the same caps."""
    lower_exact = dp_share(BoundSoP(alpha, window="exact", bound="lower", **SMALL), tol=1e-8)
    lower_hp2 = dp_share(BoundSoP(alpha, window="hpass", honest_pass=2, bound="lower", **SMALL), tol=1e-8)
    upper_exact = dp_share(BoundSoP(alpha, window="exact", bound="upper", **SMALL), tol=1e-8)
    upper_c8 = dp_share(BoundSoP(alpha, window="cap", honest_cap=8, bound="upper", **SMALL), tol=1e-8)
    assert alpha - 1e-8 <= lower_exact <= lower_hp2 + 1e-8
    assert lower_exact <= upper_exact + 1e-8
    assert upper_exact <= upper_c8 + 1e-8


def test_upper_tightens_with_caps():
    """SSZ's over-paying boundary: larger caps can only lower the bound."""
    alpha = 0.42
    kw = dict(x_min=-10, x_max=10, p_max=10, window="exact", bound="upper")
    u3 = dp_share(BoundSoP(alpha, a_max=3, h_max=3, **kw), tol=1e-8)
    u4 = dp_share(BoundSoP(alpha, a_max=4, h_max=4, **kw), tol=1e-8)
    assert u4 <= u3 + 1e-8


def test_award_tables_converged():
    """The phase-0 and pre-block award tables do not move when their solve range is widened, and
    both grow with x."""
    for alpha in (0.3, 0.45):
        a = award_phase0(alpha, 16, -20, 20, margin=800)
        b = award_phase0(alpha, 16, -20, 20, margin=1600)
        assert np.max(np.abs(a - b)) < 1e-8
        assert np.all(np.diff(a) > 0)
        c = award_pre(alpha, 16, 0, 20, margin=800)
        d = award_pre(alpha, 16, 0, 20, margin=1600)
        assert np.max(np.abs(c - d)) < 1e-8
        assert np.all(np.diff(c) >= 0)
        _, g = award_g(alpha, -20, 20)
        assert np.all(a >= g - 1e-12)   # the phase only adds objects before the walk starts


def test_certify_sign():
    """At rho = alpha the upper model's gain is >= 0 (honest mining earns alpha); far above the
    share it is certified negative."""
    m = BoundSoP(0.35, window="exact", bound="upper", **SMALL)
    assert solve_rho(m, 0.95)["sign"] == -1
    assert solve_rho(m, 0.30)["sign"] == 1
