"""sop_tight / sop_rules with ties="deterministic": MRL #146 section 5.1 since 2026-11-18."""
import numpy as np
import pytest

from pcmdp import sop_rules as M
from pcmdp.howard import solve_tables
from pcmdp.sop_tight import HOLD, REVEAL, TightSoP, exact_rate


def model(**kw):
    base = dict(alpha=0.45, min_depth=3, x_min=-24, x_max=24, p_max=16, q_max=16, own_pending="count",
                honest_shares=True, ties="deterministic")
    base.update(kw)
    return TightSoP(**base)


def test_honest_ties_keep_the_old_layout():
    old = model(ties="honest")
    new = model()
    assert new.n == 2 * old.n
    assert old.index(2, 1, 5, 3, 4) == (((2 * 2 + 1) * 49 + 29) * 17 + 3) * 17 + 4
    assert tuple(int(v) for v in new.decode_t(new.index(2, 1, 5, 3, 4, 1))) == (2, 1, 5, 3, 4, 1)
    assert tuple(int(v) for v in old.decode_t(old.index(2, 1, 5, 3, 4))) == (2, 1, 5, 3, 4, 0)


def test_a_tie_is_accepted_only_when_the_bit_favours_the_attacker():
    m = model()
    _, _, _, legal = m.tables()
    assert legal[REVEAL][m.index(3, 1, 0, 2, 0, 1)]
    assert not legal[REVEAL][m.index(3, 1, 0, 2, 0, 0)]
    assert legal[REVEAL][m.index(3, 1, 1, 2, 0, 0)]
    honest = model(ties="honest")
    _, _, _, legal_h = honest.tables()
    assert not legal_h[REVEAL][honest.index(3, 1, 0, 2, 0)]


def test_blocks_redraw_the_bit_and_shares_keep_it():
    m = model()
    P, _, _, _ = m.tables()
    al, pb = m.alpha, 1 / m.w
    row = P[HOLD][m.index(1, 1, 2, 3, 0, 1)]
    nxt = {tuple(int(v) for v in m.decode_t(j)): p for j, p in zip(row.indices, row.data)}
    assert nxt[(1, 1, 3, 4, 0, 1)] == pytest.approx(al * (1 - pb))          # attacker share keeps t
    assert nxt[(1, 1, 1, 3, 1, 1)] == pytest.approx((1 - al) * (1 - pb))    # honest share keeps t
    assert nxt[(1, 1, 3, 0, 0, 0)] == pytest.approx(al * pb / 2)            # attacker block: t a fair coin
    assert nxt[(1, 1, 3, 0, 0, 1)] == pytest.approx(al * pb / 2)
    assert nxt[(2, 1, 1, 3, 0, 0)] == pytest.approx((1 - al) * pb / 2)      # honest block: likewise
    assert nxt[(2, 1, 1, 3, 0, 1)] == pytest.approx((1 - al) * pb / 2)
    assert sum(nxt.values()) == pytest.approx(1.0)


def test_a_won_tie_publishes_one_share_fewer():
    m = model()
    P, _, _, _ = m.tables()
    # x = 2, pa = 5: a strict lead publishes k = pa - x + 1 = 4 and carries 1; with t = 1 equality
    # is enough: k = 3, carry 2
    for t, carry in ((0, 1), (1, 2)):
        row = P[REVEAL][m.index(3, 1, 2, 5, 0, t)]
        assert tuple(int(v) for v in m.decode_t(row.indices[0])) == (0, 0, carry, carry, 0, 0)
    s = (2, 1, 0, 5, 3, 0, 4)     # D 1 + pa 5 - ph 4 = 2
    assert M.do_reveal(s, True)[0][3] == 1
    assert M.do_reveal(s, True, tie_win=True)[0][3] == 2
    assert M.do_reveal(s, False, tie_win=True)[0][3] == 5    # "ignore" publishes nothing


def test_deterministic_ties_help_the_attacker():
    rates = {}
    for ties in ("honest", "deterministic"):
        m = model(ties=ties)
        P, r, d, legal = m.tables()
        _, g, _ = solve_tables(P, r, d, legal, m.start, cur=m.initial_policy())
        rates[ties] = g
    assert rates["deterministic"] > rates["honest"]


def test_model_matches_exact_game_with_deterministic_ties():
    # the optimal policy run through the exact game (no window, as the model): agree within 4 sigma
    m = model(x_min=-40, x_max=40, p_max=24, q_max=24)
    P, r, d, legal = m.tables()
    policy, g, _ = solve_tables(P, r, d, legal, m.start, cur=m.initial_policy())
    res = exact_rate(m, policy, 2_000_000, seed=3, window=False)
    sigma = np.sqrt(res["deep"]) / (res["objects"] / m.w)
    assert res["deep"] > 1000
    assert abs(res["rate"] - g) < 4 * sigma + 0.01 * g



# #146 v9 (2026-11-20): a tie goes to the chain with more blocks since the fork, then to the hash

def v9(**kw):
    return model(ties="v9", **kw)


def nxt_of(m, P, state):
    row = P[HOLD][m.index(*state)]
    return {tuple(int(v) for v in m.decode_t(j)): p for j, p in zip(row.indices, row.data)}


def test_v9_tie_state_encoding():
    m = v9(b_max=4)
    assert m.nt == 10 and m.z0 == 4
    for b in range(-4, 5):
        for t in (0, 1):
            z = int(m.z_of_lead(b, t))
            assert int(m.z_lead(z)) == b
            assert bool(m.win_tie(z)) == (b > 0 or (b == 0 and t == 1))
    assert int(m.z_of_lead(-9)) == int(m.z_of_lead(-4)) and int(m.z_of_lead(9)) == int(m.z_of_lead(4))


def test_v9_blocks_move_the_lead_and_draw_the_bit_at_zero():
    m = v9(b_max=4)
    P, _, _, _ = m.tables()
    al, pb = m.alpha, 1 / m.w
    nxt = nxt_of(m, P, (1, 1, 2, 3, 0, int(m.z_of_lead(-1))))
    assert nxt[(1, 1, 3, 0, 0, int(m.z_of_lead(0, 0)))] == pytest.approx(al * pb / 2)   # attacker block: lead 0,
    assert nxt[(1, 1, 3, 0, 0, int(m.z_of_lead(0, 1)))] == pytest.approx(al * pb / 2)   # a fresh hash bit
    assert nxt[(2, 1, 1, 3, 0, int(m.z_of_lead(-2)))] == pytest.approx((1 - al) * pb)   # honest block: -2
    assert nxt[(1, 1, 3, 4, 0, int(m.z_of_lead(-1)))] == pytest.approx(al * (1 - pb))   # shares keep z
    assert sum(nxt.values()) == pytest.approx(1.0)
    nxt = nxt_of(m, P, (1, 1, 2, 3, 0, int(m.z_of_lead(4))))
    assert nxt[(1, 1, 3, 0, 0, int(m.z_of_lead(4)))] == pytest.approx(al * pb)          # clamped at +4
    nxt = nxt_of(m, P, (1, 1, 2, 3, 0, int(m.z_of_lead(0, 1))))
    assert nxt[(2, 1, 1, 3, 0, int(m.z_of_lead(-1)))] == pytest.approx((1 - al) * pb)   # the bit leaves with 0


def test_v9_ties_go_to_the_chain_with_more_blocks():
    m = v9(b_max=4)
    P, _, _, legal = m.tables()
    tie = lambda z: m.index(3, 1, 0, 2, 0, int(z))
    assert legal[REVEAL][tie(m.z_of_lead(1))]
    assert not legal[REVEAL][tie(m.z_of_lead(-1))]
    assert legal[REVEAL][tie(m.z_of_lead(0, 1))]
    assert not legal[REVEAL][tie(m.z_of_lead(0, 0))]
    # a won tie (here by height) publishes one share fewer, and the next race starts level (z0)
    row = P[REVEAL][m.index(3, 1, 2, 5, 0, int(m.z_of_lead(2)))]
    assert tuple(int(v) for v in m.decode_t(row.indices[0])) == (0, 0, 2, 2, 0, m.z0)
    assert m.exact_tie_win((5, 1, 0, 5, 3, 0, 4), 0)              # a 5 > h 3
    assert not m.exact_tie_win((3, 1, 0, 5, 5, 0, 4), 1)          # a 3 < h 5: the hash does not matter
    assert m.exact_tie_win((4, 1, 0, 5, 4, 0, 4), 1) and not m.exact_tie_win((4, 1, 0, 5, 4, 0, 4), 0)


def test_v9_never_hurts_the_attacker_against_honest_ties():
    rates = {}
    for ties in ("honest", "v9"):
        m = model(ties=ties, q_max=0)
        P, r, d, legal = m.tables()
        _, g, _ = solve_tables(P, r, d, legal, m.start, cur=m.initial_policy())
        rates[ties] = g
    assert rates["v9"] >= rates["honest"] - 1e-12


def test_model_matches_exact_game_v9():
    # the optimal v9 policy run through the exact game (unclamped block counts, no window): within 4 sigma
    m = v9(x_min=-40, x_max=40, p_max=24, q_max=0)
    P, r, d, legal = m.tables()
    policy, g, _ = solve_tables(P, r, d, legal, m.start, cur=m.initial_policy())
    res = exact_rate(m, policy, 2_000_000, seed=3, window=False)
    sigma = np.sqrt(res["deep"]) / (res["objects"] / m.w)
    assert res["deep"] > 1000
    assert abs(res["rate"] - g) < 4 * sigma + 0.01 * g
