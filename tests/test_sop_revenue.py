"""sop_revenue: the attacker's main-chain share under MRL #146 (count, honest shares, ties, window)."""
import numpy as np
import pytest
from scipy.sparse import diags

from pcmdp.howard import evaluate, solve_tables
from pcmdp.sop_revenue import WINDOW, RevenueSoP, exact_share
from pcmdp.sop_tight import GIVE_UP, HOLD, PUBLISH, REVEAL


def model(**kw):
    base = dict(alpha=0.45, a_max=6, h_max=6, x_min=-16, x_max=16, p_max=16, ties="v9", window="attacker")
    base.update(kw)
    return RevenueSoP(**base)


def solve(m):
    P, r, d, legal = m.tables()
    policy, g, _ = solve_tables(P, r, d, legal, m.start, cur=m.initial_policy())
    return policy, g


def test_encoding_round_trips_over_the_valid_triples():
    m = model()
    assert m.tri_index[1, 0, 5] == -1 and m.tri_index[3, 0, 1] == -1     # k >= a - 1 past the first block
    assert m.tri_index[2, 3, 10] == -1 and m.tri_index[2, 3, WINDOW] >= 0  # a second honest block passes
    for s in [(0, 0, 0, 0, 0, 0), (3, 1, 7, -5, 4, 1), (6, 6, WINDOW, 16, 16, 1), (2, 0, WINDOW, -16, 0, 0)]:
        assert tuple(int(v) for v in m.decode(m.index(*s))) == s
    assert len(m.tri) == 2 * (2 + sum(34 - a for a in range(2, 7))) + 5 * 7
    assert model(window="none").n == 7 * 7 * 33 * 17 * 2


def test_honest_mining_earns_alpha():
    m = model()
    P, r, d, legal = m.tables()
    pol = m.initial_policy()
    assert legal[pol, np.arange(m.n)].all()
    P_pi = sum(diags((pol == a).astype(float)) @ P[a] for a in range(4)).tocsr()
    g, _ = evaluate(P_pi, r[pol, np.arange(m.n)], d[pol, np.arange(m.n)], m.start)
    assert g == pytest.approx(0.45, abs=1e-12)


def test_window_and_ties_in_the_tables():
    m = model()
    P, r, d, legal = m.tables()
    # a lead of 2 objects with 2 blocks each: before the window no reveal; past it, yes
    assert not legal[REVEAL][m.index(2, 1, 5, 2, 0, 0)]
    assert legal[REVEAL][m.index(2, 2, WINDOW, 2, 0, 0)]
    # a tie (x = 0) past the window: won with more blocks, or equal blocks and the hash bit
    assert legal[REVEAL][m.index(3, 2, WINDOW, 0, 0, 0)]
    assert not legal[REVEAL][m.index(2, 3, WINDOW, 0, 0, 1)]
    assert legal[REVEAL][m.index(2, 2, WINDOW, 0, 0, 1)] and not legal[REVEAL][m.index(2, 2, WINDOW, 0, 0, 0)]
    # an attacker block past its first adds 1 + pa to k; an honest second block passes the window
    row = P[HOLD][m.index(2, 1, 5, 3, 4, 0)]
    nxt = {tuple(int(v) for v in m.decode(j)): p for j, p in zip(row.indices, row.data)}
    pb = 1 / m.w
    assert nxt[(3, 1, 10, 4, 0, 1)] == pytest.approx(0.45 * pb / 2)
    assert nxt[(2, 2, WINDOW, 2, 4, 0)] == pytest.approx(0.55 * pb / 2)
    # settlements pay the blocks: a reveal a, a publish a, a give-up h to the honest side
    s = m.index(4, 3, WINDOW, 5, 2, 0)
    assert (r[REVEAL][s], d[REVEAL][s], r[GIVE_UP][s], d[GIVE_UP][s]) == (4, 4, 0, 3)
    assert legal[PUBLISH][m.index(4, 0, 10, 5, 2, 0)] and r[PUBLISH][m.index(4, 0, 10, 5, 2, 0)] == 4
    # caps force a settlement
    assert not legal[HOLD][m.index(6, 2, WINDOW, 1, 0, 0)] and not legal[HOLD][m.index(1, 6, WINDOW, 0, 0, 0)]


def test_relaxations_order_the_optimum():
    g_none = solve(model(window="none"))[1]
    g_att = solve(model())[1]
    g_honest_ties = solve(model(ties="honest"))[1]
    assert g_none >= g_att - 1e-12
    assert g_att >= 0.45 - 1e-12
    assert g_att >= g_honest_ties - 1e-12


def test_model_matches_exact_game_without_the_window():
    # the "none" model's optimal policy in the exact game without the window: the same game but for
    # the caps and the x clamp, which the wide x range and settling caps make rare
    m = model(window="none", a_max=8, h_max=8, x_min=-32, x_max=32, p_max=24)
    policy, g = solve(m)
    res = exact_share(m, policy, 2_000_000, seed=5, window=False)
    assert res["reveals"] > 100
    assert abs(res["share"] - g) < 0.01


def test_a_later_honest_pass_restricts_the_attacker():
    m3 = model(honest_pass=3)
    assert m3.tri_index[2, 2, 10] >= 0 and m3.tri_index[2, 3, 10] == -1
    P, _, _, legal = m3.tables()
    assert not legal[REVEAL][m3.index(2, 2, 5, 2, 0, 0)]          # past only at the third honest block
    row = P[HOLD][m3.index(2, 2, 5, 3, 4, 0)]
    nxt = {tuple(int(v) for v in m3.decode(j)) for j in row.indices}
    assert (2, 3, WINDOW, 2, 4, 0) in nxt
    g2, g3 = solve(model())[1], solve(m3)[1]
    assert g3 <= g2 + 1e-12 and g3 >= 0.45 - 1e-12
