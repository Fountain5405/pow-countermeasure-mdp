"""sop_revenue's `announce` option: in-window reveals by share announcement (state u), 2026-12-04."""
import hashlib
import json
from fractions import Fraction

import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags

from pcmdp.howard import evaluate, solve_tables
from pcmdp.sop_revenue import U_OUT, WINDOW, RevenueSoP, _u_after, exact_share, main
from pcmdp.sop_tight import GIVE_UP, HOLD, PUBLISH, REVEAL

SMALL = dict(a_max=3, h_max=3, x_min=-4, x_max=4, p_max=4)
PB = 1 / 16


def solve(m, legal_mask=None):
    P, r, d, legal = m.tables()
    if legal_mask is not None:
        legal = legal & legal_mask
    policy, g, _ = solve_tables(P, r, d, legal, m.start, cur=m.initial_policy())
    assert legal[policy, np.arange(m.n)].all()
    return policy, g


def full(m, j):
    """(a, h, k, x, pa, t, u) of state j."""
    return tuple(int(v) for v in m.decode(j)) + (int(m.decode_u(j)),)


def successors(m, P, action, s):
    row = P[action][m.index(*s)]
    return {full(m, j): p for j, p in zip(row.indices, row.data)}


# ---- option off: the tables of commit 182f012 ----------------------------------------------------

def digest(m):
    P, r, d, legal = m.tables()
    hsh = hashlib.sha256()
    for M in P:
        M = M.tocsr().copy()
        M.sort_indices()
        for arr, dt in ((M.indptr, np.int64), (M.indices, np.int64), (M.data, np.float64)):
            hsh.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
    for arr, dt in ((r, np.float64), (d, np.float64), (legal, np.bool_), (m.initial_policy(), np.int64)):
        hsh.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
    return hsh.hexdigest()


# sha256 of P (csr, sorted indices), r, d, legal and the initial policy, the state count and the
# optimum, all computed with pcmdp at commit 182f012 (before the option existed), 2026-12-04,
# numpy 2.5.5, scipy 1.18.1. A digest that differs under another scipy means a different summation
# order of duplicate entries; the optimum must still agree.
GOLDEN_182F012 = [
    (dict(alpha=0.45, a_max=3, h_max=3, x_min=-4, x_max=4, p_max=4, ties="v9", window="attacker", honest_pass=2),
     12420, "236027ac689a7246b137dd535511b93ea6038eb5f306b68adfc5588e1a68a95c", 0.46943973588905946),
    (dict(alpha=0.35, a_max=3, h_max=2, x_min=-3, x_max=5, p_max=3, ties="honest", window="attacker", honest_pass=3),
     7020, "44f226c6289a197187e319f704f0cbdb03bd722481a794c01cbd9c10e59926c0", 0.34999999999999987),
    (dict(alpha=0.40, a_max=2, h_max=3, x_min=-4, x_max=4, p_max=4, ties="deterministic", window="none",
          honest_pass=2),
     1080, "f61b5d0eee5b4626a9815cd296be43659760ad530f1ed2d327ec5ba45646fa8d", 0.46285551478009573),
]


@pytest.mark.parametrize("kw,n,sha,g", GOLDEN_182F012)
def test_option_off_gives_the_tables_of_182f012(kw, n, sha, g):
    m = RevenueSoP(**kw)
    assert m.n == n
    assert not m.decode_u(np.arange(m.n)).any()
    assert digest(m) == sha
    assert solve(RevenueSoP(**kw))[1] == pytest.approx(g, abs=1e-13)


# ---- the encoding of u ---------------------------------------------------------------------------

def test_u_is_kept_where_h_le_1_and_k_below_the_window():
    off = RevenueSoP(0.45, **SMALL)
    m = RevenueSoP(0.45, announce=True, **SMALL)
    per_slice = 9 * 5 * 2
    with_u = int(((off.tri[:, 1] <= 1) & (off.tri[:, 2] < WINDOW)).sum())
    assert (len(off.tri), with_u) == (138, 126)
    assert off.n == 138 * per_slice
    assert m.n == (126 * (U_OUT + 1) + 12) * per_slice
    # every state decodes to a distinct (a, h, k, x, pa, t, u) and encodes back
    idx = np.arange(m.n)
    a, h, k, x, pa, t = m.decode(idx)
    u = m.decode_u(idx)
    assert (m.index(a, h, k, x, pa, t, u) == idx).all()
    assert (u[(h >= 2) | (k == WINDOW)] == 0).all() and u.max() == U_OUT
    assert ((h <= 1) & (k < WINDOW) & (u == U_OUT)).any()
    # without u, index is the u = 0 state; where the state has no u, u is ignored
    assert m.index(2, 1, 5, -1, 2, 1) == m.index(2, 1, 5, -1, 2, 1, 0)
    assert m.index(2, 1, 5, -1, 2, 1, 7) == m.index(2, 1, 5, -1, 2, 1) + 7 * per_slice
    assert m.index(2, 2, WINDOW, 0, 0, 0, 7) == m.index(2, 2, WINDOW, 0, 0, 0)
    assert full(m, m.start) == (0, 0, 0, 0, 0, 0, 0)
    assert m.from_exact((2, 3, 4, 2, 1, 0, 1), t=1, u=6) == m.index(2, 1, 4, 4, 2, 1, 6)
    # the same triples are valid as without the option
    assert ((m.tri_index >= 0) == (off.tri_index >= 0)).all()
    with pytest.raises(ValueError):
        RevenueSoP(0.45, window="none", announce=True, **SMALL)


def test_u_transitions_under_hold():
    m = RevenueSoP(0.45, announce=True, **SMALL)
    P, r, d, legal = m.tables()
    for M in P:
        assert np.allclose(np.asarray(M.sum(axis=1)).ravel(), 1.0)
    hs, hb, ab = 0.55 * (1 - PB), 0.55 * PB / 2, 0.45 * PB / 2
    # before either first block: an honest share in a slot the attacker holds privately (x > 0)
    # adds to u; one that joins the attacker's pending shares (x <= 0) does not; the attacker's do not
    nxt = successors(m, P, HOLD, (0, 0, 0, 2, 3, 0, 1))
    assert nxt[(0, 0, 0, 1, 3, 0, 2)] == pytest.approx(hs)
    assert nxt[(0, 0, 0, 3, 4, 0, 1)] == pytest.approx(0.45 * (1 - PB))
    assert successors(m, P, HOLD, (0, 0, 0, 0, 1, 0, 1))[(0, 0, 0, 0, 2, 0, 1)] == pytest.approx(hs)
    # the first block: the attacker's keeps u; the honest one with a = 0 makes the attacker's late
    nxt = successors(m, P, HOLD, (0, 0, 0, 1, 1, 0, 3))
    assert nxt[(1, 0, 0, 2, 0, 1, 3)] == pytest.approx(ab)
    assert nxt[(0, 1, 0, 0, 1, 1, U_OUT)] == pytest.approx(hb)
    assert not any(s[1] == 1 and s[6] != U_OUT for s in nxt)
    # after the attacker's first block, before the honest one: every honest share adds to u
    nxt = successors(m, P, HOLD, (1, 0, 0, 1, 2, 0, 3))
    assert nxt[(1, 0, 0, 0, 2, 0, 4)] == pytest.approx(hs)
    assert nxt[(1, 0, 0, 2, 3, 0, 3)] == pytest.approx(0.45 * (1 - PB))
    assert nxt[(1, 1, 0, 0, 2, 0, 3)] == pytest.approx(hb)
    assert nxt[(2, 0, 3, 2, 0, 1, 3)] == pytest.approx(ab)
    assert (1, 0, 0, 0, 2, 0, U_OUT) in successors(m, P, HOLD, (1, 0, 0, 1, 2, 0, U_OUT - 1))
    assert (1, 0, 0, 0, 2, 0, U_OUT) in successors(m, P, HOLD, (1, 0, 0, 1, 2, 0, U_OUT))
    # after the honest first block: shares leave u; the honest second block and k = WINDOW drop it
    nxt = successors(m, P, HOLD, (2, 1, 5, 1, 2, 0, 4))
    assert nxt[(2, 1, 5, 0, 2, 0, 4)] == pytest.approx(hs)
    assert nxt[(2, 1, 5, 2, 3, 0, 4)] == pytest.approx(0.45 * (1 - PB))
    assert nxt[(3, 1, 8, 2, 0, 0, 4)] == pytest.approx(ab)
    assert nxt[(2, 2, WINDOW, 0, 2, 1, 0)] == pytest.approx(hb)
    assert len(nxt) == 6
    assert (3, 1, WINDOW, 2, 0, 0, 0) in successors(m, P, HOLD, (2, 1, 30, 1, 2, 0, 4))
    # the honest side late (a = 0, h = 1): u stays out through the attacker's blocks
    assert (1, 1, 0, 1, 0, 0, U_OUT) in successors(m, P, HOLD, (0, 1, 0, 0, 2, 0, U_OUT))


def test_in_window_reveal_in_the_tables():
    m = RevenueSoP(0.45, announce=True, **SMALL)
    P, r, d, legal = m.tables()
    ok = lambda *s: bool(legal[REVEAL][m.index(*s)])
    # k > u wins whatever the object lead x and the hash bit; k = u is a tie, won by height (a >= 2)
    for x in (-4, 0, 3):
        for t in (0, 1):
            assert ok(2, 1, 5, x, 0, t, 4) and ok(2, 1, 5, x, 0, t, 5) and not ok(2, 1, 5, x, 0, t, 6)
    assert ok(3, 1, 2, -4, 0, 0, 2) and not ok(3, 1, 2, -4, 0, 0, 3)
    # one block each: only the level tie (u = 0) with the hash bit
    assert ok(1, 1, 0, 0, 0, 1, 0) and not ok(1, 1, 0, 0, 0, 0, 0) and not ok(1, 1, 0, 0, 0, 1, 1)
    # never before the honest block, with a late first block, or without an attacker block
    assert not ok(2, 0, 5, 3, 0, 1, 0) and not ok(0, 1, 0, 0, 0, 1, U_OUT) and not ok(1, 1, 0, 0, 0, 1, U_OUT)
    a, h, k, x, pa, t = m.decode(np.arange(m.n))
    u = m.decode_u(np.arange(m.n))
    assert not legal[REVEAL][(k < WINDOW) & ((h != 1) | (a == 0) | (u == U_OUT))].any()
    # past the window the reveal is the old one
    assert (legal[REVEAL][k == WINDOW] == m.accept(a, h, k, x, t)[k == WINDOW]).all()
    # it settles a blocks and starts the next race as a publish does: all pa private, x = pa
    s = (2, 1, 5, -3, 2, 1, 4)
    assert successors(m, P, REVEAL, s) == {(0, 0, 0, 2, 2, 0, 0): 1.0}
    assert successors(m, P, REVEAL, s) == successors(m, P, PUBLISH, s)
    assert (r[REVEAL][m.index(*s)], d[REVEAL][m.index(*s)]) == (2, 2)
    # a past-window reveal still publishes the shares it needs (pa' = min(pa, x - 1 + won tie))
    assert successors(m, P, REVEAL, (3, 2, WINDOW, 2, 3, 0, 0)) == {(0, 0, 0, 2, 2, 0, 0): 1.0}
    # give-up and publish are as without the option
    assert successors(m, P, GIVE_UP, s) == {(0, 0, 0, 0, 0, 0, 0): 1.0}
    assert d[GIVE_UP][m.index(*s)] == 1 and legal[GIVE_UP][m.index(*s)] and not legal[PUBLISH][m.index(*s)]
    # under "honest" ties a tie is never won
    mh = RevenueSoP(0.45, announce=True, ties="honest", **SMALL)
    lh = mh.tables()[3][REVEAL]
    assert lh[mh.index(2, 1, 5, 0, 0, 0, 4)] and not lh[mh.index(2, 1, 5, 0, 0, 0, 5)]
    assert not lh[mh.index(1, 1, 0, 0, 0, 0, 0)]


# ---- u is a refinement: with the in-window reveal forbidden the optimum is the old one ---------

LUMP = [dict(alpha=0.45, a_max=2, h_max=2, x_min=-3, x_max=3, p_max=3, ties="v9"),
        dict(alpha=0.40, a_max=3, h_max=2, x_min=-2, x_max=2, p_max=2, ties="deterministic", honest_pass=3)]


@pytest.mark.parametrize("kw", LUMP)
def test_u_without_the_in_window_reveal_changes_nothing_and_with_it_never_lowers(kw):
    g_off = solve(RevenueSoP(**kw))[1]
    m = RevenueSoP(announce=True, **kw)
    a, h, k, x, pa, t = m.decode(np.arange(m.n))
    mask = np.ones((4, m.n), bool)
    mask[REVEAL] = k == WINDOW
    assert solve(m, legal_mask=mask)[1] == pytest.approx(g_off, abs=1e-12)
    policy, g_on = solve(m)
    assert g_on >= g_off - 1e-12
    assert g_on >= kw["alpha"] - 1e-12


# ---- a case small enough to do by hand -----------------------------------------------------------

def hand_share(alpha: Fraction, w: int, hash_tie: bool, announce: bool = True) -> Fraction:
    """The attacker's share under a fixed policy when shares never accumulate (p_max 0, x fixed at 0),
    so every race starts in the same state and g = E[attacker blocks] / E[blocks] per race.

    The policy: mine privately; publish with two blocks and no honest block; adopt an honest block
    that comes first; after one block each (match) keep mining, and at the attacker's second block
    reveal if accepted, else adopt; adopt a second honest block. With hash_tie, also reveal at one
    block each when that is accepted (u = 0 and the hash bit, probability 1/2).

    With no pending shares the second block gives k = 1, so the reveal at two blocks against one is
    accepted iff u <= 1 (u = 1 is a tie, won by height). u is the number of honest shares between
    the attacker's first block and the honest first block.
    """
    beta, pb = 1 - alpha, Fraction(1, w)
    # after the attacker's first block, per object: its second block, the honest block, an honest
    # share (the attacker's shares change nothing); as chances of which comes first:
    z = alpha * pb + beta
    p_att, p_hon, q = alpha * pb / z, beta * pb / z, beta * (1 - pb) / z
    two_first = p_att / (1 - q)                  # the attacker's second block before any honest block
    match = [p_hon, p_hon * q, p_hon * q * q / (1 - q)]   # the honest block with u = 0, u = 1, u >= 2
    # a race: the first block is honest (beta): the honest side settles 1
    r, d = Fraction(0), beta * 1
    # ... or the attacker's (alpha), then two blocks published (2 of 2)
    r += alpha * two_first * 2
    d += alpha * two_first * 2
    for u, p in enumerate(match):
        p *= alpha
        if hash_tie and announce and u == 0:     # half the matches at u = 0 win on the hash: 1 of 1
            r += p / 2 * 1
            d += p / 2 * 1
            p /= 2
        # the next block: the attacker's (alpha) and the reveal wins 2 of 2 if u <= 1, else the honest
        # block stands (0 of 1); the honest side's (beta) and its two blocks stand (0 of 2)
        if announce and u <= 1:
            r += p * alpha * 2
            d += p * alpha * 2
        else:
            d += p * alpha * 1
        d += p * beta * 2
    return r / d


def hand_policy(m, legal, hash_tie):
    a, h, k, x, pa, t = m.decode(np.arange(m.n))
    pol = np.full(m.n, HOLD)
    pol[(a == 2) & (h == 0)] = PUBLISH
    pol[h == 2] = GIVE_UP
    pol[(a == 0) & (h == 1)] = GIVE_UP
    pol[(a == 2) & (h == 1)] = np.where(legal[REVEAL], REVEAL, GIVE_UP)[(a == 2) & (h == 1)]
    if hash_tie:
        pol[(a == 1) & (h == 1) & legal[REVEAL]] = REVEAL
    assert legal[pol, np.arange(m.n)].all()
    return pol


@pytest.mark.parametrize("hash_tie,announce,expected", [
    (False, True, Fraction(970, 2773)),      # worked through by hand at alpha 2/5, w 2 (below)
    (True, True, Fraction(1000, 2623)),
    (False, False, Fraction(40, 163)),       # the same policy without the option: no reveal at 2 v 1
])
def test_hand_case(hash_tie, announce, expected):
    # alpha 2/5, w 2: z = 4/5, p_att 1/4, p_hon 3/8, q 3/8; two_first 2/5; match 3/8, 9/64, 27/320.
    #   plain:    r = 2/5 (4/5 + 3/8 * 4/5 + 9/64 * 4/5)                          = 97/200
    #             d = 3/5 + 2/5 (4/5 + (3/8 + 9/64) * 2 + 27/320 * 8/5)           = 2773/2000
    #   hash tie: r = 2/5 (4/5 + 3/16 + 3/16 * 4/5 + 9/64 * 4/5)                  = 1/2
    #             d = 3/5 + 2/5 (4/5 + 3/16 + 3/16 * 2 + 9/64 * 2 + 27/320 * 8/5) = 2623/2000
    #   off:      r = 2/5 * 4/5 = 8/25;  d = 3/5 + 2/5 (4/5 + 3/5 * 8/5)          = 163/125
    assert hand_share(Fraction(2, 5), 2, hash_tie, announce) == expected
    m = RevenueSoP(0.4, w=2, a_max=2, h_max=2, x_min=0, x_max=0, p_max=0, ties="v9", announce=announce)
    P, r, d, legal = m.tables()
    pol = hand_policy(m, legal, hash_tie)
    rows = np.arange(m.n)
    P_pi = sum(diags((pol == a).astype(float)) @ P[a] for a in range(4)).tocsr()
    g, _ = evaluate(P_pi, r[pol, rows], d[pol, rows], m.start)
    assert g == pytest.approx(float(expected), abs=1e-12)
    # another alpha and w, from the same formula
    m = RevenueSoP(0.3, w=4, a_max=2, h_max=2, x_min=0, x_max=0, p_max=0, ties="v9", announce=announce)
    P, r, d, legal = m.tables()
    pol = hand_policy(m, legal, hash_tie)
    rows = np.arange(m.n)
    P_pi = sum(diags((pol == a).astype(float)) @ P[a] for a in range(4)).tocsr()
    g, _ = evaluate(P_pi, r[pol, rows], d[pol, rows], m.start)
    assert g == pytest.approx(float(hand_share(Fraction(3, 10), 4, hash_tie, announce)), abs=1e-12)


def test_cli_flag(capsys):
    args = ["--alpha", "0.45", "--a-max", "2", "--h-max", "2", "--x-min", "-1", "--x-max", "1", "--p-max", "1",
            "--no-profile"]
    assert main(args) == 0
    off = json.loads(capsys.readouterr().out)
    assert main(args + ["--announce"]) == 0
    on = json.loads(capsys.readouterr().out)
    assert (off["announce"], on["announce"]) == (False, True)
    assert off["states"] == 71 * 12 and on["states"] == (66 * 33 + 5) * 12
    assert on["share"] >= off["share"] - 1e-12
    with pytest.raises(SystemExit):
        main(args + ["--announce", "--window", "none"])


# ---- structure of the u refinement and the exact replay ------------------------------------------

TINY = dict(alpha=0.45, a_max=2, h_max=2, x_min=-6, x_max=6, p_max=6)


def test_structural_lumping():
    m0 = RevenueSoP(**TINY)
    m1 = RevenueSoP(announce=True, **TINY)
    P0, r0, d0, l0 = m0.tables()
    P1, r1, d1, l1 = m1.tables()
    a, h, k, x, pa, t = m1.decode(np.arange(m1.n))
    j = m0.index(a, h, k, x, pa, t)
    L = csr_matrix((np.ones(m1.n), (np.arange(m1.n), j)), shape=(m1.n, m0.n))
    assert (r1 == r0[:, j]).all() and (d1 == d0[:, j]).all()
    in_win = (a >= 1) & (h == 1) & (k < WINDOW)
    for act in (HOLD, PUBLISH, GIVE_UP):
        assert (l1[act] == l0[act][j]).all()
        assert abs(P1[act] @ L - L @ P0[act]).max() < 1e-14
    assert (l1[REVEAL] >= l0[REVEAL][j]).all()
    assert (l1[REVEAL][~in_win] == l0[REVEAL][j][~in_win]).all()
    assert abs((P1[REVEAL] @ L - L @ P0[REVEAL])[~in_win]).max() < 1e-14


def test_match_tie_switch():
    kw = dict(announce=True, **TINY)
    m_on, m_no = RevenueSoP(**kw), RevenueSoP(match_tie=False, **kw)
    P1, r1, d1, l1 = m_on.tables()
    P2, r2, d2, l2 = m_no.tables()
    assert all(abs(A - B).nnz == 0 for A, B in zip(P1, P2))
    assert (r1 == r2).all() and (d1 == d2).all()
    for act in (HOLD, PUBLISH, GIVE_UP):
        assert (l1[act] == l2[act]).all()
    a, h, k, x, pa, t = m_on.decode(np.arange(m_on.n))
    u = m_on.decode_u(np.arange(m_on.n))
    tie = (a == 1) & (h == 1) & (k == 0) & (u == 0) & (t == 1)
    assert tie.any()
    assert ((l1[REVEAL] != l2[REVEAL]) <= tie).all()
    assert l1[REVEAL][tie].all() and not l2[REVEAL][tie].any()


@pytest.mark.parametrize("args,is_att,is_blk,want", [
    ((3, (0, 0, 0, 2, 0, 0, 1)), False, False, 4),
    ((3, (0, 0, 0, 1, 0, 0, 1)), False, False, 3),
    ((3, (1, 1, 0, 0, 0, 0, 0)), False, False, 4),
    ((0, (0, 0, 0, 0, 0, 0, 0)), False, True, 32),
    ((5, (1, 1, 0, 0, 0, 0, 0)), False, True, 5),
    ((5, (1, 0, 0, 0, 1, 0, 0)), False, False, 5),
    ((5, (0, 0, 0, 0, 0, 0, 0)), True, False, 5),
    ((5, (0, 0, 0, 0, 0, 0, 0)), True, True, 5),
    ((31, (1, 1, 0, 0, 0, 0, 0)), False, False, 32),
    ((32, (1, 1, 0, 0, 0, 0, 0)), False, False, 32),
])
def test_u_after_matches_rules(args, is_att, is_blk, want):
    assert _u_after(*args, is_att, is_blk) == want


def test_shadow_smoke_vectors():
    m = RevenueSoP(announce=True, **TINY)
    for k, u, want in ((14, 2, True), (12, 5, True), (5, U_OUT, False), (21, U_OUT, False)):
        assert bool(m.accept_in_window(2, 1, k, u, 0)) is want


def test_exact_replay_plumbing():
    kw = dict(a_max=3, h_max=3, x_min=-12, x_max=12, p_max=12)
    m0 = RevenueSoP(0.45, **kw)
    pol0 = solve(m0)[0]
    m1 = RevenueSoP(0.45, announce=True, **kw)
    a, h, k, x, pa, t = m1.decode(np.arange(m1.n))
    pol1 = pol0[m0.index(a, h, k, x, pa, t)]
    m1.accept_in_window = lambda *a, **kk: False
    e0 = exact_share(m0, pol0, 200_000, seed=3)
    e1 = exact_share(m1, pol1, 200_000, seed=3)
    assert (e1["attacker_blocks"], e1["honest_blocks"], e1["reveals"]) == (
        e0["attacker_blocks"], e0["honest_blocks"], e0["reveals"])
    assert e1["in_window_reveals"] == 0


def test_exact_replay_uses_in_window_reveals():
    m = RevenueSoP(announce=True, **LUMP[0])
    policy, _ = solve(m)
    res = exact_share(m, policy, 300_000, seed=1)
    assert res["in_window_reveals"] > 0
    assert res["reveals"] >= res["in_window_reveals"]
