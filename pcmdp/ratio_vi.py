"""Ratio objectives on explicit tables by value iteration, for models beyond howard's sparse LU.

howard.solve_tables factors I - P_pi once per policy. On the SoP revenue model that took 5.9 h
at 4.55 M states (sop_rev_20261121, alpha 0.415, 15 policies), and the `announce` option of
sop_revenue multiplies the states by about 13 at the same caps. This solver needs only
matrix-vector products, so its memory is the tables' and its time is linear in the states.

The problem is howard's: maximise g = E[r] / E[d] per cycle through `start`. For a fixed rate
rho the cycle is a stochastic shortest-path problem with reward r - rho d and `start` as the
terminal state,

    V(s) = max over legal a of  r_a(s) - rho d_a(s) + sum_s' P_a(s, s') V(s'),

with V(start) taken as 0 on the right. W(rho), the right-hand side at `start`, is the best cycle
value: it falls as rho rises and g is its root. With D the expected d per cycle of the policy
that attains W(rho), Newton's step on W is rho + W / D, which is that policy's own ratio
(Dinkelbach). The steps rise to g from any rho below it.

Each fixed point is found by Jacobi sweeps (two buffers, so the result does not depend on the
thread count). The sweeps stop on an estimate of the remaining error, delta lam / (1 - lam),
with delta the last sweep's largest change and lam its measured decay per sweep: the change
alone understates the error by the factor 1 / (1 - lam).

Every policy must reach `start` with probability 1 from every state (howard needs unichain
policies; this is a little more). In sop_revenue the honest side can always win enough blocks
in a row to force a give-up, which leads to `start`.

With numba the sweeps run in parallel over the states; without it they use scipy's products.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.sparse import diags, vstack

try:
    from numba import njit, prange, set_num_threads
    HAVE_NUMBA = True
except ImportError:   # pragma: no cover
    HAVE_NUMBA = False

if HAVE_NUMBA:
    @njit(parallel=True, cache=True)
    def _bellman_nb(indptr, indices, data, r, d, legal, rho, V, out, pol):
        na, n = r.shape
        for i in prange(n):
            best = -np.inf
            arg = 0
            for a in range(na):
                if legal[a, i]:
                    row = a * n + i
                    q = r[a, i] - rho * d[a, i]
                    for j in range(indptr[row], indptr[row + 1]):
                        q += data[j] * V[indices[j]]
                    if q > best:
                        best = q
                        arg = a
            out[i] = best
            pol[i] = arg

    @njit(parallel=True, cache=True)
    def _eval_nb(indptr, indices, data, c, pol, V, out):
        n = c.shape[0]
        for i in prange(n):
            row = pol[i] * n + i
            q = c[i]
            for j in range(indptr[row], indptr[row + 1]):
                q += data[j] * V[indices[j]]
            out[i] = q


def _bellman_np(P, r, d, legal, rho, V, out, pol):
    out.fill(-np.inf)
    pol.fill(0)
    for a in range(len(P)):
        q = r[a] - rho * d[a] + P[a] @ V
        better = legal[a] & (q > out)
        out[better] = q[better]
        pol[better] = a


def _iterate(step, V, start, tol, check, max_sweeps, label, verbose, t0):
    """Jacobi sweeps V <- step(V) with V[start] held at 0. Returns V, the start row's value, sweeps."""
    buf = np.empty_like(V)
    V[start] = 0.0
    prev = None
    sweeps = 0
    while True:
        for _ in range(check):
            step(V, buf)
            W = float(buf[start])
            buf[start] = 0.0
            V, buf = buf, V
        sweeps += check
        delta = float(np.max(np.abs(V - buf)))
        if not np.isfinite(delta):
            raise FloatingPointError(f"{label}: non-finite values after {sweeps} sweeps")
        lam = (delta / prev) ** (1.0 / check) if prev and 0.0 < delta < prev else None
        est = delta * lam / (1.0 - lam) if lam is not None else np.inf
        if verbose:
            print(f"    {label}: sweeps={sweeps} delta={delta:.3e} est={est:.3e} W={W:.10e} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        if delta == 0.0 or est < tol:
            return V, W, sweeps
        if sweeps >= max_sweeps:
            raise RuntimeError(f"{label}: no convergence in {sweeps} sweeps (delta {delta:.3e})")
        prev = delta


def solve_tables_vi(P, r, d, legal, start, rho0: float, tol: float = 1e-10, sweep_tol: float = 1e-11,
                    check: int = 20, max_sweeps: int = 200000, max_outer: int = 60, threads: int = 0,
                    backend: str = "auto", verbose: bool = False):
    """The tables of howard.solve_tables, solved by value iteration. rho0 is a first guess of g
    (the ratio of any policy: the steps rise from below).

    Returns (policy, g, info). g is the final policy's own ratio R / D, evaluated apart from the
    last step; info has the outer steps, the sweeps, the last step and the last rho.
    """
    if backend not in ("auto", "numba", "numpy"):
        raise ValueError("backend must be 'auto', 'numba' or 'numpy'")
    if backend == "numba" and not HAVE_NUMBA:
        raise RuntimeError("numba is not installed")
    t0 = time.time()
    na, n = r.shape
    if not legal.any(axis=0).all():
        raise ValueError("a state has no legal action")
    rows = np.arange(n)
    pol = np.zeros(n, dtype=np.int64)
    use_nb = HAVE_NUMBA and backend != "numpy"
    if use_nb:
        if threads:
            set_num_threads(threads)
        S = vstack(P, format="csr")
        ip, ix, dx = S.indptr, S.indices, S.data
        r_c, d_c, legal_c = (np.ascontiguousarray(v) for v in (r, d, legal))

        def bellman(rho):
            return lambda V, out: _bellman_nb(ip, ix, dx, r_c, d_c, legal_c, rho, V, out, pol)

        def evaluator(c, cur):
            return lambda V, out: _eval_nb(ip, ix, dx, c, cur, V, out)
    else:
        def bellman(rho):
            return lambda V, out: _bellman_np(P, r, d, legal, rho, V, out, pol)

        def evaluator(c, cur):
            P_pi = sum(diags((cur == a).astype(float)) @ P[a] for a in range(na)).tocsr()

            def step(V, out):
                out[:] = c + P_pi @ V
            return step

    args = (start, sweep_tol, check, max_sweeps)
    rho = float(rho0)
    V, D = np.zeros(n), np.zeros(n)
    total = 0
    for it in range(1, max_outer + 1):
        V, W, s1 = _iterate(bellman(rho), V, *args, f"it {it} value", verbose, t0)
        cur = pol.copy()
        D, Dc, s2 = _iterate(evaluator(np.ascontiguousarray(d[cur, rows]), cur), D, *args,
                             f"it {it} cycle", verbose, t0)
        if not Dc > 0.0:
            raise RuntimeError(f"the cycle of the policy at step {it} settles no blocks (D = {Dc})")
        step = W / Dc
        rho += step
        total += s1 + s2
        if verbose:
            print(f"  vi it {it}: rho={rho:.10e} step={step:.3e} sweeps={s1}+{s2} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        if abs(step) < tol:
            break
    else:
        raise RuntimeError(f"no convergence in {max_outer} outer steps (last step {step:.3e})")
    R, Rc, s3 = _iterate(evaluator(np.ascontiguousarray(r[cur, rows]), cur), np.zeros(n), *args,
                         "final reward", verbose, t0)
    D, Dc, s4 = _iterate(evaluator(np.ascontiguousarray(d[cur, rows]), cur), D, *args,
                         "final cycle", verbose, t0)
    g = Rc / Dc
    info = {"outer": it, "sweeps": total + s3 + s4, "last_step": step, "rho": rho,
            "backend": "numba" if use_nb else "numpy"}
    return cur, g, info
