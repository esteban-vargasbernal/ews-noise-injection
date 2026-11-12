"""Coupled double-well dynamics, Eq. (24) of the manuscript.

    dX_i = [ -(X_i-r1)(X_i-r2)(X_i-r3) + D sum_j a_ij X_j + u ] dt + noise

Everything here is deterministic: equilibria, the Jacobian Eq. (25),
the coupling D_bif at which the tipping point sits at u = 0, and u_bif
for a fixed D.
"""
import numpy as np


def f(x, r):
    r1, r2, r3 = r
    return -(x - r1) * (x - r2) * (x - r3)


def fprime(x, r):
    r1, r2, r3 = r
    return -((x - r2) * (x - r3) + (x - r1) * (x - r3) + (x - r1) * (x - r2))


def residual(X, A, D, u, r):
    return f(X, r) + u + D * (A @ X)


def jacobian(X, A, D, r):
    """Eq. (25): J = diag{F'(X_i*)} + D A."""
    return np.diag(fprime(X, r)) + D * A


def _newton(X0, A, D, u, r, tol=1e-12, maxit=100):
    X = X0.copy()
    for _ in range(maxit):
        G = residual(X, A, D, u, r)
        g = np.max(np.abs(G))
        if g < tol:
            return X, True
        J = jacobian(X, A, D, r)
        try:
            step = np.linalg.solve(J, -G)
        except np.linalg.LinAlgError:
            return X, False
        t = 1.0
        ok = False
        for _ in range(50):
            Xn = X + t * step
            if np.max(np.abs(residual(Xn, A, D, u, r))) < g:
                ok = True
                break
            t *= 0.5
        if not ok:
            return X, np.max(np.abs(residual(X, A, D, u, r))) < 1e-9
        X = Xn
    return X, np.max(np.abs(residual(X, A, D, u, r))) < 1e-9


def low_equilibrium(A, D, u, r, n_steps=60):
    """Track the low stable equilibrium by continuation from (D, u) = (0, 0).

    Returns (X*, ok).  ok is False when the branch has been lost, i.e. the
    saddle-node has already been passed.
    """
    N = A.shape[0]
    X = np.full(N, r[0])
    for Dk in np.linspace(0.0, D, n_steps + 1)[1:]:
        X, ok = _newton(X, A, Dk, 0.0, r)
        if not ok:
            return X, False
    if u != 0.0:
        for uk in np.linspace(0.0, u, n_steps + 1)[1:]:
            X, ok = _newton(X, A, D, uk, r)
            if not ok:
                return X, False
    return X, True


def tipping_threshold(A, D, u, r, X_low):
    """Per-node escape threshold: node i's own unstable middle equilibrium.

    Holding the neighbours of i at the low equilibrium, the drift of node i is
    the scalar cubic

        g_i(x) = -(x-r1)(x-r2)(x-r3) + (u + D c_i),   c_i = sum_j a_ij X*_j,

    whose lowest root is X*_i itself (that is the equilibrium condition) and
    whose middle root is the barrier node i must cross to leave the low well.
    This is what "the first node crosses the unstable middle equilibrium"
    means node by node, and unlike continuing the coupled unstable branch it
    is a closed-form cubic solve that cannot fail to converge.

    Returns (threshold, ok).  ok is False for any node whose cubic has lost
    its three real roots, i.e. whose local barrier has already vanished.
    """
    r1, r2, r3 = r
    e1 = r1 + r2 + r3
    e2 = r1 * r2 + r1 * r3 + r2 * r3
    e3 = r1 * r2 * r3
    c = A @ X_low
    thr = np.empty_like(X_low)
    ok = True
    for i in range(X_low.size):
        K = u + D * c[i]
        roots = np.roots([-1.0, e1, -e2, e3 + K])
        real = np.sort(roots[np.abs(roots.imag) < 1e-8].real)
        if real.size < 3:
            thr[i] = X_low[i]
            ok = False
        else:
            thr[i] = real[1]
    return thr, ok


def leading_eigenvalue(J):
    """Eigenvalue of J closest to zero from below (J symmetric here)."""
    return float(np.max(np.linalg.eigvalsh(0.5 * (J + J.T))))


def stable_at(A, D, u, r):
    X, ok = low_equilibrium(A, D, u, r)
    if not ok:
        return False, None, None
    J = jacobian(X, A, D, r)
    lam0 = leading_eigenvalue(J)
    return (lam0 < 0.0), X, J


def find_D_bif(A, r, lo=1e-4, hi=None, tol=1e-10):
    """Coupling at which the low equilibrium loses stability at u = 0."""
    if hi is None:
        hi = 8.0 / max(A.sum(axis=1).max(), 1.0)
        while stable_at(A, hi, 0.0, r)[0]:
            hi *= 1.5
            if hi > 1e4:
                raise RuntimeError("no D_bif found")
    if not stable_at(A, lo, 0.0, r)[0]:
        raise RuntimeError("unstable already at D = %g" % lo)
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        if stable_at(A, mid, 0.0, r)[0]:
            lo = mid
        else:
            hi = mid
    return lo


def find_u_bif(A, D, r, tol=1e-10):
    """Bifurcation parameter at fixed D."""
    lo, hi = 0.0, 1.0
    while stable_at(A, D, hi, r)[0]:
        hi *= 1.6
        if hi > 1e5:
            raise RuntimeError("no u_bif found")
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        if stable_at(A, D, mid, r)[0]:
            lo = mid
        else:
            hi = mid
    return lo
