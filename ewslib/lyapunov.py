"""Stationary covariance of an OU process, without scipy.

For dZ = J Z dt + B dW the stationary covariance solves
    -J C - C J^T = B B^T = Q.
The Jacobian of the double-well system on an undirected network is
symmetric, so an eigendecomposition gives C in closed form:
    C = V [ Qtil_ij / (-lam_i - lam_j) ] V^T,   Qtil = V^T Q V.
The general (non-symmetric) branch falls back to the Bartels-Stewart-free
Kronecker solve, which is fine at the sizes used here (N <= 47).
"""
import numpy as np


def solve(J, Q, symmetric=None):
    J = np.asarray(J, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if symmetric is None:
        symmetric = np.allclose(J, J.T, atol=1e-10)
    if symmetric:
        lam, V = np.linalg.eigh(0.5 * (J + J.T))
        if np.max(lam) >= 0.0:
            raise ValueError("Jacobian is not stable: lam_max = %g" % np.max(lam))
        Qt = V.T @ Q @ V
        denom = -(lam[:, None] + lam[None, :])
        C = V @ (Qt / denom) @ V.T
        return 0.5 * (C + C.T)
    N = J.shape[0]
    I = np.eye(N)
    M = -(np.kron(I, J) + np.kron(J, I))
    C = np.linalg.solve(M, Q.reshape(-1)).reshape(N, N)
    return 0.5 * (C + C.T)


def correlation(C):
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def mean_abs_offdiag_corr(C):
    R = correlation(C)
    N = R.shape[0]
    off = ~np.eye(N, dtype=bool)
    return float(np.abs(R[off]).mean())
