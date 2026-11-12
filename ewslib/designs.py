"""Noise designs: the external noise, S_des, the exact injection, benchmarks.

Naming follows the manuscript:
  Sigma_e   = B_e B_e^T = s^2 I + s_c^2 1 1^T          (external noise)
  S_des     = N s_c^2 I - s_c^2 1 1^T                  (Eq. 15, model-free)
  Delta_ex  = beta (-J_0 - J_0^T) - Sigma_e            (Eq. 7/11, needs J_0)

Note the identity that makes S_des work: Sigma_e + S_des = (s^2 + N s_c^2) I,
i.e. the design cancels the common-noise direction exactly and leaves an
isotropic total diffusion.  Nothing in S_des uses J or A.
"""
import numpy as np


def sigma_external(N, s, sc):
    return s ** 2 * np.eye(N) + sc ** 2 * np.ones((N, N))


def s_des(N, sc):
    """Eq. (15).  PSD with a single zero eigenvalue along the all-ones vector."""
    return N * sc ** 2 * np.eye(N) - sc ** 2 * np.ones((N, N))


def power(S):
    """Injected power P = Trace(Delta B Delta B^T)."""
    return float(np.trace(S))


def power_des(N, sc):
    """P_des = s_c^2 N (N-1), the closed form quoted in Sec. 2.2.2."""
    return sc ** 2 * N * (N - 1)


def beta_exact(J0, s, sc, N):
    """beta = (s^2 + s_c^2 N) / (2 |lam_0|), Eq. (6) with B_0 B_0^T = -J - J^T."""
    B0 = -(J0 + J0.T)
    lam_min = float(np.min(np.linalg.eigvalsh(0.5 * (B0 + B0.T))))
    if lam_min <= 0:
        raise ValueError("-J-J^T is not positive definite (min eig %g)" % lam_min)
    return (s ** 2 + sc ** 2 * N) / lam_min


def exact_injection(J0, s, sc):
    """Eq. (11): Delta B Delta B^T = beta(-J_0 - J_0^T) - Sigma_e.

    Returns (Delta, beta).  Requires the Jacobian, and is used in this paper
    only as the benchmark 'exact injection'.
    """
    N = J0.shape[0]
    beta = beta_exact(J0, s, sc, N)
    Delta = beta * (-(J0 + J0.T)) - sigma_external(N, s, sc)
    return Delta, beta


def random_direction(N, sc, rng):
    """Equal-power benchmark s_c^2 N (I - u u^T), u uniform on the unit sphere.

    The scale is fixed so that Trace = s_c^2 N (N-1) = P_des.
    """
    u = rng.standard_normal(N)
    u /= np.linalg.norm(u)
    return sc ** 2 * N * (np.eye(N) - np.outer(u, u))


def random_split(N, sc, rng):
    """Equal-power benchmark c^2 I + b 1 1^T with s_c^2 N(N-1) = c^2 N + b N."""
    P = sc ** 2 * N * (N - 1)
    # c^2 N + b N = P, with b >= -c^2 (positive semidefiniteness).
    b = rng.uniform(-P / (N * (N + 0.0)), P / N)
    c2 = P / N - b
    if c2 < 0:
        c2, b = P / N, 0.0
    return c2 * np.eye(N) + b * np.ones((N, N))


def eta_proximity(J, A, D):
    """Proximity-to-bifurcation parameter eta = mu / (r - mu), Appendix A.5.

    r = max_i |J_ii|, Jtil = J + r I >= 0 entrywise, mu = rho(Jtil),
    |lam_0| = r - mu.
    """
    N = J.shape[0]
    r = float(np.max(np.abs(np.diag(J))))
    Jt = J + r * np.eye(N)
    mu = float(np.max(np.linalg.eigvalsh(0.5 * (Jt + Jt.T))))
    lam0_abs = r - mu
    return mu / lam0_abs, mu, lam0_abs


def diffusion_root(Sigma, tol=1e-12):
    """Symmetric PSD square root, used to drive the SDE."""
    w, V = np.linalg.eigh(0.5 * (Sigma + Sigma.T))
    if w.min() < -1e-8 * max(1.0, w.max()):
        raise ValueError("diffusion matrix not PSD: min eig %g" % w.min())
    w = np.clip(w, 0.0, None)
    return V @ np.diag(np.sqrt(w)) @ V.T
