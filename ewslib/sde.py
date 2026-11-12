"""Euler-Maruyama sampling of the coupled double-well at quasi-equilibrium.

Protocol (Sec. 3.2 of the manuscript, and the requirement that
CV and Kendall tau come from SDE trajectories rather than from Gaussian draws
against the Lyapunov covariance):

  * start from the deterministic low equilibrium at the current u,
  * integrate with step DT, discard BURN_IN time units,
  * record L_SAMPLES samples spaced SAMPLE_GAP time units apart,
  * form the sample covariance and take V = (1/N) sum_i Chat_ii.

A realization is terminated the first time any node crosses the unstable
middle equilibrium; that u contributes no EWS value, and the realization
takes no further u.  All realizations are advanced in lockstep as columns of
an (N, R) state matrix.
"""
import numpy as np

from . import doublewell as dw


class Noise(object):
    """Diffusion of the *total* system: external noise plus any injection."""

    def __init__(self, kind, **kw):
        self.kind = kind
        self.__dict__.update(kw)

    @classmethod
    def independent_plus_common(cls, s, sc):
        return cls("ind_common", s=float(s), sc=float(sc))

    @classmethod
    def isotropic(cls, sigma):
        return cls("iso", sigma=float(sigma))

    @classmethod
    def full(cls, root):
        return cls("full", root=np.asarray(root, dtype=float))

    def increment(self, N, R, sqrt_dt, rng, out=None):
        if self.kind == "iso":
            return (self.sigma * sqrt_dt) * rng.standard_normal((N, R))
        if self.kind == "ind_common":
            z = rng.standard_normal((N, R))
            zc = rng.standard_normal((1, R))
            return sqrt_dt * (self.s * z + self.sc * zc)
        z = rng.standard_normal((N, R))
        return sqrt_dt * (self.root @ z)


def total_diffusion(kind, N, s, sc, J0=None, injection=None):
    """Build the Noise object for a named condition.

    'none'     : Sigma_e = s^2 I + s_c^2 11^T
    'des'      : Sigma_e + S_des = (s^2 + N s_c^2) I   (isotropic, exact identity)
    'exact'    : Sigma_e + Delta_ex = beta(-J_0 - J_0^T)
    'matrix'   : Sigma_e + injection, for the benchmark injections
    """
    from . import designs
    if kind == "none":
        return Noise.independent_plus_common(s, sc)
    if kind == "des":
        return Noise.isotropic(np.sqrt(s ** 2 + N * sc ** 2))
    if kind == "exact":
        Delta, _ = designs.exact_injection(J0, s, sc)
        Sigma = designs.sigma_external(N, s, sc) + Delta
        return Noise.full(designs.diffusion_root(Sigma))
    if kind == "matrix":
        Sigma = designs.sigma_external(N, s, sc) + injection
        return Noise.full(designs.diffusion_root(Sigma))
    raise ValueError("unknown condition %r" % kind)


def sample_at_u(A, D, u, r, noise, X_low, X_mid, R, rng, dt, burn_in,
                sample_gap, n_samples, active=None, check_every=50):
    """Run R realizations at one u.

    Returns (V, tipped) where V has shape (R,) with NaN for realizations that
    tipped or were already inactive, and tipped is a boolean (R,) mask of the
    realizations that tipped during this run.
    """
    N = A.shape[0]
    if active is None:
        active = np.ones(R, dtype=bool)
    tipped = np.zeros(R, dtype=bool)
    V = np.full(R, np.nan)
    if not active.any():
        return V, tipped

    idx = np.flatnonzero(active)
    Ra = idx.size
    X = np.repeat(X_low[:, None], Ra, axis=1)
    thr = X_mid[:, None]
    sqrt_dt = np.sqrt(dt)
    alive = np.ones(Ra, dtype=bool)

    n_burn = int(round(burn_in / dt))
    n_gap = int(round(sample_gap / dt))

    ssum = np.zeros((N, Ra))
    ssq = np.zeros((N, Ra))

    def advance(n_steps):
        nonlocal X, alive
        for k in range(n_steps):
            drift = dw.f(X, r) + u + D * (A @ X)
            X = X + drift * dt + noise.increment(N, Ra, sqrt_dt, rng)
            if (k + 1) % check_every == 0:
                bad = np.any(X > thr, axis=0) | ~np.all(np.isfinite(X), axis=0)
                if bad.any():
                    alive &= ~bad
                    if not alive.any():
                        return False
                    X[:, bad] = X_low[:, None]   # frozen; masked out below
        return alive.any()

    if not advance(n_burn):
        tipped[idx] = True
        return V, tipped

    for _ in range(n_samples):
        if not advance(n_gap):
            break
        ssum += X
        ssq += X * X

    got = np.zeros(Ra, dtype=int) + n_samples
    var = (ssq - ssum ** 2 / n_samples) / (n_samples - 1)
    Vi = var.mean(axis=0)

    V_local = np.full(Ra, np.nan)
    V_local[alive] = Vi[alive]
    V[idx] = V_local
    tipped[idx] = ~alive
    return V, tipped


def sweep_u(A, D, r, u_grid, noise, R, rng, dt, burn_in, sample_gap,
            n_samples, progress=None):
    """Walk u upward, terminating each realization at its first tipping.

    Returns dict with
      V      : (n_u, R) EWS values, NaN where the realization had stopped,
      n_used : (R,) number of control-parameter values usable per realization.
    """
    n_u = len(u_grid)
    V = np.full((n_u, R), np.nan)
    active = np.ones(R, dtype=bool)
    n_used = np.zeros(R, dtype=int)

    for k, u in enumerate(u_grid):
        if not active.any():
            break
        X_low, ok_lo = dw.low_equilibrium(A, D, u, r)
        if not ok_lo:
            break
        X_mid, ok_mid = dw.tipping_threshold(A, D, u, r, X_low)
        if not ok_mid:
            break
        Vk, tipped = sample_at_u(A, D, u, r, noise, X_low, X_mid, R, rng,
                                 dt, burn_in, sample_gap, n_samples,
                                 active=active)
        V[k] = Vk
        good = active & ~tipped & np.isfinite(Vk)
        n_used[good] += 1
        active = good
        if progress is not None:
            progress(k, u, int(active.sum()))
    return dict(V=V, n_used=n_used)
