"""Sample covariance from SDE trajectories at a fixed control parameter.

The rest of the pipeline only ever needs V = (1/N) sum_i Chat_ii, so
sde.sample_at_u accumulates per-node sums and never forms the full matrix.
Figures 3 and 4 need the off-diagonal structure, so this module records the
whole sample and returns the full sample covariance per realization.

The Jacobian is treated as unknown, since F is not assumed known, so
verifying the theory means using L samples to compute the sample covariance
matrix and checking that the off-diagonal entries are reduced.

So the quantity plotted is <|rho_hat_ij|> formed from L samples of the
nonlinear SDE, not from the Lyapunov solution of the linearization.
"""
import numpy as np

from . import doublewell as dw


def samples_at_u(A, D, u, r, noise, X_low, R, rng, dt, burn_in, sample_gap,
                 n_samples, X_mid=None, check_every=50):
    """L samples of the state at one u, for R realizations run in lockstep.

    Returns (S, alive) where S has shape (R, n_samples, N) and alive is a
    boolean (R,) mask.  Rows of S for realizations that tipped are undefined
    and must be read through `alive`.
    """
    N = A.shape[0]
    X = np.repeat(np.asarray(X_low, dtype=float)[:, None], R, axis=1)
    thr = None if X_mid is None else np.asarray(X_mid, dtype=float)[:, None]
    sqrt_dt = np.sqrt(dt)
    alive = np.ones(R, dtype=bool)
    S = np.empty((R, n_samples, N))

    def advance(n_steps):
        nonlocal X, alive
        for k in range(n_steps):
            drift = dw.f(X, r) + u + D * (A @ X)
            X = X + drift * dt + noise.increment(N, R, sqrt_dt, rng)
            if (k + 1) % check_every == 0:
                bad = ~np.all(np.isfinite(X), axis=0)
                if thr is not None:
                    bad |= np.any(X > thr, axis=0)
                if bad.any():
                    alive &= ~bad
                    if not alive.any():
                        return False
                    X[:, bad] = np.asarray(X_low, dtype=float)[:, None]
        return alive.any()

    n_burn = int(round(burn_in / dt))
    n_gap = int(round(sample_gap / dt))
    if not advance(n_burn):
        return S, alive
    for j in range(n_samples):
        if not advance(n_gap):
            break
        S[:, j, :] = X.T
    return S, alive


def mean_abs_corr_from_samples(S, alive):
    """Mean absolute off-diagonal sample correlation, one value per realization.

    Returns an (R,) array with NaN where the realization did not survive.
    """
    R, L, N = S.shape
    iu = np.triu_indices(N, 1)
    out = np.full(R, np.nan)
    for rep in range(R):
        if not alive[rep]:
            continue
        X = S[rep]                          # (L, N)
        C = np.cov(X, rowvar=False)
        d = np.sqrt(np.clip(np.diag(C), 1e-300, None))
        rho = C / np.outer(d, d)
        out[rep] = float(np.abs(rho[iu]).mean())
    return out


def corr_floor(L):
    """E<|rho_hat_ij|> when the true correlation is zero.

    For iid Gaussian samples the null density of a sample correlation is
    proportional to (1-rho^2)^((L-4)/2), whose mean absolute value is
    2/[(L-2) B(1/2,(L-2)/2)].  It does not depend on N.  For L = 100 this is
    0.0804, so <|rho_hat|> measured from 100 samples cannot go below about
    0.08 however diagonal the true covariance is.
    """
    from math import lgamma, exp
    a, b = 0.5, (L - 2) / 2.0
    logB = lgamma(a) + lgamma(b) - lgamma(a + b)
    return 2.0 * (1.0 / (L - 2)) / exp(logB)
