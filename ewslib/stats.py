"""EWS estimator, coefficient of variation, Kendall tau (no scipy)."""
import numpy as np


def ews_from_samples(Z):
    """Unnormalized variance EWS  V = (1/N) sum_i Chat_ii  from samples.

    Z has shape (L, N) or (L, N, R); the average is over nodes and the
    variance over the L samples (unbiased, ddof=1).
    """
    var = np.var(Z, axis=0, ddof=1)
    return var.mean(axis=0)


def cv_theory(C, L):
    """Eq. (18): CV = sqrt(2/(L-1)) ||C||_F / Trace(C)."""
    C = np.asarray(C, dtype=float)
    return float(np.sqrt(2.0 / (L - 1)) * np.linalg.norm(C, "fro") / np.trace(C))


def cv_floor(N, L):
    """Eq. (19): the floor sqrt(2/[N(L-1)]), attained iff C is a multiple of I."""
    return float(np.sqrt(2.0 / (N * (L - 1))))


def kendall_tau(x, y):
    """Kendall tau-b, O(n^2).  n is at most a few tens here."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if n < 2:
        return np.nan
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    iu = np.triu_indices(n, 1)
    sx, sy = np.sign(dx[iu]), np.sign(dy[iu])
    conc = float(np.sum(sx * sy))
    n0 = sx.size
    n1 = float(np.sum(sx == 0))
    n2 = float(np.sum(sy == 0))
    denom = np.sqrt((n0 - n1) * (n0 - n2))
    if denom == 0:
        return np.nan
    return conc / denom
