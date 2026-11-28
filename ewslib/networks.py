"""Load the five adjacency matrices used in the paper."""
import numpy as np
import os
import config


_MISSING = (
    "adjacency file not found: %s\n"
    "The repository ships the three model networks (RRG, GKK, LFR) only.\n"
    "The two empirical networks are not redistributed here; see the section\n"
    "'The two empirical networks' in README.md for where to download them."
)


def path_for(name, adj_dir=None):
    adj_dir = adj_dir or config.ADJ_DIR
    return os.path.join(adj_dir, "adj_%s.csv" % name)


def available(adj_dir=None):
    """The names in config.NETWORKS whose adjacency file is present."""
    return tuple(n for n in config.NETWORKS
                 if os.path.exists(path_for(n, adj_dir)))


def load(name, adj_dir=None):
    """Return the symmetric 0/1 adjacency matrix of a named network."""
    path = path_for(name, adj_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(_MISSING % path)
    A = np.loadtxt(path, delimiter=",", skiprows=1)
    A = np.asarray(A, dtype=float)
    if A.shape[0] != A.shape[1]:
        raise ValueError("%s: adjacency is %s, not square" % (name, A.shape))
    A = np.maximum(A, A.T)          # force undirected
    np.fill_diagonal(A, 0.0)        # no self-loops (assumption A1)
    return A


def summary(A):
    N = A.shape[0]
    deg = A.sum(axis=1)
    return dict(N=N, edges=int(A.sum() // 2), mean_degree=float(deg.mean()),
                max_degree=int(deg.max()), min_degree=int(deg.min()))
