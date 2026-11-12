"""Global parameters for the EWS noise-injection numerics (paper v5).

Every number here is quoted from the manuscript so that the code and the
text cannot drift apart.  Section references are to v4 (4 Sept 2026).
"""
import os

# --- double-well system, Eq. (24) -------------------------------------------
R = (1.0, 3.0, 5.0)        # r1 < r2 < r3, as in the manuscript
S_IND = 0.05               # s   : independent per-node noise intensity
S_COM = 0.05               # s_c : common (environmental) noise intensity

# --- design point and sweeps, Sec. 3.2 --------------------------------------
U0 = 0.0                   # bifurcation parameter at which the noise is designed
D_OVER_DBIF = 0.4          # representative coupling, keeps eta <~ 0.2 (Fig. 8)
D_SWEEP = (0.3, 0.4, 0.5, 0.6, 0.7)
SC_SWEEP = (0.005, 0.01, 0.02, 0.05, 0.1)

# --- SDE sampling protocol, Sec. 3.2 ----------------------------------------
DT = 5e-3                  # Euler-Maruyama step
BURN_IN = 20.0             # time units discarded before sampling
SAMPLE_GAP = 4.0           # time units between recorded samples
L_SAMPLES = 100            # samples per covariance estimate
N_REALIZATIONS = 30        # independent SDE realizations (Figs. 6, 7)

# --- control-parameter grid --------------------------------------------------
# u runs from U0 up to U_FRAC_MAX * u_bif; a realization is terminated at the
# first u where a node tips, so the usable length varies by realization.
U_FRAC_MAX = 0.9
N_U = 31

# --- networks ----------------------------------------------------------------
NETWORKS = ("RRG", "GKK", "LFR", "Macaque", "Chesapeake")

_HERE = os.path.dirname(os.path.abspath(__file__))
ADJ_DIR = os.path.join(_HERE, "adj_networks")
RESULTS_DIR = os.path.join(_HERE, "results")
FIGURES_DIR = os.path.join(_HERE, "figures")

SEED = 20260909
