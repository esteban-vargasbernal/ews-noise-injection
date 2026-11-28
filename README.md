# Noise injection on networked systems and correlation reduction for early warning signals

Code and data for the numerical results of

> E. Vargas Bernal and N. Masuda,
> *Noise injection on networked systems and correlation reduction for early warning signals.*

Early warning signals (EWSs) based on the variance of node states become noisy when
the nodes of a network are strongly correlated. This repository implements the two
noise injections proposed in the paper — the **Jacobian-informed** injection, which
uses the Jacobian of the deterministic dynamics, and the **Jacobian-free** injection,
which uses only the intensity `s_c` of the common noise — and reproduces every figure
and table in the paper that reports numerical results.

## What is here

```
config.py              All parameters of the paper in one place
make_tables.py         Tables 1 and 2
run_rho_sampled.py     Computes the results behind Figure 2
run_split_sampled.py   Computes the results behind Figure 3
run_expB_scatter.py    Computes the results behind Figure 4 (reads what run_fig6.py writes)
run_fig6.py            Computes the results behind Figure 5
run_sde_sweep.py       The sweep that run_fig6.py drives; not run directly
replot_fig2_2x5.py     Draws Figure 2 in the layout used in the paper
replot_fig3_2x5.py     Draws Figure 3, likewise
replot_fig4_2x5.py     Draws Figure 4, likewise
replot_fig5_2x5.py     Draws Figure 5, likewise
ewslib/                Library modules
  networks.py            loads the five adjacency matrices
  doublewell.py          coupled double-well system, equilibria, Jacobian, D_bif
  designs.py             the two noise injections and the equal-power family
  lyapunov.py            solves -J C - C J^T = Q
  sde.py                 Euler-Maruyama integration of the nonlinear SDE
  sampling.py            quasi-equilibrium sampling protocol
  stats.py               sample covariance, coefficient of variation, Kendall tau
adj_networks/          The three model networks as 0/1 adjacency matrices (CSV);
                       the two empirical networks are not redistributed (see below)
results/               Precomputed results, so the figures can be redrawn in seconds
figures/               Figure output; the *_2x5.pdf files are those in the paper
```

## Requirements

Python 3.9 or later with

```
numpy
scipy
matplotlib
```

Install them with `pip install -r requirements.txt`.

## The five networks

| Name | N | Description |
|---|---|---|
| `RRG` | 30 | Random regular graph |
| `GKK` | 30 | Goh–Kahng–Kim scale-free graph |
| `LFR` | 30 | Lancichinetti–Fortunato–Radicchi benchmark graph |
| `Macaque` | 47 | Macaque cortical connectome (not included, see below) |
| `Chesapeake` | 39 | Chesapeake Bay food web (not included, see below) |

Each file `adj_networks/adj_<name>.csv` holds a symmetric 0/1 matrix with one header
row. `ewslib.networks.load` symmetrises it and clears the diagonal, so that assumption
(A1) of the paper holds by construction.

### The two empirical networks

The two empirical networks belong to their original sources and are **not
redistributed here**. Only the three model networks are included.

The macaque network is the `cocomac47` network of the `macaque_neural` entry in the
Netzschleuder repository, <https://networks.skewed.de/net/macaque_neural>. It has 47
nodes and 505 directed edges; we make it undirected by placing an edge between two
regions whenever a connection is reported in either direction, which merges the 192
reciprocally connected pairs and leaves 313 undirected edges. The Chesapeake Bay
food web is from Baird and Ulanowicz (1989), as cited in the paper.

To run the parts of this code that need them, download each network, convert it to a
symmetric 0/1 matrix with one header row, and save it as `adj_networks/adj_Macaque.csv`
and `adj_networks/adj_Chesapeake.csv`.

Without those two files, `make_tables.py` and the `run_*.py` scripts skip the two
empirical networks and compute the three model networks as usual; `make_tables.py`
prints one line naming the networks it skipped. The four `replot_*.py` scripts read
the precomputed files in `results/`, which cover all five networks, and load no
adjacency matrix at all, so **every figure in the paper still redraws in full
without them**.

## Reproducing the figures and tables

All results are already in `results/`, so each figure can be redrawn immediately
from a fresh clone, with no integration:

| Paper | Command | Output |
|---|---|---|
| Figure 2 | `python3 replot_fig2_2x5.py` | `figures/fig_rho_sampled_2x5.pdf` |
| Figure 3 | `python3 replot_fig3_2x5.py` | `figures/fig_split_sampled_2x5.pdf` |
| Figure 4 | `python3 replot_fig4_2x5.py` | `figures/fig_expB_scatter_2x5.pdf` |
| Figure 5 | `python3 replot_fig5_2x5.py` | `figures/fig_tau_fig6_2x5.pdf` |
| Tables 1 and 2 | `python3 make_tables.py` | printed, and as LaTeX with `--latex` |

Figure 1 of the paper is a hand-drawn schematic and is not produced here.

The `replot_*` scripts only draw: they read the precomputed files in `results/` and
integrate nothing. The `run_*` scripts that produce those files also have a `--plot`
mode, which draws the same data in an earlier layout, one column per sweep
(`fig_rho_sampled.pdf`, `fig_split_sampled.pdf`, `fig_expB_scatter_R100.pdf`,
`fig_tau_fig6_v9.pdf`). Those are not the figures in the paper.

The file names that the scripts write differ from the names used in the manuscript
source; the mapping is

```
fig_rho_sampled_2x5.pdf    -> Figure 2   (mean absolute off-diagonal correlation)
fig_split_sampled_2x5.pdf  -> Figure 3   (the equal-power family c^2 I + b 11^T)
fig_expB_scatter_2x5.pdf   -> Figure 4   (coefficient of variation of the EWS)
fig_tau_fig6_2x5.pdf       -> Figure 5   (Kendall tau)
```

## Recomputing from scratch

The precomputed `results/` can be regenerated, at the cost of several hours of CPU
time. Each script writes one `.npz` per (network, sweep point) and **skips any point
already on disk**, so a run can be interrupted and resumed, and the work can be split
across processes with `--worker k --workers n`.

```bash
# Figure 2 — about 1 h on 5 processes
for k in 0 1 2 3 4; do python3 run_rho_sampled.py --worker $k --workers 5 & done; wait
python3 run_rho_sampled.py --plot     # writes results/rho_sampled.json
python3 replot_fig2_2x5.py            # Figure 2

# Figure 3 — about 30 min on 5 processes
for k in 0 1 2 3 4; do python3 run_split_sampled.py --worker $k --workers 5 & done; wait
python3 run_split_sampled.py --plot   # writes results/split_sampled.json
python3 replot_fig3_2x5.py            # Figure 3

# Figures 4 and 5 — about 4 h on 5 processes; both read the same sweep files
for k in 0 1 2 3 4; do python3 run_fig6.py --worker $k --workers 5 & done; wait
python3 run_fig6.py --plot      # writes results/tau_fig6_v9.json
python3 replot_fig5_2x5.py      # Figure 5
python3 run_expB_scatter.py     # Figure 4 data, from the same results/sweep_*_f6_*.npz
python3 replot_fig4_2x5.py      # Figure 4
```

To force a recomputation, move the relevant `results/*.npz` files aside first.

**`run_expB_scatter.py` depends on `run_fig6.py`.** It does not integrate anything
itself; it reads the sweep files `results/sweep_<network>_f6_D040_sc05000.npz` that
`run_fig6.py` writes, and reports the run-to-run scatter of the EWS over the same
realizations whose Kendall tau becomes Figure 5. Run `run_fig6.py` first.

## Parameters

Everything the paper fixes is in `config.py`, and nothing else hard-codes these values:

| Symbol | `config.py` | Value |
|---|---|---|
| `r_1, r_2, r_3` | `R` | `(1, 3, 5)` |
| `s` | `S_IND` | `0.05` |
| `s_c` | `S_COM` | `0.05` |
| `u_0` | `U0` | `0` |
| `D / D_bif` | `D_OVER_DBIF` | `0.4` |
| `L` | `L_SAMPLES` | `100` |
| time step | `DT` | `5e-3` |
| burn-in | `BURN_IN` | `20` time units |
| sample spacing | `SAMPLE_GAP` | `4` time units |
| seed | `SEED` | `20260909` |

The number of independent realizations is `R_RUNS = 100`, set at the top of each of
`run_rho_sampled.py`, `run_split_sampled.py` and `run_fig6.py`. `config.N_REALIZATIONS`
is the older default of 30 and is no longer used by these four scripts.

## Sampling protocol

The covariances behind every figure are **sample** covariances of the nonlinear SDE,
not solutions of the Lyapunov equation. At each value of the bifurcation parameter the
system is integrated with Euler–Maruyama at step `DT`, a burn-in of `BURN_IN` time
units is discarded, and `L_SAMPLES` states are recorded `SAMPLE_GAP` time units apart so
that they are effectively independent. The Lyapunov solution is computed alongside and
drawn as the theory curve that the samples are meant to verify.

With `L = 100` samples, the statistic `<|rho_ij|>` has expectation `0.0804` when the
true correlation is exactly zero, independently of `N`. Any condition whose true
correlation is well below that floor reads as about `0.08` in Figures 2 and 3.

## License

Released under the MIT License; see `LICENSE`.
