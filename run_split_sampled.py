"""Figure 4, recomputed from SDE samples instead of the Lyapunov solution.

Same change of method as run_rho_sampled.py, applied to the equal-power
family

    c^2 I + b 11^T ,    c^2 N + b N = P_des = s_c^2 N (N-1) ,

swept over the split b/s_c^2.  Equal power fixes c^2 = s_c^2 (N-1) - b, so
with b = beta s_c^2 the family is admissible exactly on -1 <= beta <= N-1:
the eigenvalues are c^2 (multiplicity N-1) and (s_c^2 + b)(N-1), and both are
nonnegative only there.  beta = -1 is the design S_des, beta = 0 the
isotropic injection.

<|rho_ij|> at u_0 = 0 is formed from the sample covariance of L = 100 SDE
samples, over N_REALIZATIONS realizations, with the Lyapunov value kept
alongside as the theory curve.  The finite-sample floor of 0.0804 at L = 100
applies here too and is drawn on the figure.

Outputs
  results/split_sampled_<net>_<tag>.npz
  results/split_sampled.json
  figures/fig_split_sampled.pdf

Usage
  python3 run_split_sampled.py --worker 0 --workers 6
  python3 run_split_sampled.py --plot
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from ewslib import networks, doublewell as dw, designs, lyapunov, sde, sampling

# Split values b/s_c^2.  -1 is the design, 0 the isotropic injection; the
# upper end is kept at 12 as in the published figure (the admissible limit is
# N-1, which is 29 for the N=30 networks).
SPLITS = (-1.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0)

D_VALUES = (0.3, 0.4, 0.5, 0.6, 0.7)        # left column, at s_c = 0.05
SC_VALUES = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07)
# Three values per panel are enough (0.01, 0.03, 0.05, and 0.3, 0.5, 0.7);
# five produce similar curves.  These control only which
# curves are DRAWN in Figure 4; the computed grids above are untouched, so
# reverting is a one-line change.
SC_PLOT = (0.01, 0.03, 0.05)
D_PLOT = (0.3, 0.5, 0.7)
R_RUNS = 100          # 30 runs is too few for these error bars

D_REF = 0.4
SC_REF = 0.05


def tag_for(d_frac, sc):
    return "D%03d_sc%05d" % (round(d_frac * 100), round(sc * 100000))


def points():
    pts = [(d, SC_REF) for d in D_VALUES]
    pts += [(D_REF, sc) for sc in SC_VALUES if (D_REF, sc) not in pts]
    return pts


def family(N, sc, beta):
    """c^2 I + b 11^T at the power of the design, for b = beta s_c^2."""
    b = beta * sc ** 2
    c2 = sc ** 2 * (N - 1) - b
    if c2 < -1e-12:
        raise ValueError("split %g exceeds N-1" % beta)
    return max(c2, 0.0) * np.eye(N) + b * np.ones((N, N))


def run_point(name, d_frac, sc, R=None, verbose=True):
    R = R or config.N_REALIZATIONS
    s = config.S_IND
    r = config.R
    A = networks.load(name)
    N = A.shape[0]
    D_bif = dw.find_D_bif(A, r)
    D = d_frac * D_bif

    X0, ok = dw.low_equilibrium(A, D, config.U0, r)
    if not ok:
        raise RuntimeError("no low equilibrium for %s at D=%.3f" % (name, d_frac))
    J0 = dw.jacobian(X0, A, D, r)
    X_mid, ok_mid = dw.tipping_threshold(A, D, config.U0, r, X0)
    if not ok_mid:
        X_mid = None

    seed = abs(hash((config.SEED, "split", name, tag_for(d_frac, sc)))) % (2 ** 31)
    rng = np.random.default_rng(seed)
    Sigma_e = designs.sigma_external(N, s, sc)

    rec = dict(network=name, N=N, d_frac=d_frac, sc=sc, D=D, D_bif=D_bif,
               R=R, L=config.L_SAMPLES, splits=list(SPLITS),
               floor=sampling.corr_floor(config.L_SAMPLES))
    ex, sm, ss, na = [], [], [], []
    for beta in SPLITS:
        S_inj = family(N, sc, beta)
        C = lyapunov.solve(J0, Sigma_e + S_inj)
        ex.append(float(lyapunov.mean_abs_offdiag_corr(C)))

        noise = sde.total_diffusion("matrix", N, s, sc, injection=S_inj)
        Smp, alive = sampling.samples_at_u(
            A, D, config.U0, r, noise, X0, R, rng, config.DT, config.BURN_IN,
            config.SAMPLE_GAP, config.L_SAMPLES, X_mid=X_mid)
        vals = sampling.mean_abs_corr_from_samples(Smp, alive)
        good = np.isfinite(vals)
        sm.append(float(vals[good].mean()) if good.any() else float("nan"))
        ss.append(float(vals[good].std(ddof=1)) if good.sum() > 1 else 0.0)
        na.append(int(good.sum()))
        if verbose:
            print("    b/s_c^2 = %5.1f   exact %.4f   sampled %.4f +- %.4f"
                  % (beta, ex[-1], sm[-1], ss[-1]), flush=True)
    rec.update(exact=ex, samp_mean=sm, samp_sd=ss, n_alive=na)
    return rec


def jobs():
    return [(n, d, sc) for n in networks.available()
            for d, sc in points()]


def compute(worker, workers):
    todo = jobs()[worker::workers]
    t0 = time.time()
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    for k, (name, d_frac, sc) in enumerate(todo, 1):
        tag = tag_for(d_frac, sc)
        path = os.path.join(config.RESULTS_DIR,
                            "split_sampled_R%d_%s_%s.npz" % (R_RUNS, name, tag))
        if os.path.exists(path):
            print("[w%d] skip %s %s" % (worker, name, tag), flush=True)
            continue
        print("[w%d] %d/%d  %s  D=%.2f D_bif  s_c=%.3f  (%.0f s)"
              % (worker, k, len(todo), name, d_frac, sc, time.time() - t0),
              flush=True)
        rec = run_point(name, d_frac, sc, R=R_RUNS)
        np.savez(path, **{k2: np.asarray(v) for k2, v in rec.items()})
    print("[w%d] done in %.0f s" % (worker, time.time() - t0), flush=True)


def collect():
    res = {}
    for name in config.NETWORKS:
        res[name] = {}
        for d_frac, sc in points():
            tag = tag_for(d_frac, sc)
            p = os.path.join(config.RESULTS_DIR,
                             "split_sampled_R%d_%s_%s.npz" % (R_RUNS, name, tag))
            if not os.path.exists(p):
                continue
            d = np.load(p, allow_pickle=True)
            res[name][tag] = {k: (d[k].tolist() if d[k].ndim else d[k].item())
                              for k in d.files}
    return res


def plot(res, out_name="fig_split_sampled.pdf", show_theory=False,
         show_floor=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from matplotlib.ticker import FixedLocator, NullLocator

    names = [n for n in config.NETWORKS if res.get(n)]
    floor = sampling.corr_floor(config.L_SAMPLES)
    x = np.array(SPLITS)
    fig, axes = plt.subplots(len(names), 2, figsize=(9.2, 2.30 * len(names)),
                             squeeze=False)
    # the right panels must not reuse the left panels' colours.
    # Left: viridis (purple -> teal -> yellow-green).  Right: a warm ramp.
    cmapL = plt.get_cmap("viridis")
    COL_R = ("#67001F", "#CB181D", "#FB6A4A")

    def colour(j, m, n):
        return cmapL(0.12 + 0.76 * m / max(n - 1, 1)) if j == 0 else COL_R[m]

    def for_column_fill(items, ncol):
        """matplotlib fills legend columns top-to-bottom; permute so the
        rendered grid reads row-major."""
        nrow = -(-len(items) // ncol)
        grid = [[None] * ncol for _ in range(nrow)]
        q = 0
        for rr_ in range(nrow):
            for cc_ in range(ncol):
                if q < len(items):
                    grid[rr_][cc_] = items[q]; q += 1
        return [grid[rr_][cc_] for cc_ in range(ncol) for rr_ in range(nrow)
                if grid[rr_][cc_] is not None]
    for i, name in enumerate(names):
        for j, vals in enumerate((D_PLOT, SC_PLOT)):
            ax = axes[i, j]
            for m, v in enumerate(vals):
                tag = tag_for(v, SC_REF) if j == 0 else tag_for(D_REF, v)
                rr = res[name].get(tag)
                if rr is None:
                    continue
                col = colour(j, m, len(vals))
                lab = (r"$D=%.1f\,D_{\rm bif}$" % v if j == 0
                       else r"$s_c=%.2f$" % v)
                if show_theory:
                    ax.plot(x, rr["exact"], color=col, lw=1.1, alpha=0.5)
                ax.errorbar(x, rr["samp_mean"], yerr=rr["samp_sd"], color=col,
                            marker="o", ms=5.0, lw=1.3, elinewidth=1.1,
                            capsize=2.6, mfc="none", mew=1.3, label=lab)
            if show_floor:
                ax.axhline(floor, color="0.35", ls=":", lw=1.1)
            ax.axvline(-1.0, color="#2C6A50", ls="--", lw=1.2)
            ax.axvline(0.0, color="0.55", ls=":", lw=1.1)
            ax.set_ylim(0.0, 0.50)
            ax.tick_params(labelsize=12)
            ax.xaxis.set_major_locator(FixedLocator([-1, 0, 4, 8, 12]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.text(0.17, 0.94, name, transform=ax.transAxes, fontsize=13,
                    ha="left", va="top")
            if i == len(names) - 1:
                ax.set_xlabel(r"$b/s_c^2$   ($s_c = 0.05$)" if j == 0
                              else r"$b/s_c^2$   ($D = 0.4\,D_{\rm bif}$)",
                              fontsize=14)
        axes[i, 0].set_ylabel(r"$\langle|\rho_{ij}|\rangle$", fontsize=14)

    # keep the panels clear; the two columns sweep different
    # parameters, so each gets its own legend under its own column.
    fig.tight_layout(rect=(0, 0.115, 1, 1))
    # Each column sweeps a different parameter, so each gets its own legend
    # block, centred under the column it belongs to.
    for j, (vals, fmt) in enumerate(
            ((D_PLOT, r"$D=%.1f\,D_{\rm bif}$"),
             (SC_PLOT, r"$s_c=%.2f$"))):
        h = [Line2D([], [], color=colour(j, m, len(vals)),
                    marker="o", ms=5.6, lw=1.4, mfc="none", mew=1.3,
                    label=fmt % v) for m, v in enumerate(vals)]
        box = axes[-1, j].get_position()
        # two columns per block, so the entries fit at a larger size
        fig.legend(handles=for_column_fill(h, 2), loc="lower center", ncol=2,
                   frameon=False, fontsize=13.0, handlelength=2.0,
                   columnspacing=1.6, labelspacing=0.45,
                   bbox_to_anchor=(box.x0 + 0.5 * box.width, 0.004))
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out = os.path.join(config.FIGURES_DIR, out_name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def report(res):
    floor = sampling.corr_floor(config.L_SAMPLES)
    print("Equal-power family c^2 I + b 11^T, <|rho_ij|> at u_0 = 0")
    print("finite-sample floor at L=%d: %.4f\n" % (config.L_SAMPLES, floor))
    print("%-12s %-8s %s" % ("network", "point",
                             "  ".join("%6.1f" % b for b in SPLITS)))
    for name in config.NETWORKS:
        if not res.get(name):
            continue
        for tag in sorted(res[name]):
            rr = res[name][tag]
            print("%-12s %-8s %s   exact"
                  % (name, "D%.1f/%.2f" % (rr["d_frac"], rr["sc"]),
                     "  ".join("%6.3f" % v for v in rr["exact"])))
            print("%-12s %-8s %s   sampled"
                  % ("", "", "  ".join("%6.3f" % v for v in rr["samp_mean"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.plot:
        res = collect()
        report(res)
        out = plot(res)
        path = os.path.join(config.RESULTS_DIR, "split_sampled.json")
        with open(path, "w") as fh:
            json.dump(res, fh, indent=2)
        print("\nwrote %s\nwrote %s" % (out, path))
    else:
        compute(a.worker, a.workers)


if __name__ == "__main__":
    main()
