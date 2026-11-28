"""Figure 3, recomputed from SDE samples instead of the Lyapunov solution.

These panels must not assume knowledge of the Jacobian: F is treated as
unknown, so J cannot be estimated, and verifying the theory means using L
samples to form the sample covariance matrix and checking that the
off-diagonal entries of the estimated correlation matrix are reduced.

So <|rho_ij|> at u_0 = 0 is formed here from the sample covariance of
L = 100 samples of the nonlinear SDE, over N_REALIZATIONS realizations.  The
exact Lyapunov value is computed alongside and reported, but only as the
theory curve the samples are meant to verify -- the same lines-and-markers
treatment as Figure 5.

The floor matters and is reported with the results: with L samples the
statistic <|rho_hat_ij|> has expectation 0.0804 (L = 100) when the true
correlation is exactly zero, independently of N.  Any condition whose true
correlation is well below that reads as 0.08 in these panels; the sampled
figure can show that the injection removes the correlation, but not how far
below the floor it goes.

Conditions (same five as the published Figure 3)
  none      no injection,            Sigma_e = s^2 I + s_c^2 11^T
  des       design S_des             (model-free, needs neither J nor A)
  exact     exact injection          (benchmark; needs J_0)
  randdir   equal-power random direction  s_c^2 N (I - uu^T)
  randsplit equal-power random split      c^2 I + b 11^T

Outputs
  results/rho_sampled_<net>_<tag>.npz     one per (network, sweep point)
  results/rho_sampled.json                collected summary
  figures/fig_rho_sampled.pdf

Usage
  python3 run_rho_sampled.py --worker 0 --workers 4     compute (resumable)
  python3 run_rho_sampled.py --plot                     collect and draw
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

CONDITIONS = ("none", "des", "exact", "randdir", "randsplit")
LABEL = {
    "none": "no injection",
    "des": "Jacobian-free injection",
    "exact": "Jacobian-informed injection",
    "randdir": "random direction (equal power)",
    "randsplit": r"random split in $c^2I+b\mathbf{1}\mathbf{1}^\top$ (equal power)",
}
COLOR = {"none": "#7B5AA6", "des": "#1F4E9C", "exact": "#2C6A50",
         "randdir": "#C0392B", "randsplit": "#8A6D3B"}
MARKER = {"none": "^", "des": "o", "exact": "*", "randdir": "s", "randsplit": "v"}
LS = {"none": "--", "des": "-", "exact": "-", "randdir": ":", "randsplit": ":"}

# Conditions drawn in the figure.  The two equal-power benchmarks are
# computed and kept in the results, but Figure 3 shows only the three
# cases the paper compares: no injection and the two injections.
PLOT_CONDITIONS = ("none", "des", "exact")

R_RUNS = 100          # 30 runs is too few for these error bars

D_REF = config.D_OVER_DBIF          # 0.4
SC_REF = config.S_COM               # 0.05
D_VALUES = config.D_SWEEP           # (0.3, 0.4, 0.5, 0.6, 0.7)
SC_VALUES = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07)   # computed grid
SC_PLOT = (0.01, 0.02, 0.03, 0.04, 0.05)                 # plotted grid: five values, as for D   # common grid, shared with
                                             # Figures 4 and 6 (v9)


def tag_for(d_frac, sc):
    return "D%03d_sc%05d" % (round(d_frac * 100), round(sc * 100000))


def points():
    pts = [(d, SC_REF) for d in D_VALUES]
    pts += [(D_REF, sc) for sc in SC_VALUES if (D_REF, sc) not in pts]
    return pts


def injections(N, J0, s, sc, rng):
    """The injected covariance for each condition, plus its power."""
    out = {}
    out["none"] = None
    out["des"] = designs.s_des(N, sc)
    out["exact"] = designs.exact_injection(J0, s, sc)[0]
    out["randdir"] = designs.random_direction(N, sc, rng)
    out["randsplit"] = designs.random_split(N, sc, rng)
    return out


def run_point(name, d_frac, sc, R=None, verbose=True):
    """Sampled and exact <|rho_ij|> at u_0 = 0 for one (network, D, s_c)."""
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

    seed = abs(hash((config.SEED, name, tag_for(d_frac, sc)))) % (2 ** 31)
    rng = np.random.default_rng(seed)
    inj = injections(N, J0, s, sc, rng)

    rec = dict(network=name, N=N, d_frac=d_frac, sc=sc, D=D, D_bif=D_bif,
               R=R, L=config.L_SAMPLES,
               floor=sampling.corr_floor(config.L_SAMPLES))
    Sigma_e = designs.sigma_external(N, s, sc)

    for c in CONDITIONS:
        # --- exact: the theory value these samples are meant to verify -----
        Q = Sigma_e if inj[c] is None else Sigma_e + inj[c]
        C = lyapunov.solve(J0, Q)
        rec["exact_" + c] = float(lyapunov.mean_abs_offdiag_corr(C))

        # --- sampled: L samples of the nonlinear SDE -----------------------
        if c == "none":
            noise = sde.total_diffusion("none", N, s, sc)
        elif c == "des":
            noise = sde.total_diffusion("des", N, s, sc)
        elif c == "exact":
            noise = sde.total_diffusion("exact", N, s, sc, J0=J0)
        else:
            noise = sde.total_diffusion("matrix", N, s, sc, injection=inj[c])

        S, alive = sampling.samples_at_u(
            A, D, config.U0, r, noise, X0, R, rng, config.DT, config.BURN_IN,
            config.SAMPLE_GAP, config.L_SAMPLES, X_mid=X_mid)
        vals = sampling.mean_abs_corr_from_samples(S, alive)
        good = np.isfinite(vals)
        rec["samp_" + c] = vals.tolist()
        rec["samp_mean_" + c] = float(vals[good].mean()) if good.any() else float("nan")
        rec["samp_sd_" + c] = (float(vals[good].std(ddof=1))
                               if good.sum() > 1 else 0.0)
        rec["n_alive_" + c] = int(good.sum())
        rec["power_" + c] = (0.0 if inj[c] is None else designs.power(inj[c]))
        if verbose:
            print("    %-10s exact %.4f   sampled %.4f +- %.4f  (%d/%d alive)"
                  % (c, rec["exact_" + c], rec["samp_mean_" + c],
                     rec["samp_sd_" + c], rec["n_alive_" + c], R), flush=True)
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
                            "rho_sampled_R%d_%s_%s.npz" % (R_RUNS, name, tag))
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
                             "rho_sampled_R%d_%s_%s.npz" % (R_RUNS, name, tag))
            if not os.path.exists(p):
                continue
            d = np.load(p, allow_pickle=True)
            res[name][tag] = {k: (d[k].tolist() if d[k].ndim else d[k].item())
                              for k in d.files}
    return res


def plot(res, out_name="fig_rho_sampled.pdf", show_theory=False,
         conditions=PLOT_CONDITIONS, show_floor=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

    names = [n for n in config.NETWORKS if res.get(n)]
    floor = sampling.corr_floor(config.L_SAMPLES)
    fig, axes = plt.subplots(len(names), 2, figsize=(9.2, 2.30 * len(names)),
                             squeeze=False)
    for i, name in enumerate(names):
        for j in (0, 1):
            ax = axes[i, j]
            xs = D_VALUES if j == 0 else SC_PLOT
            for c in conditions:
                x, ye, ys, es = [], [], [], []
                for v in xs:
                    tag = tag_for(v, SC_REF) if j == 0 else tag_for(D_REF, v)
                    rr = res[name].get(tag)
                    if rr is None:
                        continue
                    x.append(v)
                    ye.append(rr["exact_" + c])
                    ys.append(rr["samp_mean_" + c])
                    es.append(rr["samp_sd_" + c])
                if not x:
                    continue
                if show_theory:
                    ax.plot(x, ye, color=COLOR[c], ls="-", lw=1.1, alpha=0.45)
                ax.errorbar(x, ys, yerr=es, color=COLOR[c], marker=MARKER[c],
                            ms=6.0, lw=1.4, ls=LS[c], elinewidth=1.2,
                            capsize=3.0, mfc="none", mew=1.4, alpha=0.9)
            if show_floor:
                ax.axhline(floor, color="0.35", ls=":", lw=1.1)
            ax.set_ylim(0.0, 0.80)
            ax.tick_params(labelsize=12)
            # label only the swept values, no minor ticks, and
            # no log scale on the right panels.
            ax.xaxis.set_major_locator(FixedLocator(list(xs)))
            ax.xaxis.set_major_formatter(FixedFormatter(
                ["%.1f" % v for v in xs] if j == 0
                else ["%.2f" % v for v in xs]))
            ax.xaxis.set_minor_locator(NullLocator())
            pad = 0.05 * (max(xs) - min(xs))
            ax.set_xlim(min(xs) - pad, max(xs) + pad)
            # the network name belongs inside the panel, in both
            # columns; the y axis shows the correlation.
            ax.text(0.03, 0.94, name, transform=ax.transAxes, fontsize=13,
                    ha="left", va="top")
            if i == len(names) - 1:
                ax.set_xlabel(r"$D/D_{\rm bif}$   ($s_c = 0.05$)" if j == 0
                              else r"$s_c$   ($D = 0.4\,D_{\rm bif}$)",
                              fontsize=14)
        axes[i, 0].set_ylabel(r"$\langle|\rho_{ij}|\rangle$", fontsize=14)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOR[c], ls=LS[c], lw=1.6,
                      marker=MARKER[c], ms=6.5, mfc="none", mew=1.4,
                      label=LABEL[c]) for c in conditions]
    if show_floor:
        handles.append(Line2D([], [], color="0.35", ls=":", lw=1.4,
                              label=r"finite-sample floor ($L=100$): $0.080$"))
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=12.5, handlelength=2.6, columnspacing=2.0,
               bbox_to_anchor=(0.5, -0.004))
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out = os.path.join(config.FIGURES_DIR, out_name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def report(res):
    floor = sampling.corr_floor(config.L_SAMPLES)
    print("Mean absolute off-diagonal correlation at u_0 = 0")
    print("exact = Lyapunov solution;  sampled = L=%d SDE samples, "
          "mean +- sd over %d realizations" % (config.L_SAMPLES,
                                               config.N_REALIZATIONS))
    print("finite-sample floor at L=%d: %.4f\n" % (config.L_SAMPLES, floor))
    for name in config.NETWORKS:
        if not res.get(name):
            continue
        print("--- %s" % name)
        for tag in sorted(res[name]):
            rr = res[name][tag]
            cells = []
            for c in CONDITIONS:
                cells.append("%s %.3f/%.3f" % (c[:4], rr["exact_" + c],
                                               rr["samp_mean_" + c]))
            print("    D=%.2f s_c=%.3f  %s"
                  % (rr["d_frac"], rr["sc"], "  ".join(cells)))
    print("\n(exact/sampled per condition)")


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
        path = os.path.join(config.RESULTS_DIR, "rho_sampled.json")
        with open(path, "w") as fh:
            json.dump(res, fh, indent=2)
        print("\nwrote %s\nwrote %s" % (out, path))
    else:
        compute(a.worker, a.workers)


if __name__ == "__main__":
    main()
