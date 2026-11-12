"""Experiment B: three conditions and run-to-run scatter in the Fig. 5 panels.

The question tested here: comparing the three cases (no injection,
Jacobian-informed injection, Jacobian-free injection), does the Jacobian-free
injection show smaller run-to-run fluctuations than the Jacobian-informed
one, given that its CV is the same while its noise power is about 20% lower?

The answer is no.  CV(C,L) = sqrt(2/(L-1)) ||C||_F/Tr(C)
is invariant under C -> alpha C, so injected power cannot change the scatter
except through the shape of C.  Both injections drive C to a multiple of the
identity, so both sit on the floor sqrt(2/[N(L-1)]) and their run-to-run
scatter should be equal despite the 11-23% power difference.

Outputs
  results/expB_scatter.json  empirical CV per condition per u, with theory
  figures/fig_expB_scatter.pdf

Usage:  python3 run_expB_scatter.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

CONDS = ("none", "exact", "des")

# Which sweep file the figure is built from.  The v9 run stores the
# representative point (D = 0.4 D_bif, s_c = 0.05) at R = 100 under the
# f6 tag; set TAG = None to fall back to the old R = 30 base sweep.
TAG = "f6_D040_sc05000"
_R_USED = [config.N_REALIZATIONS]
LABEL = dict(none="no injection",
             exact="Jacobian-informed injection",
             des="Jacobian-free injection")
COLOR = dict(none="0.35", exact="#C0392B", des="#1F4E9C")
MIN_ALIVE = 8       # need enough surviving realizations for a scatter estimate

# Right-column bands.  "sd" is mean +- 1 standard deviation: its width is
# exactly mean x CV, so the right column states the same quantity as the left
# one and the two are read together.  "iqr" (25-75%) is the robust
# alternative; "minmax" shows the full envelope but is not a statistic -- its
# expected width grows with the number of realizations, so it is only
# comparable across conditions at equal sample size.  Bands are drawn only
# where at least BAND_MIN_ALIVE realizations are still running.
BAND_KIND = "sd"
BAND_MIN_ALIVE = 8
BAND_ALPHA = dict(none=0.15, exact=0.22, des=0.22)
EDGE = dict(none="-", exact="--", des=":")
ZORDER = dict(none=1, exact=2, des=3)


def band(Vn, kind=BAND_KIND, min_alive=BAND_MIN_ALIVE):
    """Lower edge, upper edge, mean and validity mask of the trajectory band."""
    n = np.sum(np.isfinite(Vn), axis=1)
    keep = n >= min_alive
    lo = np.full(Vn.shape[0], np.nan)
    hi = np.full(Vn.shape[0], np.nan)
    mean = np.full(Vn.shape[0], np.nan)
    if keep.any():
        rows = Vn[keep]
        m = np.nanmean(rows, axis=1)
        if kind == "sd":
            sd = np.nanstd(rows, axis=1, ddof=1)
            lo[keep] = m - sd
            hi[keep] = m + sd
        elif kind == "iqr":
            lo[keep] = np.nanpercentile(rows, 25, axis=1)
            hi[keep] = np.nanpercentile(rows, 75, axis=1)
        else:
            lo[keep] = np.nanmin(rows, axis=1)
            hi[keep] = np.nanmax(rows, axis=1)
        mean[keep] = m
    return lo, hi, mean, keep


def empirical(V, min_alive=MIN_ALIVE):
    """Across-realization mean, sd and CV of V at each u (NaN-aware)."""
    n = np.sum(np.isfinite(V), axis=1)
    mean = np.full(V.shape[0], np.nan)
    sd = np.full(V.shape[0], np.nan)
    ok = n >= min_alive
    if ok.any():
        mean[ok] = np.nanmean(V[ok], axis=1)
        sd[ok] = np.nanstd(V[ok], axis=1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cv = sd / mean
    return mean, sd, cv, n


def _stem(name):
    return "sweep_%s.npz" % name if TAG is None else "sweep_%s_%s.npz" % (name, TAG)


def analyse(name):
    d = np.load(os.path.join(config.RESULTS_DIR, _stem(name)),
                allow_pickle=True)
    u = d["u_grid"]
    ub = float(d["u_bif"])
    _R_USED[0] = int(d["R"])
    rec = dict(network=name, N=int(d["N"]), u_bif=ub,
               u_over_ubif=(u / ub).tolist(),
               cv_floor=float(d["cv_floor"]),
               P_des=float(d["P_des"]), P_exact=float(d["P_exact"]))
    for c in CONDS:
        mean, sd, cv, n = empirical(d["V_" + c])
        rec[c] = dict(mean=mean.tolist(), sd=sd.tolist(), cv_emp=cv.tolist(),
                      n_alive=n.tolist(),
                      cv_theory=d["cv_theory_" + c].tolist())
    return rec, d


def main():
    names = [n for n in (sys.argv[1:] or list(config.NETWORKS))
             if os.path.exists(os.path.join(config.RESULTS_DIR, _stem(n)))]
    if not names:
        print("no sweeps found")
        return

    recs, data = [], {}

    for n in names:
        r, d = analyse(n)
        recs.append(r)
        data[n] = d

    # ---- table: empirical CV at three representative u ---------------------
    print("Experiment B - run-to-run scatter of the EWS across realizations")
    print("Empirical CV = sd(V)/mean(V) over surviving realizations; "
          "theory from Eq. (18).\n")
    targets = (0.0, 0.3, 0.6)
    for rec in recs:
        uu = np.array(rec["u_over_ubif"])
        print("--- %s   (N=%d, floor = %.4f, P_exact/P_des = %.2f)"
              % (rec["network"], rec["N"], rec["cv_floor"],
                 rec["P_exact"] / rec["P_des"]))
        print("    %-10s %s" % ("u/u_bif", "  ".join("%16.2f" % t for t in targets)))
        for c in CONDS:
            cells = []
            for t in targets:
                k = int(np.argmin(np.abs(uu - t)))
                emp = rec[c]["cv_emp"][k]
                th = rec[c]["cv_theory"][k]
                cells.append("%7s/%-8s" % (
                    "nan" if emp is None or not np.isfinite(emp) else "%.4f" % emp,
                    "nan" if not np.isfinite(th) else "%.4f" % th))
            print("    %-10s %s" % (LABEL[c].replace("$", "").replace("\\rm ", ""),
                                    "  ".join(cells)))
        print("    (empirical / theory)")

    # ---- the specific comparison tested here -------------------------
    print("\nDoes 11-23%% less injected power give S_des a smaller scatter?")
    print("%-12s %10s %10s %10s   %s" % ("network", "CV exact", "CV S_des",
                                         "ratio", "prediction: ratio ~ 1"))
    for rec in recs:
        uu = np.array(rec["u_over_ubif"])
        sel = (uu <= 0.6)
        a = np.array(rec["exact"]["cv_emp"], dtype=float)[sel]
        b = np.array(rec["des"]["cv_emp"], dtype=float)[sel]
        m = np.isfinite(a) & np.isfinite(b)
        if not m.any():
            continue
        print("%-12s %10.4f %10.4f %10.3f" % (rec["network"], a[m].mean(),
                                              b[m].mean(), b[m].mean() / a[m].mean()))

    # ---- figure ------------------------------------------------------------
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    nrow = len(recs)
    fig, axes = plt.subplots(nrow, 2, figsize=(9.0, 2.40 * nrow), squeeze=False)
    CV_TICKS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10)
    for i, rec in enumerate(recs):
        uu = np.array(rec["u_over_ubif"])
        d = data[rec["network"]]
        axL, axR = axes[i, 0], axes[i, 1]

        for c in CONDS:
            axL.plot(uu, rec[c]["cv_theory"], color=COLOR[c], lw=1.6)
            axL.plot(uu, rec[c]["cv_emp"], color=COLOR[c], ls="none", marker="o",
                     ms=4.4, mfc="none", mew=1.3)
        # one common y axis for the five left panels.
        axL.set_ylim(0.0, 0.10)
        axL.yaxis.set_major_locator(FixedLocator(list(CV_TICKS)))
        axL.yaxis.set_major_formatter(FixedFormatter(
            ["%.2f" % v for v in CV_TICKS]))
        axL.set_ylabel("CV", fontsize=14)

        for c in CONDS:
            V = d["V_" + c]
            V0 = V[0]
            with np.errstate(invalid="ignore"):
                Vn = V / V0[None, :]
            lo, hi, mean, keep = band(Vn)
            axR.fill_between(uu[keep], lo[keep], hi[keep], color=COLOR[c],
                             alpha=BAND_ALPHA[c], lw=0, zorder=ZORDER[c])
            for edge in (lo, hi):
                axR.plot(uu[keep], edge[keep], color=COLOR[c], lw=1.2,
                         ls=EDGE[c], alpha=0.85, zorder=ZORDER[c] + 3)
            axR.plot(uu[keep], mean[keep], color=COLOR[c], lw=2.2,
                     zorder=ZORDER[c] + 6)
        axR.set_ylabel(r"$V^{\bullet}$", fontsize=14)

        # same x range left and right; network name in the panel.
        pad = 0.02 * (uu.max() - uu.min())
        for ax in (axL, axR):
            ax.set_xlim(uu.min() - pad, uu.max() + pad)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(labelsize=12)
            ax.text(0.03, 0.50, rec["network"], transform=ax.transAxes,
                    fontsize=13, ha="left", va="center")

        if i == nrow - 1:
            axL.set_xlabel(r"$u/u_{\rm bif}$", fontsize=14)
            axR.set_xlabel(r"$u/u_{\rm bif}$", fontsize=14)

    from matplotlib.lines import Line2D
    # the shaded band is explained in the caption, not the legend.
    handles = [Line2D([], [], color=COLOR[c], lw=1.8, marker="o", ms=5.4,
                      mfc="none", mew=1.3, label=LABEL[c]) for c in CONDS]
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=12.0, handlelength=2.6, columnspacing=2.0,
               bbox_to_anchor=(0.5, -0.004))
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out_pdf = os.path.join(config.FIGURES_DIR,
                           "fig_expB_scatter.pdf" if TAG is None
                           else "fig_expB_scatter_R%d.pdf" % _R_USED[0])
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    out = os.path.join(config.RESULTS_DIR, "expB_scatter.json")
    with open(out, "w") as fh:
        json.dump(recs, fh, indent=2)
    print("\nwrote %s\nwrote %s" % (out, out_pdf))


if __name__ == "__main__":
    main()
