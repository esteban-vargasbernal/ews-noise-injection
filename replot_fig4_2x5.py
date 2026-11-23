"""Alternative layout for Figure 4, matching the one used for Figures 2 and 3.

Row 1, panels (a)-(e): the coefficient of variation of the EWS, one panel per
network.
Row 2, panels (f)-(j): the normalized EWS V^bullet, one panel per network.

Unlike Figures 2 and 3, the two columns of the original figure are two
different quantities rather than two sweeps of one quantity, so the rows here
carry CV and V^bullet.  The rule that only (a) and (f) show y labels and y
tick numbers requires each row to share a y axis: the CV row already did
(0 to 0.10), and the V^bullet row is put on a common axis here, which the data
allow (every network lies between about 0.9 and 3.7).

This script only redraws; it reads the same results/sweep_*.npz files that
run_expB_scatter.py reads, and integrates nothing.

Usage
  python3 replot_fig4_2x5.py     -> figures/fig_expB_scatter_2x5.pdf
"""
import os
import string
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

import config
import run_expB_scatter as E

OUT_NAME = "fig_expB_scatter_2x5.pdf"
CV_TICKS = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10)


def plot_2x5(out_name=OUT_NAME):
    names = [n for n in config.NETWORKS
             if os.path.exists(os.path.join(config.RESULTS_DIR, E._stem(n)))]
    recs, data = [], {}
    for n in names:
        r, d = E.analyse(n)
        recs.append(r)
        data[n] = d
    ncol = len(recs)

    # Common y axis for the V^bullet row, from the data actually drawn.
    vmin, vmax = np.inf, -np.inf
    for rec in recs:
        d = data[rec["network"]]
        for c in E.CONDS:
            V = d["V_" + c]
            with np.errstate(invalid="ignore"):
                Vn = V / V[0][None, :]
            lo, hi, mean, keep = E.band(Vn)
            if keep.any():
                vmin = min(vmin, np.nanmin(lo[keep]))
                vmax = max(vmax, np.nanmax(hi[keep]))
    vpad = 0.05 * (vmax - vmin)
    vlim = (max(0.0, vmin - vpad), vmax + vpad)

    fig, axes = plt.subplots(2, ncol, figsize=(2.30 * ncol, 5.45),
                             squeeze=False)
    letters = list(string.ascii_lowercase)

    for col, rec in enumerate(recs):
        uu = np.array(rec["u_over_ubif"])
        d = data[rec["network"]]
        axT, axB = axes[0, col], axes[1, col]

        # --- row 1: coefficient of variation -------------------------------
        for c in E.CONDS:
            axT.plot(uu, rec[c]["cv_theory"], color=E.COLOR[c], lw=1.5)
            axT.plot(uu, rec[c]["cv_emp"], color=E.COLOR[c], ls="none",
                     marker="o", ms=3.6, mfc="none", mew=1.1)
        axT.set_ylim(0.0, 0.10)
        axT.yaxis.set_major_locator(FixedLocator(list(CV_TICKS)))
        axT.yaxis.set_major_formatter(FixedFormatter(
            ["%.2f" % v for v in CV_TICKS]))

        # --- row 2: normalized EWS -----------------------------------------
        for c in E.CONDS:
            V = d["V_" + c]
            with np.errstate(invalid="ignore"):
                Vn = V / V[0][None, :]
            lo, hi, mean, keep = E.band(Vn)
            axB.fill_between(uu[keep], lo[keep], hi[keep], color=E.COLOR[c],
                             alpha=E.BAND_ALPHA[c], lw=0, zorder=E.ZORDER[c])
            for edge in (lo, hi):
                axB.plot(uu[keep], edge[keep], color=E.COLOR[c], lw=1.0,
                         ls=E.EDGE[c], alpha=0.85, zorder=E.ZORDER[c] + 3)
            axB.plot(uu[keep], mean[keep], color=E.COLOR[c], lw=1.9,
                     zorder=E.ZORDER[c] + 6)
        axB.set_ylim(*vlim)

        pad = 0.02 * (uu.max() - uu.min())
        for row, ax in ((0, axT), (1, axB)):
            ax.set_xlim(uu.min() - pad, uu.max() + pad)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(labelsize=11)
            ax.set_xlabel(r"$u/u_{\rm bif}$", fontsize=13)
            ax.text(-0.02, 1.07, "(%s)" % letters[row * ncol + col],
                    transform=ax.transAxes, fontsize=17.5, ha="left",
                    va="bottom")
            # Mid height on the left is the clear band in both rows: in the
            # CV row it falls between the no-injection curve (~0.08) and the
            # two injected ones (~0.025), and in the V-bullet row the curves
            # are still near 1 at the left edge.
            ax.text(0.04, 0.50, rec["network"], transform=ax.transAxes,
                    fontsize=11.5, ha="left", va="center")
            if col == 0:
                ax.set_ylabel("CV" if row == 0 else r"$V^{\bullet}$",
                              fontsize=14)
            else:
                ax.tick_params(labelleft=False)

    handles = [Line2D([], [], color=E.COLOR[c], lw=1.8, marker="o", ms=5.0,
                      mfc="none", mew=1.2, label=E.LABEL[c]) for c in E.CONDS]
    fig.tight_layout(rect=(0, 0.075, 1, 0.99))
    fig.subplots_adjust(hspace=0.70, wspace=0.12)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               frameon=False, fontsize=12.0, handlelength=2.6,
               columnspacing=2.0,
               bbox_to_anchor=(0.5, axes[1, 0].get_position().y0 - 0.095))

    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out = os.path.join(config.FIGURES_DIR, out_name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("V-bullet common y axis: %.2f to %.2f" % vlim)
    return out


if __name__ == "__main__":
    print("wrote", plot_2x5())
