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

# the blue and red bands were invisible at the alpha used in the
# 5x2 figure, the band edges read as markers and competed with the mean lines,
# and the V-bullet row needed a tighter y range.
BAND_ALPHA = dict(none=0.16, exact=0.45, des=0.45)
VLIM = (0.9, 3.0)


def plot_2x5(out_name=OUT_NAME):
    names = [n for n in config.NETWORKS
             if os.path.exists(os.path.join(config.RESULTS_DIR, E._stem(n)))]
    recs, data = [], {}
    for n in names:
        r, d = E.analyse(n)
        recs.append(r)
        data[n] = d
    ncol = len(recs)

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
                             alpha=BAND_ALPHA[c], lw=0, zorder=E.ZORDER[c])
            # No band edges: they read as markers and are confused with the
            # mean lines.  The band itself carries the spread.
            # Thin mean lines, so that they do not cover their own band:
            # the injected bands are about a third as wide as the grey one.
            axB.plot(uu[keep], mean[keep], color=E.COLOR[c], lw=1.2,
                     zorder=E.ZORDER[c] + 6)
        axB.set_ylim(*VLIM)

        pad = 0.02 * (uu.max() - uu.min())
        for row, ax in ((0, axT), (1, axB)):
            ax.set_xlim(uu.min() - pad, uu.max() + pad)
            ax.xaxis.set_minor_locator(NullLocator())
            ax.tick_params(labelsize=11)
            ax.set_xlabel(r"$u/u_{\rm bif}$", fontsize=13)
            ax.text(-0.02, 1.07, "(%s)" % letters[row * ncol + col],
                    transform=ax.transAxes, fontsize=17.5, ha="left",
                    va="bottom")
            # CV row: mid height on the left is the clear band, between the
            # no-injection curve (~0.08) and the two injected ones (~0.025),
            # so the name cannot go higher without hitting a curve.
            # V-bullet row: top left is clear, so the name sits there, in the
            # same place as in Figures 2 and 3.
            if row == 0:
                ax.text(0.04, 0.50, rec["network"], transform=ax.transAxes,
                        fontsize=11.5, ha="left", va="center")
            else:
                ax.text(0.04, 0.94, rec["network"], transform=ax.transAxes,
                        fontsize=11.5, ha="left", va="top")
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
    print("V-bullet y axis: %.2f to %.2f" % VLIM)
    return out


if __name__ == "__main__":
    print("wrote", plot_2x5())
