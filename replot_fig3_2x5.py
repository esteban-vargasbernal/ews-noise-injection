"""Alternative layout for Figure 3, matching the one tried for Figure 2.

The same layout is applied here to the equal-power family
c^2 I + b 11^T swept over b/s_c^2.

Row 1, panels (a)-(e): the coupling sweep, one panel per network.
Row 2, panels (f)-(j): the common-noise sweep, one panel per network.

y label and y tick numbers appear only on (a) and (f); the parameter held
fixed in each row is off the axis label and belongs in the caption.  Each row
sweeps a different parameter, so each row keeps its own legend, placed
directly beneath it.

This script only redraws; it reads results/split_sampled.json, which
run_split_sampled.py --plot writes, and integrates nothing.

Usage
  python3 replot_fig3_2x5.py            -> figures/fig_split_sampled_2x5.pdf
"""
import json
import os
import string
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

import config
import run_split_sampled as S
from ewslib import sampling

SHOW_FLOOR = False
SHOW_THEORY = False
OUT_NAME = "fig_split_sampled_2x5.pdf"


def plot_2x5(res, out_name=OUT_NAME, show_theory=SHOW_THEORY,
             show_floor=SHOW_FLOOR):
    names = [n for n in config.NETWORKS if res.get(n)]
    ncol = len(names)
    floor = sampling.corr_floor(config.L_SAMPLES)
    x = np.array(S.SPLITS)

    fig, axes = plt.subplots(2, ncol, figsize=(2.30 * ncol, 5.70),
                             squeeze=False, sharey=True)

    cmapL = plt.get_cmap("viridis")
    COL_R = ("#67001F", "#CB181D", "#FB6A4A")

    def colour(row, m, n):
        return cmapL(0.12 + 0.76 * m / max(n - 1, 1)) if row == 0 else COL_R[m]

    letters = list(string.ascii_lowercase)
    for row, vals in enumerate((S.D_PLOT, S.SC_PLOT)):
        for col, name in enumerate(names):
            ax = axes[row, col]
            for m, v in enumerate(vals):
                tag = (S.tag_for(v, S.SC_REF) if row == 0
                       else S.tag_for(S.D_REF, v))
                rr = res[name].get(tag)
                if rr is None:
                    continue
                c = colour(row, m, len(vals))
                if show_theory:
                    ax.plot(x, rr["exact"], color=c, lw=1.1, alpha=0.5)
                ax.errorbar(x, rr["samp_mean"], yerr=rr["samp_sd"], color=c,
                            marker="o", ms=4.0, lw=1.2, elinewidth=1.0,
                            capsize=2.2, mfc="none", mew=1.2)
            if show_floor:
                ax.axhline(floor, color="0.35", ls=":", lw=1.1)
            ax.axvline(-1.0, color="#2C6A50", ls="--", lw=1.2)

            ax.set_ylim(0.0, 0.50)
            ax.yaxis.set_major_locator(FixedLocator([0.0, 0.1, 0.2, 0.3, 0.4,
                                                     0.5]))
            ax.tick_params(labelsize=11)
            # The b = 0 tick and its dotted line are dropped: b = 0 is not
            # referred to anywhere in the paper, and at this panel width the
            # -1 and 0 labels ran together.
            ax.xaxis.set_major_locator(FixedLocator([-1, 4, 8, 12]))
            ax.xaxis.set_minor_locator(NullLocator())

            ax.text(-0.02, 1.07, "(%s)" % letters[row * ncol + col],
                    transform=ax.transAxes, fontsize=17.5, ha="left",
                    va="bottom")
            # The curves rise with b/s_c^2 and fill the top right, so the
            # network name goes bottom right, where every curve in the
            # right-hand half stays above 0.119 (y axis runs to 0.50).
            ax.text(0.96, 0.05, name, transform=ax.transAxes, fontsize=11.5,
                    ha="right", va="bottom")

            if col == 0:
                ax.set_ylabel(r"$\langle|\rho_{ij}|\rangle_{i\neq j}$", fontsize=14)
            else:
                ax.tick_params(labelleft=False)
            ax.set_xlabel(r"$b/s_{\mathrm{c}}^2$", fontsize=13)

    fig.tight_layout(rect=(0, 0.06, 1, 0.99))
    fig.subplots_adjust(hspace=1.00, wspace=0.12)

    # Each row sweeps a different parameter, so each row keeps its own legend,
    # on one line directly beneath that row.
    for row, (vals, fmt) in enumerate(
            ((S.D_PLOT, r"$D=%.1f\,D_{\rm bif}$"),
             (S.SC_PLOT, r"$s_{\mathrm{c}}=%.2f$"))):
        h = [Line2D([], [], color=colour(row, m, len(vals)), marker="o",
                    ms=5.2, lw=1.4, mfc="none", mew=1.2, label=fmt % v)
             for m, v in enumerate(vals)]
        if row == 0:
            # Centre this legend in the gap between the rows: clear of the
            # x label of row 1 above it and of the (f)-(j) letters below it.
            top = axes[0, 0].get_position().y0 - 0.085
            bot = axes[1, 0].get_position().y1 + 0.080
            fig.legend(handles=h, loc="center", ncol=len(h), frameon=False,
                       fontsize=12.0, handlelength=2.0, columnspacing=2.2,
                       bbox_to_anchor=(0.5, 0.5 * (top + bot)))
        else:
            fig.legend(handles=h, loc="upper center", ncol=len(h),
                       frameon=False, fontsize=12.0, handlelength=2.0,
                       columnspacing=2.2,
                       bbox_to_anchor=(0.5,
                                       axes[1, 0].get_position().y0 - 0.095))

    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out = os.path.join(config.FIGURES_DIR, out_name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    path = os.path.join(config.RESULTS_DIR, "split_sampled.json")
    if not os.path.exists(path):
        raise SystemExit("run `python3 run_split_sampled.py --plot` first; "
                         "%s is missing" % path)
    with open(path) as fh:
        res = json.load(fh)
    print("wrote", plot_2x5(res))


if __name__ == "__main__":
    main()
