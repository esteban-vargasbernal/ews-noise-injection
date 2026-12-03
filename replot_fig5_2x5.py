"""Alternative layout for Figure 5, matching Figures 2, 3 and 4.

Row 1, panels (a)-(e): the coupling sweep, one panel per network.
Row 2, panels (f)-(j): the common-noise sweep, one panel per network.

Both rows already share the y axis (Kendall tau, 0 to 1), so y label and y
tick numbers appear only on (a) and (f).  The parameter held fixed in each row
is off the axis label and belongs in the caption.  The five series are the
same in both rows, so one legend serves the whole figure.

This script only redraws; it reads results/tau_fig6_v9.json, which
run_fig6.py --plot writes, and integrates nothing.

Usage
  python3 replot_fig5_2x5.py     -> figures/fig_tau_fig6_2x5.pdf
"""
import json
import os
import string
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

import config
import run_fig6 as F

OUT_NAME = "fig_tau_fig6_2x5.pdf"


def plot_2x5(res, out_name=OUT_NAME):
    names = [n for n in config.NETWORKS if res.get(n)]
    ncol = len(names)

    fig, axes = plt.subplots(2, ncol, figsize=(2.30 * ncol, 5.45),
                             squeeze=False, sharey=True)
    letters = list(string.ascii_lowercase)

    for row, (xs, fixed, xlab) in enumerate([
            (F.D_VALUES, F.S_C_REF, r"$D/D_{\rm bif}$"),
            (F.SC_VALUES, F.D_REF, r"$s_{\mathrm{c}}$")]):
        for col, name in enumerate(names):
            ax = axes[row, col]
            for c in F.SERIES:
                x, y, e = [], [], []
                for v in xs:
                    tag = (F.tag_for(v, fixed) if row == 0
                           else F.tag_for(fixed, v))
                    rr = res[name].get(tag)
                    if rr is None or rr["tau"][c]["mean"] is None:
                        continue
                    x.append(v)
                    y.append(rr["tau"][c]["mean"])
                    e.append(rr["tau"][c]["sd"])
                if x:
                    ax.errorbar(x, y, yerr=e, color=F.COLOR[c],
                                marker=F.MARKER[c], ms=4.6, lw=1.3,
                                elinewidth=1.1, capsize=2.6,
                                mfc=F.FILL[c] if F.FILL[c] else F.COLOR[c],
                                mew=1.3)

            ax.xaxis.set_major_locator(FixedLocator(list(xs)))
            ax.xaxis.set_major_formatter(FixedFormatter(
                ["%.1f" % v for v in xs] if row == 0
                else ["%.2f" % v for v in xs]))
            ax.xaxis.set_minor_locator(NullLocator())
            pad = 0.07 * (max(xs) - min(xs))
            ax.set_xlim(min(xs) - pad, max(xs) + pad)

            ax.set_ylim(0.0, 1.0)
            ax.yaxis.set_major_locator(
                FixedLocator([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))
            ax.tick_params(labelsize=11)

            ax.text(-0.02, 1.07, "(%s)" % letters[row * ncol + col],
                    transform=ax.transAxes, fontsize=17.5, ha="left",
                    va="bottom")
            # Every series stays above 0.548 at the left of every panel, so
            # the bottom left corner is clear.
            ax.text(0.05, 0.05, name, transform=ax.transAxes, fontsize=11.5,
                    ha="left", va="bottom")

            if col == 0:
                ax.set_ylabel(r"$\tau$", fontsize=14)
            else:
                ax.tick_params(labelleft=False)
            ax.set_xlabel(xlab, fontsize=13)

    handles = [Line2D([], [], color=F.COLOR[c], marker=F.MARKER[c], ms=5.6,
                      lw=1.4, mfc=F.FILL[c] if F.FILL[c] else F.COLOR[c],
                      mew=1.3, label=F.LABEL[c]) for c in F.SERIES]
    fig.tight_layout(rect=(0, 0.075, 1, 0.99))
    fig.subplots_adjust(hspace=0.70, wspace=0.12)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               frameon=False, fontsize=11.0, handlelength=2.2,
               columnspacing=1.5,
               bbox_to_anchor=(0.5, axes[1, 0].get_position().y0 - 0.095))

    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out = os.path.join(config.FIGURES_DIR, out_name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    path = os.path.join(config.RESULTS_DIR, "tau_fig6_v9.json")
    if not os.path.exists(path):
        raise SystemExit("run `python3 run_fig6.py --plot` first; "
                         "%s is missing" % path)
    with open(path) as fh:
        res = json.load(fh)["results"]
    print("wrote", plot_2x5(res))


if __name__ == "__main__":
    main()
