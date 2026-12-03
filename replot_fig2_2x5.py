"""Alternative layout for Figure 2: the panels in a 2 x 5 grid.

The five panels of a sweep go in one row, labelled (a) to (j).  Only (a) and
(f) carry y labels and y tick numbers, as the panels of a row share them.
Each panel is narrow, holding only five x values, and the parameter held
fixed is dropped from the x label.

Row 1, panels (a)-(e): the coupling sweep, one panel per network.
Row 2, panels (f)-(j): the common-noise sweep, one panel per network.

The fixed parameter of each row ($s_c = 0.05$ in row 1, $D = 0.4 D_bif$ in
row 2) is no longer on the axis label and belongs in the caption.

This script only redraws; it reads results/rho_sampled.json, which
run_rho_sampled.py --plot writes, and calls nothing that integrates.

Usage
  python3 replot_fig2_2x5.py            -> figures/fig_rho_sampled_2x5.pdf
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
import run_rho_sampled as R
from ewslib import sampling

ROTATE_SC = False          # 45-degree s_c tick labels; they fit flat at this width
SHOW_FLOOR = False
SHOW_THEORY = False
OUT_NAME = "fig_rho_sampled_2x5.pdf"


def plot_2x5(res, out_name=OUT_NAME, conditions=R.PLOT_CONDITIONS,
             show_theory=SHOW_THEORY, show_floor=SHOW_FLOOR):
    names = [n for n in config.NETWORKS if res.get(n)]
    ncol = len(names)
    floor = sampling.corr_floor(config.L_SAMPLES)

    # Narrower panels than the 5x2 version: each one carries only 5 x values.
    fig, axes = plt.subplots(2, ncol, figsize=(2.30 * ncol, 5.30),
                             squeeze=False, sharey=True)

    letters = list(string.ascii_lowercase)
    for row in (0, 1):                      # 0: D sweep, 1: s_c sweep
        xs = R.D_VALUES if row == 0 else R.SC_PLOT
        for col, name in enumerate(names):
            ax = axes[row, col]
            for c in conditions:
                x, ye, ys, es = [], [], [], []
                for v in xs:
                    tag = (R.tag_for(v, R.SC_REF) if row == 0
                           else R.tag_for(R.D_REF, v))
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
                    ax.plot(x, ye, color=R.COLOR[c], ls="-", lw=1.1, alpha=0.45)
                ax.errorbar(x, ys, yerr=es, color=R.COLOR[c],
                            marker=R.MARKER[c], ms=5.0, lw=1.3, ls=R.LS[c],
                            elinewidth=1.1, capsize=2.5, mfc="none", mew=1.3,
                            alpha=0.9)
            if show_floor:
                ax.axhline(floor, color="0.35", ls=":", lw=1.1)

            ax.set_ylim(0.0, 0.80)
            ax.yaxis.set_major_locator(FixedLocator([0.0, 0.2, 0.4, 0.6, 0.8]))
            ax.tick_params(labelsize=11)

            ax.xaxis.set_major_locator(FixedLocator(list(xs)))
            ax.xaxis.set_major_formatter(FixedFormatter(
                ["%.1f" % v for v in xs] if row == 0
                else ["%.2f" % v for v in xs]))
            ax.xaxis.set_minor_locator(NullLocator())
            if row == 1 and ROTATE_SC:
                for lab in ax.get_xticklabels():
                    lab.set_rotation(45)
                    lab.set_ha("right")
            pad = 0.07 * (max(xs) - min(xs))
            ax.set_xlim(min(xs) - pad, max(xs) + pad)

            # (a)-(j) above each panel; the network name inside it.
            ax.text(-0.02, 1.07, "(%s)" % letters[row * ncol + col],
                    transform=ax.transAxes, fontsize=17.5, ha="left",
                    va="bottom")
            ax.text(0.05, 0.94, name, transform=ax.transAxes, fontsize=11.5,
                    ha="left", va="top")

            # y label and y tick numbers only on (a) and (f)
            if col == 0:
                ax.set_ylabel(r"$\langle|\rho_{ij}|\rangle_{i\neq j}$", fontsize=14)
            else:
                ax.tick_params(labelleft=False)

            ax.set_xlabel(r"$D/D_{\rm bif}$" if row == 0 else r"$s_{\mathrm{c}}$",
                          fontsize=13)

    handles = [Line2D([], [], color=R.COLOR[c], ls=R.LS[c], lw=1.6,
                      marker=R.MARKER[c], ms=6.0, mfc="none", mew=1.3,
                      label=R.LABEL[c]) for c in conditions]
    if show_floor:
        handles.append(Line2D([], [], color="0.35", ls=":", lw=1.4,
                              label=r"finite-sample floor ($L=100$): $0.080$"))

    fig.tight_layout(rect=(0, 0.085, 1, 0.99))
    fig.subplots_adjust(hspace=0.70, wspace=0.12)
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=12.0, handlelength=2.6, columnspacing=2.0,
               bbox_to_anchor=(0.5, 0.0))

    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out = os.path.join(config.FIGURES_DIR, out_name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    path = os.path.join(config.RESULTS_DIR, "rho_sampled.json")
    if not os.path.exists(path):
        raise SystemExit("run `python3 run_rho_sampled.py --plot` first; "
                         "%s is missing" % path)
    with open(path) as fh:
        res = json.load(fh)
    print("wrote", plot_2x5(res))


if __name__ == "__main__":
    main()
