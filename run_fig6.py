"""Figure 6 for v9: Kendall tau across both sweeps, at R = 100 realizations.

Merges run_tau_sweeps.py (Figure 6) and run_expA_matched_tau.py (Figure 7).
The settings: 100 runs rather than 30; at least five control parameter values
per panel, over a wider range of x; and the matched no-injection results
folded into this figure as a mean and an error bar.

The matching rule, which replaces the per-realization matching used earlier:
at each control parameter value there are 200 injected runs, 100 under each
injection.  Take the average number of control parameter values reached
before the first tipping over those 200 runs, truncate each of the 100
no-injection runs at that number, compute tau for each, and report the mean
and the standard deviation.

So the matched length is ONE number per operating point,

    m = round( mean over the 200 injected runs of n_used ),

and every no-injection run is truncated to its first m control-parameter
values.  Error bars are standard deviations over realizations, not standard
errors.

Four series per panel
  no injection (full)      each run over the length it reaches on its own
  no injection (matched)   the same runs truncated to m
  exact injection          the Jacobian-based injection of Sec. 2.2.1
  design S_des             the model-free design of Sec. 2.2.2

Sweeps (5 values each)
  left  : D/D_bif in {0.3, 0.4, 0.5, 0.6, 0.7}  at s_c = 0.05
  right : s_c in {0.01, 0.02, 0.03, 0.05, 0.07}  at D = 0.4 D_bif

s_c = 0.1 was run first and then dropped from the sweep: there
P_des = s_c^2 N(N-1) is large enough to tip the system immediately (on
Macaque the injected runs reach 0.92 of 31 control-parameter values on
average, so no Kendall tau can be formed).  Those results are kept in
results/sweep_*_f6_D040_sc10000.npz and are quoted in the text as the
upper limit of the usable range.

Each (network, point) is written to results/sweep_<net>_<tag>.npz and skipped
if already present, so the job is resumable and shardable:

    python3 run_fig6.py --worker 0 --workers 6
    ...
    python3 run_fig6.py --plot
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from ewslib import networks, stats
from run_sde_sweep import run_network

R_RUNS = 100                                    # 30 runs is too few
D_VALUES = (0.30, 0.40, 0.50, 0.60, 0.70)       # at s_c = S_C_REF
SC_VALUES = (0.01, 0.02, 0.03, 0.04, 0.05)      # at D  = D_REF * D_bif
D_REF = 0.40
S_C_REF = 0.05

MIN_POINTS = 4          # below this a per-realization Kendall tau is meaningless

SERIES = ("none_full", "none_matched", "none_last", "exact", "des")
LABEL = {
    # exactly these three strings, in this order.
    "none_full": "no injection, full",
    "none_matched": "no injection, first",
    "none_last": "no injection, last",
    "exact": "Jacobian-informed injection",
    "des": "Jacobian-free injection",
}
# "no injection, full" is the default scenario, so black.
COLOR = {"none_full": "black", "none_matched": "#7B5AA6", "none_last": "#E08214",
         "exact": "#C0392B", "des": "#1F4E9C"}
MARKER = {"none_full": "s", "none_matched": "D", "none_last": "v", "exact": "^", "des": "o"}
FILL = {"none_full": "none", "none_matched": "none", "none_last": "none", "exact": None, "des": None}


def tag_for(d_frac, sc):
    return "f6_D%03d_sc%05d" % (round(d_frac * 100), round(sc * 100000))


def points():
    """The unique (d_frac, s_c) points the two sweeps need."""
    pts = [(d, S_C_REF) for d in D_VALUES]
    pts += [(D_REF, sc) for sc in SC_VALUES if (D_REF, sc) not in pts]
    return pts


def jobs():
    return [(n, d, sc) for n in networks.available()
            for d, sc in points()]


def compute(worker, workers):
    todo = jobs()[worker::workers]
    t0 = time.time()
    for k, (name, d_frac, sc) in enumerate(todo, 1):
        tag = tag_for(d_frac, sc)
        path = os.path.join(config.RESULTS_DIR, "sweep_%s_%s.npz" % (name, tag))
        if os.path.exists(path):
            print("[w%d] skip %s %s (done)" % (worker, name, tag), flush=True)
            continue
        print("[w%d] %d/%d  %s  D=%.2f D_bif  s_c=%.3f   (%.0f s elapsed)"
              % (worker, k, len(todo), name, d_frac, sc, time.time() - t0),
              flush=True)
        run_network(name, R=R_RUNS, d_frac=d_frac, sc=sc, tag=tag, verbose=False)
    print("[w%d] finished in %.0f s" % (worker, time.time() - t0), flush=True)


# ------------------------------------------------------------------ analysis --

def tau_of(path):
    """The four series at one operating point, with the matching rule."""
    d = np.load(path, allow_pickle=True)
    u = d["u_grid"]
    R = int(d["R"])
    n_none = d["n_used_none"].astype(int)
    n_ex = d["n_used_exact"].astype(int)
    n_des = d["n_used_des"].astype(int)

    # the single matched length: mean over the 200 injected runs
    m = int(round(float(np.concatenate([n_ex, n_des]).mean())))
    m = max(MIN_POINTS, min(m, len(u)))

    def taus(V, lengths, ends=None):
        """Kendall tau per realization.  ends=None takes the FIRST `lengths`
        values; otherwise the window ends at `ends` (the last
        m values are the ones nearest the transition, so that window is the
        one most favourable to the no-injection case)."""
        out = []
        for rep in range(R):
            L = int(lengths[rep])
            if L >= MIN_POINTS:
                sl = slice(0, L) if ends is None \
                    else slice(int(ends[rep]) - L, int(ends[rep]))
                t = stats.kendall_tau(u[sl], V[sl, rep])
                if np.isfinite(t):
                    out.append(t)
        return np.asarray(out, dtype=float)

    series = {}
    series["none_full"] = taus(d["V_none"], n_none)
    series["none_matched"] = taus(d["V_none"], np.minimum(n_none, m))
    series["none_last"] = taus(d["V_none"], np.minimum(n_none, m), ends=n_none)
    series["exact"] = taus(d["V_exact"], n_ex)
    series["des"] = taus(d["V_des"], n_des)

    rec = dict(R=R, m_matched=m,
               n_used_mean=dict(none=float(n_none.mean()),
                                exact=float(n_ex.mean()),
                                des=float(n_des.mean())),
               n_u=int(len(u)))
    for k, t in series.items():
        rec[k] = dict(mean=float(t.mean()) if t.size else None,
                      sd=float(t.std(ddof=1)) if t.size > 1 else 0.0,
                      n=int(t.size))
    return rec


def collect():
    res = {}
    for name in config.NETWORKS:
        res[name] = {}
        for d_frac, sc in points():
            tag = tag_for(d_frac, sc)
            p = os.path.join(config.RESULTS_DIR, "sweep_%s_%s.npz" % (name, tag))
            if os.path.exists(p):
                res[name][tag] = dict(d_frac=d_frac, s_c=sc, tau=tau_of(p))
    return res


def plot(res, out_name="fig_tau_fig6_v9.pdf"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

    names = [n for n in config.NETWORKS if res.get(n)]
    fig, axes = plt.subplots(len(names), 2, figsize=(9.0, 2.30 * len(names)),
                             squeeze=False, sharey=True)
    for i, name in enumerate(names):
        for j, (xs, fixed, xlab) in enumerate([
                (D_VALUES, S_C_REF, r"$D/D_{\rm bif}$   ($s_c = 0.05$)"),
                (SC_VALUES, D_REF, r"$s_c$   ($D = 0.4\,D_{\rm bif}$)")]):
            ax = axes[i, j]
            for c in SERIES:
                x, y, e = [], [], []
                for v in xs:
                    tag = tag_for(v, fixed) if j == 0 else tag_for(fixed, v)
                    rr = res[name].get(tag)
                    if rr is None or rr["tau"][c]["mean"] is None:
                        continue
                    x.append(v)
                    y.append(rr["tau"][c]["mean"])
                    e.append(rr["tau"][c]["sd"])
                if x:
                    ax.errorbar(x, y, yerr=e, color=COLOR[c], marker=MARKER[c],
                                ms=6.0, lw=1.4, elinewidth=1.2, capsize=3.0,
                                mfc=FILL[c] if FILL[c] else COLOR[c], mew=1.4)
            # label only the swept values, no minor ticks, and no
            # log scale on the right panels.
            ax.xaxis.set_major_locator(FixedLocator(list(xs)))
            ax.xaxis.set_major_formatter(FixedFormatter(
                ["%.1f" % v for v in xs] if j == 0
                else ["%.2f" % v for v in xs]))
            ax.xaxis.set_minor_locator(NullLocator())
            pad = 0.05 * (max(xs) - min(xs))
            ax.set_xlim(min(xs) - pad, max(xs) + pad)
            # ymin exactly 0 and ymax exactly 1.
            ax.set_ylim(0.0, 1.0)
            ax.yaxis.set_major_locator(FixedLocator([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))
            ax.tick_params(labelsize=12)
            # the network name belongs inside the panel, in both columns
            ax.text(0.03, 0.06, name, transform=ax.transAxes, fontsize=13,
                    ha="left", va="bottom")
            if i == len(names) - 1:
                ax.set_xlabel(xlab, fontsize=14)
        # y label is just tau
        axes[i, 0].set_ylabel(r"$\tau$", fontsize=14)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOR[c], marker=MARKER[c], ms=6.5, lw=1.4,
                      mfc=FILL[c] if FILL[c] else COLOR[c], mew=1.4,
                      label=LABEL[c]) for c in SERIES]
    fig.tight_layout(rect=(0, 0.072, 1, 1))
    # matplotlib fills legend entries down COLUMNS, so passing the handles in
    # reading order scrambles the displayed order.  Permute them so that the
    # rendered grid reads row-major: three entries on the first row
    # ("no injection, full / first / last") and two on the second
    # ("Jacobian-informed / Jacobian-free injection").
    def _for_column_fill(items, ncol):
        nrow = -(-len(items) // ncol)
        grid = [[None] * ncol for _ in range(nrow)]
        k = 0
        for r in range(nrow):
            for c in range(ncol):
                if k < len(items):
                    grid[r][c] = items[k]
                    k += 1
        return [grid[r][c] for c in range(ncol) for r in range(nrow)
                if grid[r][c] is not None]

    LEG_NCOL = 3
    fig.legend(handles=_for_column_fill(handles, LEG_NCOL), loc="lower center",
               ncol=LEG_NCOL, frameon=False, fontsize=12.5, handlelength=2.4,
               columnspacing=2.0, labelspacing=0.5,
               bbox_to_anchor=(0.5, -0.004))
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    out = os.path.join(config.FIGURES_DIR, out_name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def report(res):
    print("Kendall tau, mean +- sd over %d realizations\n" % R_RUNS)
    lo = {c: 1.0 for c in SERIES}
    hi = {c: 0.0 for c in SERIES}
    for name in config.NETWORKS:
        if not res.get(name):
            continue
        print("--- %s" % name)
        for tag in sorted(res[name]):
            rr = res[name][tag]
            t = rr["tau"]
            cells = []
            for c in SERIES:
                v = t[c]
                cells.append("%-14s %s" % (
                    LABEL[c].replace("$", "").replace("\\rm ", ""),
                    "n/a" if v["mean"] is None else "%.3f+-%.3f" % (v["mean"], v["sd"])))
                if v["mean"] is not None:
                    lo[c] = min(lo[c], v["mean"]); hi[c] = max(hi[c], v["mean"])
            print("    D=%.2f s_c=%.3f  m=%2d of %d   %s"
                  % (rr["d_frac"], rr["s_c"], t["m_matched"], t["n_u"],
                     "   ".join(cells)))
    print("\nRANGES ACROSS BOTH SWEEPS")
    for c in SERIES:
        print("  %-24s %.2f - %.2f" % (LABEL[c].replace("$", "").replace("\\rm ", ""),
                                       lo[c], hi[c]))
    return {c: [lo[c], hi[c]] for c in SERIES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.plot:
        res = collect()
        rng = report(res)
        out = plot(res)
        path = os.path.join(config.RESULTS_DIR, "tau_fig6_v9.json")
        with open(path, "w") as fh:
            json.dump(dict(results=res, ranges=rng, R=R_RUNS), fh, indent=2)
        print("\nwrote %s\nwrote %s" % (out, path))
    else:
        compute(a.worker, a.workers)


if __name__ == "__main__":
    main()
