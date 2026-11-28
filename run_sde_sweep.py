"""Master SDE sweep: EWS trajectories for three conditions on five networks.

One run produces everything Experiments A and B need:

  V[condition][k, rep]  the unnormalized EWS at control parameter u_k in
                        realization rep, NaN once that realization has tipped
  n_used[condition][rep] the number of control-parameter values that
                        realization contributed before its first tipping

Conditions
  none    no injection
  exact   the Jacobian-based injection of Sec. 2.2.1 (benchmark / "original")
  des     the model-free design S_des of Sec. 2.2.2

Usage:  python3 run_sde_sweep.py [network ...]
Results are written per network to results/sweep_<network>.npz so the run can
be resumed or extended one network at a time.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from ewslib import networks, doublewell as dw, designs, lyapunov, stats, sde

CONDITIONS = ("none", "exact", "des")


def run_network(name, seed=config.SEED, R=config.N_REALIZATIONS, verbose=True,
                d_frac=None, sc=None, tag=None):
    """One (network, coupling, common-noise) operating point.

    d_frac and sc default to the representative point in config; pass them to
    walk the Figure 6 sweeps.  tag names the output file so points do not
    overwrite one another.
    """
    d_frac = config.D_OVER_DBIF if d_frac is None else d_frac
    sc = config.S_COM if sc is None else sc
    A = networks.load(name)
    N = A.shape[0]
    r = config.R
    s = config.S_IND

    D_bif = dw.find_D_bif(A, r)
    D = d_frac * D_bif
    u_bif = dw.find_u_bif(A, D, r)
    u_grid = np.linspace(config.U0, config.U_FRAC_MAX * u_bif, config.N_U)

    X0, _ = dw.low_equilibrium(A, D, config.U0, r)
    J0 = dw.jacobian(X0, A, D, r)

    Sig_e = designs.sigma_external(N, s, sc)
    S_des = designs.s_des(N, sc)
    Delta_ex, beta = designs.exact_injection(J0, s, sc)
    inject = dict(none=np.zeros((N, N)), exact=Delta_ex, des=S_des)

    # --- theory curves along the sweep (OU linearization at each u) ---------
    cv_th = {c: np.full(config.N_U, np.nan) for c in CONDITIONS}
    V_th = {c: np.full(config.N_U, np.nan) for c in CONDITIONS}
    rho_th = {c: np.full(config.N_U, np.nan) for c in CONDITIONS}
    for k, u in enumerate(u_grid):
        Xk, ok = dw.low_equilibrium(A, D, u, r)
        if not ok:
            break
        Jk = dw.jacobian(Xk, A, D, r)
        for c in CONDITIONS:
            try:
                C = lyapunov.solve(Jk, Sig_e + inject[c])
            except ValueError:
                continue
            cv_th[c][k] = stats.cv_theory(C, config.L_SAMPLES)
            V_th[c][k] = float(np.mean(np.diag(C)))
            rho_th[c][k] = lyapunov.mean_abs_offdiag_corr(C)

    # --- SDE sweeps ---------------------------------------------------------
    out = dict(network=name, N=N, D_bif=D_bif, D=D, u_bif=u_bif,
               d_frac=d_frac, s_c=sc,
               u_grid=u_grid, beta=beta,
               P_des=designs.power(S_des), P_exact=designs.power(Delta_ex),
               cv_floor=stats.cv_floor(N, config.L_SAMPLES),
               L=config.L_SAMPLES, R=R, seed=seed)
    for c in CONDITIONS:
        out["cv_theory_" + c] = cv_th[c]
        out["V_theory_" + c] = V_th[c]
        out["rho_theory_" + c] = rho_th[c]

    for ci, c in enumerate(CONDITIONS):
        rng = np.random.default_rng([seed, ci, abs(hash(name)) % (2 ** 31),
                                     int(round(d_frac * 1000)),
                                     int(round(sc * 10000))])
        noise = sde.total_diffusion(c, N, s, sc, J0=J0)
        t0 = time.time()

        def prog(k, u, nalive):
            if verbose and (k % 5 == 0 or nalive == 0):
                print("      u[%2d/%d] = %.4f  (%.2f u_bif)  alive %2d   %5.0fs"
                      % (k + 1, config.N_U, u, u / u_bif, nalive,
                         time.time() - t0), flush=True)

        if verbose:
            print("  %s / %s" % (name, c), flush=True)
        res = sde.sweep_u(A, D, r, u_grid, noise, R, rng, config.DT,
                          config.BURN_IN, config.SAMPLE_GAP, config.L_SAMPLES,
                          progress=prog)
        out["V_" + c] = res["V"]
        out["n_used_" + c] = res["n_used"]
        if verbose:
            n = res["n_used"]
            print("    -> n_used: mean %.1f  min %d  max %d   (%.0f s)"
                  % (n.mean(), n.min(), n.max(), time.time() - t0), flush=True)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    stem = "sweep_%s" % name if tag is None else "sweep_%s_%s" % (name, tag)
    path = os.path.join(config.RESULTS_DIR, stem + ".npz")
    np.savez_compressed(path, **out)
    print("  wrote %s" % path, flush=True)
    return out


def main():
    names = sys.argv[1:] or list(networks.available())
    t0 = time.time()
    for name in names:
        print("=== %s ===" % name, flush=True)
        run_network(name)
    print("all done in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
