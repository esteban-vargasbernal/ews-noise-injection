"""Tables 1 and 2 of the paper.

Table 1  the proximity parameter eta = lambda~_1 / |lambda_1| at the design point.
Table 2  the injected power of the two injections at the same design point.

Both are evaluated at u = U0, D = D_OVER_DBIF * D_bif and s_c = S_COM, i.e. at the
operating point used for every figure.

Usage
  python3 make_tables.py            print the tables
  python3 make_tables.py --latex    print them as LaTeX tabulars
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from ewslib import networks, doublewell as dw


def design_point(name):
    """Return the quantities both tables need, for one network."""
    A = networks.load(name)
    N = A.shape[0]
    D = config.D_OVER_DBIF * dw.find_D_bif(A, config.R)
    X0, ok = dw.low_equilibrium(A, D, config.U0, config.R)
    if not ok:
        raise RuntimeError("%s: no low equilibrium at the design point" % name)
    J = dw.jacobian(X0, A, D, config.R)

    # --- Table 1 -----------------------------------------------------------
    # J = -r I + Jtilde with the smallest r that keeps Jtilde entrywise
    # nonnegative, i.e. r = max_i (-J_ii).  Then lambda~_1 = r + lambda_1.
    lam1 = np.linalg.eigvalsh(J).max()            # leading eigenvalue of J (< 0)
    r = float(np.max(-np.diag(J)))
    lam_t1 = r + lam1                             # = rho(Jtilde)
    eta = lam_t1 / abs(lam1)

    # --- Table 2 -----------------------------------------------------------
    # P_Jf = Trace(Delta B_Jf Delta B_Jf^T) = s_c^2 N (N - 1)
    # P_Ji = (s^2 + s_c^2 N) T / lambda_min - N (s^2 + s_c^2),
    #        T = Trace(-J - J^T),  lambda_min = lambda_min(-J - J^T)
    s, sc = config.S_IND, config.S_COM
    M = -J - J.T
    T = float(np.trace(M))
    lam_min = float(np.linalg.eigvalsh(M).min())
    P_Jf = sc ** 2 * N * (N - 1)
    P_Ji = (s ** 2 + sc ** 2 * N) * T / lam_min - N * (s ** 2 + sc ** 2)

    return dict(name=name, N=N, D=D, lam1=abs(lam1), lam_t1=lam_t1, eta=eta,
                P_Jf=P_Jf, P_Ji=P_Ji, saving=1.0 - P_Jf / P_Ji)


def main():
    latex = "--latex" in sys.argv
    present = networks.available()
    skipped = [n for n in config.NETWORKS if n not in present]
    if skipped:
        print("%sskipping %s: adjacency file not in the repository "
              "(see README.md)" % ("%% " if latex else "",
                                   ", ".join(skipped)))
    rows = [design_point(n) for n in present]
    names = [r["name"] for r in rows]

    head = ("Design point: u_0 = %g, D = %g D_bif, s = %g, s_c = %g"
            % (config.U0, config.D_OVER_DBIF, config.S_IND, config.S_COM))

    if not latex:
        print(head + "\n")
        print("Table 1   proximity parameter eta")
        print("%-14s %8s %10s %10s %8s" % ("", "N", "lam~_1", "|lam_1|", "eta"))
        for r in rows:
            print("%-14s %8d %10.3f %10.3f %8.3f"
                  % (r["name"], r["N"], r["lam_t1"], r["lam1"], r["eta"]))
        print("\nTable 2   injected power")
        print("%-14s %8s %10s %10s %10s" % ("", "N", "P_Jf", "P_Ji", "saving"))
        for r in rows:
            print("%-14s %8d %10.2f %10.2f %9.1f%%"
                  % (r["name"], r["N"], r["P_Jf"], r["P_Ji"], 100 * r["saving"]))
        return

    col = "l" + "c" * len(rows)
    print("%% " + head)
    print("%% Table 1")
    print("\\begin{tabular}{%s}" % col)
    print("\\hline")
    print(" & " + " & ".join(names) + " \\\\")
    print("\\hline")
    print("$\\eta$ & " + " & ".join("%.3f" % r["eta"] for r in rows) + " \\\\")
    print("\\hline")
    print("\\end{tabular}")
    print()
    print("%% Table 2")
    print("\\begin{tabular}{%s}" % col)
    print("\\hline")
    print(" & " + " & ".join(names) + " \\\\")
    print("\\hline")
    print("$N$ & " + " & ".join("%d" % r["N"] for r in rows) + " \\\\")
    print("$P_{\\Jf}$ & " + " & ".join("%.2f" % r["P_Jf"] for r in rows) + " \\\\")
    print("$P_{\\Ji}$ & " + " & ".join("%.2f" % r["P_Ji"] for r in rows) + " \\\\")
    print("\\hline")
    print("\\end{tabular}")


if __name__ == "__main__":
    main()
