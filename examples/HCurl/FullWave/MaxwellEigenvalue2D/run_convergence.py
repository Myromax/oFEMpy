"""Convergence of the 2D Maxwell eigenvalues in mesh size and degree (port of runConvergence.m).

On the coarsest mesh (h = 1) degree 0 and 1 have fewer non-gradient DOFs
than LOBPCG's search space (3 x 14 vectors), so spurious zero eigenvalues
appear there, as in the MATLAB version.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rect import geometry, rect

HERE = Path(__file__).resolve().parent
NH, NO = 3, 2   # mesh refinements, highest degree


def main():
    err = np.zeros((14, NH, NO + 1))
    n = np.zeros((NH, NO + 1), dtype=int)
    for i in range(NH):
        mesh = geometry(i + 1)
        for j in range(NO + 1):
            err[:, i, j], n[i, j] = rect(mesh, j)
            print(f"h = {i + 1}, degree {j}: {n[i, j]} DOFs, error of the 2nd eigenvalue {abs(err[1, i, j]):.2e}")
    plt.figure()
    for j in range(NO + 1):
        plt.loglog(n[:, j], np.abs(err[1, :, j]), "o-", label=str(j))
    plt.xlabel("DOFs")
    plt.ylabel("error of the 2nd eigenvalue")
    plt.legend(title="degree")
    plt.savefig(HERE / "convergence.png")
    plt.show()
    return err, n


if __name__ == "__main__":
    main()
