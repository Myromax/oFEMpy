"""Convergence of the 3D cavity eigenvalues in mesh size and degree (port of runConvergence.m)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rect import geometry, rect

HERE = Path(__file__).resolve().parent
NH, NO = 3, 3   # mesh refinements, highest degree


def main():
    err = np.full((20, NH, NO + 1), np.nan)
    n = np.zeros((NH, NO + 1), dtype=int)
    for i in range(NH):
        mesh = geometry(i + 1)
        for j in range(NO + 1):
            err[:, i, j], n[i, j], _ = rect(mesh, j)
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
