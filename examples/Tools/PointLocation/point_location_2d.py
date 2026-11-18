"""Locating points in a 2D mesh (port of pointLocation2D.m).

A refined unit square (``Geometry.hypercube`` + ``uniform_refine``) and a
few random query points; each point is shown with the triangle it lies in.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ofempy import Geometry, tools

HERE = Path(__file__).resolve().parent
X0 = [0.0, 0.0]   # lower left corner of the hypercube
EXPAND = 1.0      # edge length
NREFINE = 2       # number of refinements
NQ = 5            # number of query points


def main(seed=None):
    mesh = Geometry.hypercube(X0, EXPAND)
    for _ in range(NREFINE):
        mesh.uniform_refine()
    xq = EXPAND * np.random.default_rng(seed).random((NQ, 2))
    idx, locator, bary = tools.point_location(mesh, xq)

    fig, axes = plt.subplots(1, NQ, figsize=(3 * NQ, 3))
    for ax, i in zip(np.atleast_1d(axes), range(NQ)):
        ax.triplot(mesh.co[:, 0], mesh.co[:, 1], mesh.el, color="k", lw=0.5)
        ax.triplot(mesh.co[:, 0], mesh.co[:, 1], mesh.el[[idx[i]]], color="g", lw=2)
        ax.plot(*xq[i], "rx", ms=9, mew=1)
        ax.set_aspect("equal")
        ax.set_title(f"element {idx[i]}")
    fig.savefig(HERE / "point_location_2d.png")
    plt.show()
    for p, e, b in zip(xq, idx, bary):
        print(f"point {np.round(p, 3)} in element {e}, barycentric {np.round(b, 3)}")
    return idx, bary


if __name__ == "__main__":
    main()
