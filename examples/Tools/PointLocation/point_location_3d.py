"""Locating points in a 3D mesh (port of pointLocation3D.m).

A refined unit cube (``Geometry.hypercube`` + ``uniform_refine``) and a few
random query points; each point is shown with the tetrahedron it lies in.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from ofempy import Geometry, tools

HERE = Path(__file__).resolve().parent
X0 = [0.0, 0.0, 0.0]   # lower left corner of the hypercube
EXPAND = 1.0
NREFINE = 2
NQ = 5


def main(seed=None):
    mesh = Geometry.hypercube(X0, EXPAND)
    for _ in range(NREFINE):
        mesh.uniform_refine()
    xq = EXPAND * np.random.default_rng(seed).random((NQ, 3))
    idx, locator, bary = tools.point_location(mesh, xq)

    fig = plt.figure(figsize=(3.5 * NQ, 3.5))
    faces = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
    for i in range(NQ):
        ax = fig.add_subplot(1, NQ, i + 1, projection="3d")
        mesh.show(ax=ax, colors="0.7")
        tet = mesh.co[mesh.el[idx[i]]]
        ax.add_collection3d(Poly3DCollection([tet[f] for f in faces], facecolor="g", alpha=0.4, edgecolor="g"))
        ax.scatter(*xq[i], color="r", marker="x", s=60)
        ax.set_title(f"element {idx[i]}")
    fig.savefig(HERE / "point_location_3d.png")
    plt.show()
    for p, e, b in zip(xq, idx, bary):
        print(f"point {np.round(p, 3)} in element {e}, barycentric {np.round(b, 3)}")
    return idx, bary


if __name__ == "__main__":
    main()
