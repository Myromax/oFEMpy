"""Planar capacitor solved with CG on the GPU (port of PlanarCapacitorCUDA/planarCapacitor.m).

Uses CuPy if it is installed and a CUDA device is available, otherwise the
same CG runs on the CPU with SciPy.  Increase ``H`` (mesh size height/H)
for a problem worth the GPU.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "PlanarCapacitor"))
from geometry import planar_capacitor  # noqa: E402
from ofempy import Dirichlet, DOFHandler, H1Element, Material, PhysicalProblem  # noqa: E402
from ofempy.linalg import blas_threads  # noqa: E402

H = 10           # mesh size height/H
V1, V2 = 10.0, 0.0


def cg(S, b, tol=1e-10, maxiter=5000):
    """CG on the GPU with CuPy if possible, else on the CPU."""
    try:
        import cupy
        import cupyx.scipy.sparse as csp
        import cupyx.scipy.sparse.linalg as cspla

        if cupy.cuda.runtime.getDeviceCount() > 0:
            x, info = cspla.cg(csp.csr_matrix(S), cupy.asarray(b), tol=tol, maxiter=maxiter)
            return cupy.asnumpy(x), info, "GPU"
    except Exception:  # no CuPy or no device
        pass
    with blas_threads():  # one BLAS thread: idle ones slow down the sparse kernels
        x, info = spla.cg(S, b, rtol=tol, maxiter=maxiter)
    return x, info, "CPU (no GPU available)"


def main():
    geom = planar_capacitor(h=H)
    elem = H1Element(2, 1).compute_basis()
    dofs = DOFHandler(geom)
    dofs.attach(elem)
    phys = PhysicalProblem(elem, geom, has_stiffness=True)
    phys.attach_dof_handler(dofs)
    geom.set_material("Paper", Material(epsilon=2 * Material.eps0))
    geom.set_material("Glas", Material(epsilon=8 * Material.eps0))
    phys.set_para_s("epsilon")
    phys.set_boundary_condition(Dirichlet(V1, "LeftPlate", geom))
    phys.set_boundary_condition(Dirichlet(V2, "RightPlate", geom))
    dofs.generate_dofs()
    phys.assemble()

    free = dofs.freeDOFs
    S = phys.S[free][:, free].tocsr()
    b = phys.b[free]
    s = 1 / np.abs(S.diagonal()).max()  # scale, epsilon is ~1e-11
    x, info, device = cg(S * s, b * s)
    phys.u[free] = x
    res = np.linalg.norm(S @ x - b) / np.linalg.norm(b)
    print(f"cg on the {device}: info {info}, relative residual {res:.1e}")

    ax = plt.figure().add_subplot(projection="3d")
    surf = ax.plot_trisurf(geom.co[:, 0], geom.co[:, 1], geom.el, phys.vertex_values(), cmap="viridis")
    plt.colorbar(surf)
    plt.show()
    return phys


if __name__ == "__main__":
    main()
