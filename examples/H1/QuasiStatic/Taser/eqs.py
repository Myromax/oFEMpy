"""Shared parts of the Taser examples (eqsTimeStepping.m, pulse.m, pulseGen.m).

Electro-quasistatics: div((kappa + epsilon d/dt) grad phi) = 0, i.e.
(Sk + Se d/dt) phi = 0 with the stiffness matrices Sk (conductivity) and
Se (permittivity), and time dependent Dirichlet values on the electrodes.
"""

from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla

from ofempy import Geometry, Material
from ofempy.linalg import blas_threads
from ofempy.preconditioners import SmoothedAggregationAMG

HERE = Path(__file__).resolve().parent
EPS0 = Material.eps0

# tissue parameters: relative permittivity and conductivity [S/m]
TISSUES = {
    "blood": (5.20e3, 7.01e-1),
    "muscle": (1.01e4, 3.52e-1),
    "bone": (2.64e2, 2.06e-2),   # cortical bone
    "skin": (1.13e3, 2.73e-4),
    "fat": (1.63e2, 4.33e-2),
}


def tissue(name):
    eps_r, kappa = TISSUES[name.lower()]
    return Material(epsilon=eps_r * EPS0, kappa=kappa)


def pulse(t, f=5.0, peak=5e2):
    """peak * sin(2 pi f t)^2 [V] (pulse.m)."""
    return peak * np.sin(2 * np.pi * f * t) ** 2


def pulse_gen(endtime, timestep, peak, f, c, x=0.0):
    """Travelling sine wave sampled in time (pulseGen.m)."""
    t = np.arange(0, endtime + timestep / 2, timestep)
    return peak * np.sin(2 * np.pi * f * (x / c - t))


def eqs_time_stepping(Sk, Se, free, uD, u, dt, n, callback=None, method="direct"):
    """Implicit Euler for (Sk + Se d/dt) u = 0 with Dirichlet values ``uD(t)``.

    ``uD(t)`` returns the full DOF vector with the Dirichlet values (the free
    DOFs are ignored); ``callback(i, t, u)`` is called after every step.
    ``method``: ``"direct"`` (one LU factorisation, as eqsTimeStepping.m) or
    ``"cg"`` (CG with smoothed aggregation AMG, started from the previous
    step; much faster for the 3D meshes, whose LU factorisation takes
    half a minute).
    """
    A = (Sk + Se / dt).tocsr()
    Aff = A[free][:, free]
    if method == "direct":
        lu = spla.splu(Aff.tocsc())
        solve = lambda rhs, x0: lu.solve(rhs)
    else:
        amg = SmoothedAggregationAMG(Aff).aslinearoperator()

        def solve(rhs, x0):
            with blas_threads():  # one BLAS thread: idle ones slow down the sparse kernels
                x, info = spla.cg(Aff, rhs, x0=x0, rtol=1e-10, maxiter=1000, M=amg)
            if info != 0:
                raise RuntimeError(f"cg did not converge (info {info})")
            return x
    is_free = np.zeros(u.size, dtype=bool)
    is_free[free] = True
    for i in range(1, n + 1):
        t = i * dt
        u_old = u
        u = uD(t).copy()
        u[is_free] = 0
        rhs = Se @ u_old / dt - A @ u
        u[free] = solve(rhs[free], u_old[free])
        if callback is not None:
            callback(i, t, u)
    return u


def load(name, dim):
    """Mesh of geometry/<name>.geo (meshed through the gmsh API)."""
    return Geometry.from_geo(HERE / "geometry" / f"{name}.geo", dim)


def stiffness_matrices(phys):
    """Sk (kappa) and Se (epsilon): the problem assembled twice."""
    phys.set_para_s("kappa")
    phys.assemble()
    Sk = phys.S
    phys.set_para_s("epsilon")
    phys.assemble()
    return Sk, phys.S
