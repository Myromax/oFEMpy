"""Eddy currents of an air coil with a ferrite rod (port of Coil.m, completed).

The MATLAB script stops after the stationary current problem (its eddy
current part used ``v_potential`` / ``dofsNe`` without creating them).  It
is completed here with the workflow of ../FerriteCoil: stationary current
with 1 V / 0 V on the ports Upper / Lower, then the time harmonic vector
potential at 100 kHz with n x A = 0 on the ports and the outer boundary PEC.

The geometry needs ``Coil.brep`` (28 MB, not included): copy it from oFEM's
examples/HCurl/QuasiStatic/Coil next to coil.geo.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "FerriteCoil"))
from ferritecoil import MU0, solve_coil, timed  # noqa: E402
from ofempy import Geometry, Material  # noqa: E402


def main():
    if not (HERE / "Coil.brep").is_file():
        sys.exit(f"Coil.brep not found in {HERE}: copy it from oFEM/examples/HCurl/QuasiStatic/Coil")
    with timed("Importing and setting up the mesh."):
        mesh = Geometry.from_geo(HERE / "coil.geo", 3)
        mesh.co *= 1e-3           # mm -> m
        mesh.jacobian_data()
        print(f"  {mesh.Nint} tetrahedra")
    materials = {
        "Air": Material(kappa=1.0, mu=1 / MU0),
        "Coil": Material(kappa=5.96e7, mu=1 / MU0),           # copper
        "Ferrite": Material(kappa=1e7, mu=1 / (5000 * MU0)),
    }
    return solve_coil(mesh, materials, ("Upper", "Lower"), ("Coil", "Ferrite"), 2 * np.pi * 1e5, HERE / "export",
                      pec=("PEC",))


if __name__ == "__main__":
    main()
