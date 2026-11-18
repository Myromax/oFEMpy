"""Run the fast example scripts (opt in: ``pytest -m examples``)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

FAST = [
    "H1/Static/Capacitor2D/capacitor_2d.py",
    "H1/Static/Capacitor2D/tutorial.py",
    "H1/Static/CubitChargedSphere/charged_sphere.py",
    "H1/Static/CubitPlanarCapacitor2D/planar_capacitor_2d.py",
    "H1/Static/CubitPlanarCapacitor3D/planar_capacitor_3d.py",
    "H1/Static/PlanarCapacitor/planar_capacitor.py",
    "H1/Static/PlanarCapacitor/main.py",
    "H1/Static/PlanarCapacitorCUDA/planar_capacitor.py",
    "H1/QuasiStatic/Heat2D/heat_2d.py",
    "H1/QuasiStatic/Diffusion2D/diffusion_2d.py",
    "H1/QuasiStatic/RobinBoundary/temp_square.py",
    "H1/QuasiStatic/Taser/taser_2d.py",
    "H1/QuasiStatic/Taser/simple_2d.py",
    "HCurl/FullWave/MaxwellEigenvalue2D/rect.py",
    "HCurl/FullWave/RectangularCavity/rect.py",
    "HDiv/Static/CylinderFlow/cylinder_flow.py",
    "HDiv/QuasiStatic/CylinderTransport/cylinder_transport.py",
    "Tools/PointLocation/point_location_2d.py",
    "Tools/PointLocation/point_location_3d.py",
]


@pytest.mark.examples
@pytest.mark.parametrize("script", FAST)
def test_example_runs(script):
    path = EXAMPLES / script
    env = dict(os.environ, MPLBACKEND="Agg")
    res = subprocess.run([sys.executable, path.name], cwd=path.parent, env=env, capture_output=True, text=True,
                         timeout=600)
    assert res.returncode == 0, res.stderr[-3000:]
