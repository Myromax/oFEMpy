"""inp reader, hypercube / refinement, gradu, reconstruction and recovery, ROI flux, point location, plots."""

import gmsh
import matplotlib
import meshio
import numpy as np
import pytest

matplotlib.use("Agg")

from ofempy import DOFHandler, Geometry, H1Element, HCurlElement, HDivElement, Material, PhysicalProblem, tools

INP_2D = """*HEADING
**
*PART, NAME=Part-Default
*NODE, NSET=ALLNODES
 1, 0.0, 0.0
 2, 1.0, 0.0
 3, 1.0, 1.0
 4, 0.0, 1.0
 5, 2.0, 0.0
 6, 2.0, 1.0
*ELEMENT, TYPE=STRI3, ELSET=Left
 1, 1, 2, 3
 2, 1, 3, 4
*ELEMENT, TYPE=STRI3, ELSET=Right
 3, 2, 5, 6
 4, 2, 6, 3
*ELSET, ELSET=Wall_E3
 2
*ELSET, ELSET=Far_E2
 3
*SURFACE, NAME=Wall
 Wall_E3, E3
*SURFACE, NAME=Far
 Far_E2, E2
*SHELL SECTION, ELSET=Left, MATERIAL=Steel
 1.0
*END PART
*MATERIAL, NAME = Steel
*ELASTIC, TYPE=ISOTROPIC
 2.0e5, 0.29
*DENSITY
 7.0e-06
*STEP,INC=100
"""

INP_3D = """*NODE
 1, 0, 0, 0
 2, 1, 0, 0
 3, 0, 1, 0
 4, 0, 0, 1
 5, 1, 1, 1
*ELEMENT, TYPE=C3D4, ELSET=Body
 10, 1, 2, 3, 4
 11, 2, 3, 4, 5
*ELSET, ELSET=Base, GENERATE
 10, 10, 1
*SURFACE, NAME=Bottom
 Base, S1
*SURFACE, NAME=Side
 10, S2
"""


def test_inp_2d(tmp_path):
    p = tmp_path / "two.inp"
    p.write_text(INP_2D)
    g = Geometry.from_inp(p.with_suffix(""))
    assert (g.dim, g.Nco, g.Nint) == (2, 6, 4)
    assert [x.name for x in g.parts] == ["Left", "Right"]
    np.testing.assert_array_equal(g.parts[1].elements, [2, 3])
    assert g.parts[0].material.name == "Steel" and g.parts[0].material.DENSITY == pytest.approx(7e-6)
    assert g.parts[0].material.ELASTIC == [2.0e5, 0.29] and g.parts[1].material is None
    # E3 of element 2 = nodes (4, 1) -> x = 0; E2 of element 3 = nodes (5, 6) -> x = 2
    np.testing.assert_allclose(g.co[g.boundary("Wall").cells][..., 0], 0)
    np.testing.assert_allclose(g.co[g.boundary("Far").cells][..., 0], 2)
    assert np.abs(g.detD).sum() / 2 == pytest.approx(2.0)


def test_inp_3d_generate_and_faces(tmp_path):
    p = tmp_path / "tets.inp"
    p.write_text(INP_3D)
    g = Geometry.from_inp(p)
    assert (g.dim, g.Nint) == (3, 2)
    np.testing.assert_allclose(g.co[g.boundary("Bottom").cells][..., 2], 0)  # S1 = nodes 1,2,3
    np.testing.assert_allclose(g.co[g.boundary("Side").cells][..., 1], 0)    # S2 = nodes 1,4,2
    with pytest.raises(FileNotFoundError):
        Geometry.from_inp(tmp_path / "missing")


@pytest.mark.parametrize("dim", [2, 3])
def test_hypercube_and_uniform_refine(dim):
    g = Geometry.hypercube(np.full(dim, -1.0), 2.0)
    assert g.Nint == (2 if dim == 2 else 6) and g.parts[0].name == "hypercube"
    for level in (1, 2):
        g.uniform_refine()
        n = 2 ** level
        assert g.Nco == (n + 1) ** dim
        # conforming: Euler characteristic of a disc / ball
        chi = g.Nco - g.Ned + (g.Nint if dim == 2 else g.Nfa - g.Nint)
        assert chi == 1
        assert np.abs(g.detD).sum() == pytest.approx(2.0 ** dim * (2 if dim == 2 else 6))
        np.testing.assert_array_equal(np.sort(g.parts[0].elements), np.arange(g.Nint))
        cells = g.boundary("boundary").cells
        assert len(cells) == (4 * n if dim == 2 else 12 * n * n)
        assert np.all(np.isclose(np.abs(g.co[cells]), 1).any(axis=1).any(axis=1))  # on the boundary
        np.testing.assert_array_equal(np.sort(np.unique(np.sort(cells, axis=1), axis=0), axis=0),
                                      np.sort(np.unique(np.sort(g.boundary_cells(), axis=1), axis=0), axis=0))
    sym = Geometry.hypercube(np.zeros(2), [2.0, 1.0], symmetric=True)
    assert sym.Nint == 4 and np.abs(sym.detD).sum() / 2 == pytest.approx(2.0)
    with pytest.raises(ValueError):
        Geometry.hypercube(np.zeros(2), -1.0)


def problem(g, fe):
    dofs = DOFHandler(g)
    dofs.attach(fe)
    dofs.generate_dofs()
    ph = PhysicalProblem(fe, g, True, True)
    ph.attach_dof_handler(dofs)
    g.set_material(0, Material(a=1.0, b=1.0, kappa=2.0))
    ph.set_para_s("a")
    ph.set_para_m("b")
    ph.assemble()
    return ph


@pytest.mark.parametrize("dim", [2, 3])
def test_gradu_exact_for_quadratics(dim):
    g = Geometry.hypercube(np.zeros(dim), 1.0)
    for _ in range(3 if dim == 2 else 2):
        g.uniform_refine()
    ph = problem(g, H1Element(dim, 1).compute_basis())
    x = g.co
    if dim == 2:
        u = 1 + x[:, 0] - 2 * x[:, 1] + x[:, 0] * x[:, 1] + 3 * x[:, 1] ** 2
        grad = np.column_stack([1 + x[:, 1], -2 + x[:, 0] + 6 * x[:, 1]])
    else:
        u = x[:, 0] * x[:, 2] - x[:, 1] ** 2 + x[:, 2]
        grad = np.column_stack([x[:, 2], -2 * x[:, 1], x[:, 0] + 1])
    np.testing.assert_allclose(ph.gradu(u), grad, atol=1e-10)


def test_reconstruct_points_and_values():
    g = Geometry.hypercube(np.zeros(3), 1.0).uniform_refine()
    ph = problem(g, HCurlElement(3, 1).compute_basis())
    field = lambda X: np.column_stack([X[:, 1], -X[:, 0] + 1, X[:, 2] * 2])
    import scipy.sparse.linalg as spla

    u = spla.spsolve(ph.M.tocsc(), ph.element.volume_force(ph, field, np.arange(g.Nint)))
    X, U = tools.reconstruct(ph, u, 3)
    np.testing.assert_allclose(U.reshape(-1, 3), field(X.reshape(-1, 3)), atol=1e-10)
    _, C = tools.reconstruct_curl(ph, u)
    np.testing.assert_allclose(C.reshape(-1, 3), np.broadcast_to([0, 0, -2], (C.shape[0] * C.shape[1], 3)),
                               atol=1e-9)
    # recovery of a linear field and of its curl at the nodes is exact
    np.testing.assert_allclose(tools.nodal_recovery(ph, u), field(g.co), atol=1e-9)
    np.testing.assert_allclose(tools.nodal_curl_recovery(ph, u), np.broadcast_to([0, 0, -2], (g.Nco, 3)),
                               atol=1e-9)


def test_nodal_recovery_hdiv_2d():
    g = Geometry.hypercube(np.zeros(2), 1.0).uniform_refine().uniform_refine()
    ph = problem(g, HDivElement(2, 1).compute_basis())
    field = lambda X: np.column_stack([1 + X[:, 0], 2 * X[:, 1] - X[:, 0]])
    import scipy.sparse.linalg as spla

    u = spla.spsolve(ph.M.tocsc(), ph.element.volume_force(ph, field, np.arange(g.Nint)))
    np.testing.assert_allclose(tools.nodal_recovery(ph, u), field(g.co), atol=1e-9)


def split_cube(h=0.3):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        a = occ.addBox(0, 0, 0, 0.5, 1, 1)
        b = occ.addBox(0.5, 0, 0, 0.5, 1, 1)
        occ.fragment([(3, a)], [(3, b)])
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        vols = sorted(gmsh.model.getEntities(3), key=lambda e: occ.getCenterOfMass(*e)[0])
        gmsh.model.addPhysicalGroup(3, [vols[0][1]], name="M:A")
        gmsh.model.addPhysicalGroup(3, [vols[1][1]], name="M:B")
        mid = [t for _, t in gmsh.model.getEntities(2) if abs(occ.getCenterOfMass(2, t)[0] - 0.5) < 1e-12]
        gmsh.model.addPhysicalGroup(2, mid, name="ROI:mid")
        gmsh.model.mesh.generate(3)
        return Geometry.from_gmsh()
    finally:
        gmsh.finalize()


@pytest.mark.parametrize("p", [1, 2])
def test_integrate_over_roi(p):
    g = split_cube()
    fe = H1Element(3, p).compute_basis()
    dofs = DOFHandler(g)
    dofs.attach(fe)
    dofs.generate_dofs()
    ph = PhysicalProblem(fe, g, True, False)
    ph.attach_dof_handler(dofs)
    g.set_material("A", Material(kappa=2.0))
    g.set_material("B", Material(kappa=5.0))
    # u = -3x + y: J = -kappa grad u = kappa (3, -1, 0); the elements on the
    # x < 0.5 side (part A, kappa 2) are used for direction +x
    u = np.zeros(dofs.Nd)
    u[dofs.n2DOF[:, 0]] = -3 * g.co[:, 0] + g.co[:, 1]
    flux, elem, areas = tools.integrate_over_roi(ph, "mid", u, [1.0, 0, 0])
    assert flux == pytest.approx(6.0, rel=1e-10) and areas.sum() == pytest.approx(1.0)
    assert set(np.unique(elem)) <= set(g.parts[0].elements)
    flux_b, _, _ = tools.integrate_over_roi(ph, "mid", u, [-1.0, 0, 0])
    assert flux_b == pytest.approx(-15.0, rel=1e-10)  # x > 0.5 side, kappa 5


@pytest.mark.parametrize("dim", [2, 3])
def test_point_location(dim):
    g = Geometry.hypercube(np.zeros(dim), 1.0).uniform_refine().uniform_refine()
    rng = np.random.default_rng(0)
    xq = np.vstack([rng.random((50, dim)), np.full((1, dim), 1.5)])
    idx, loc, bary = tools.point_location(g, xq)
    assert idx[-1] == -1 and np.all(np.isnan(bary[-1]))
    assert np.all(idx[:-1] >= 0) and np.all(bary[:-1] >= -1e-12)
    np.testing.assert_allclose(np.einsum("nk,nkd->nd", bary[:-1], g.co[g.el[idx[:-1]]]), xq[:-1], atol=1e-12)
    idx2, _ = loc.locate(xq)  # the locator is reusable
    np.testing.assert_array_equal(idx, idx2)


def test_point_location_outside_points_and_batches():
    g = Geometry.hypercube(np.zeros(3), 1.0)
    for _ in range(3):
        g.uniform_refine()
    rng = np.random.default_rng(1)
    inside = rng.random((300, 3))
    outside = np.vstack([rng.random((200, 3)) + [1.2, 0, 0], -rng.random((50, 3)) - 0.01])
    loc = tools.PointLocator(g)
    loc.batch = 64  # several batches
    idx, bary = loc.locate(np.vstack([inside, outside]))
    assert np.all(idx[:300] >= 0) and np.all(idx[300:] == -1) and np.isnan(bary[300:]).all()
    np.testing.assert_allclose(np.einsum("nk,nkd->nd", bary[:300], g.co[g.el[idx[:300]]]), inside, atol=1e-12)
    # vertices and face points are found (in one of their elements)
    idx, bary = loc.locate(g.co)
    assert np.all(idx >= 0) and np.all(bary >= -1e-12)


def test_uniform_refine_volume_roi():
    from ofempy.geometry import Region

    g = Geometry.hypercube(np.zeros(3), 1.0).uniform_refine()
    pick = [0, 5, 17, 40]
    g.roi.append(Region("vol", g.el[pick][:, ::-1].copy()))  # any vertex order
    vol = lambda c: np.abs(np.einsum("ij,ij->i", g.co[c[:, 1]] - g.co[c[:, 0]],
                                     np.cross(g.co[c[:, 2]] - g.co[c[:, 0]], g.co[c[:, 3]] - g.co[c[:, 0]]))).sum() / 6
    v0, ne = vol(g.roi[0].cells), g.Nint
    g.uniform_refine()
    cells = g.roi[0].cells
    expected = np.sort(np.add.outer(np.arange(8) * ne, pick).ravel())
    np.testing.assert_array_equal(np.sort(g.element_index(cells)), expected)
    assert vol(cells) == pytest.approx(v0, rel=1e-14)
    g.roi.append(Region("bad", np.array([[0, 1, 2, 3]])))
    with pytest.raises(ValueError, match="region"):
        g.uniform_refine()


def test_point_location_parts():
    g = split_cube(0.4)
    idx, _, _ = tools.point_location(g, [[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]], parts=["A"])
    assert idx[0] in set(g.parts[0].elements) and idx[1] == -1


def test_plot_show_and_export(tmp_path):
    import matplotlib.pyplot as plt

    g = Geometry.hypercube(np.zeros(2), 1.0).uniform_refine()
    tools.plot(g, g.co[:, 0] + g.co[:, 1], "V")
    g.show()
    Geometry.hypercube(np.zeros(3), 1.0).show()
    plt.close("all")
    with pytest.raises(NotImplementedError):
        tools.plot(Geometry.hypercube(np.zeros(3), 1.0), np.zeros(8))
    X = np.random.default_rng(0).random((7, 2))
    path = tools.export_points(tmp_path / "pts", X, {"E": X * 2, "c": X[:, 0] + 1j})
    m = meshio.read(path)
    assert m.points.shape == (7, 3)
    np.testing.assert_allclose(m.point_data["E"][:, :2], X * 2)
    np.testing.assert_allclose(m.point_data["c_im"], 1)


def test_vtu_writer_roundtrip(tmp_path):
    """The own .vtu writer: meshio reads back mesh, parts, scalar / vector / complex fields."""
    g = Geometry.hypercube(np.zeros(3), 1.0).uniform_refine()
    u = g.co[:, 0] + 1j * g.co[:, 1]
    E = np.random.default_rng(0).random((g.Nint, 3))
    path = g.export_vtu(tmp_path / "a" / "cube", {"u": u, "x": g.co[:, 0]}, {"E": E, "flag": np.arange(g.Nint) % 2 == 0})
    m = meshio.read(path)
    np.testing.assert_array_equal(m.cells_dict["tetra"], g.el)
    np.testing.assert_allclose(m.points, g.co)
    np.testing.assert_allclose(m.point_data["u_re"], u.real)
    np.testing.assert_allclose(m.point_data["u_im"], u.imag)
    np.testing.assert_allclose(m.point_data["x"], g.co[:, 0])
    np.testing.assert_allclose(m.cell_data["E"][0], E)
    np.testing.assert_array_equal(m.cell_data["flag"][0], np.arange(g.Nint) % 2 == 0)
    np.testing.assert_array_equal(m.cell_data["part"][0], 1)
    # larger than one compressed block (32 kB)
    g.uniform_refine().uniform_refine()
    m = meshio.read(g.export_vtu(tmp_path / "fine", {"x": g.co[:, 0]}))
    assert g.el.size * 8 > 32768  # connectivity (int64): several blocks
    np.testing.assert_allclose(m.point_data["x"], g.co[:, 0])
    np.testing.assert_array_equal(m.cells_dict["tetra"], g.el)
