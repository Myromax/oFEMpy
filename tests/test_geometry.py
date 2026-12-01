import gmsh
import numpy as np
import pytest

from ofempy import Geometry


@pytest.fixture
def gmsh_session():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    yield gmsh
    gmsh.finalize()


def two_rectangles(h=0.15):
    """[0,1]x[0,1] (M:Left) and [1,2]x[0,1] (M:Right), left/right edges as BD."""
    occ = gmsh.model.occ
    a = occ.addRectangle(0, 0, 0, 1, 1)
    b = occ.addRectangle(1, 0, 0, 1, 1)
    occ.fragment([(2, a)], [(2, b)])
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    surfs = sorted(gmsh.model.getEntities(2), key=lambda e: gmsh.model.occ.getCenterOfMass(*e)[0])
    gmsh.model.addPhysicalGroup(2, [surfs[0][1]], name="M:Left")
    gmsh.model.addPhysicalGroup(2, [surfs[1][1]], name="M:Right")
    curves = gmsh.model.getEntities(1)
    xs = {c[1]: gmsh.model.occ.getCenterOfMass(*c) for c in curves}
    left = [t for t, c in xs.items() if abs(c[0]) < 1e-12]
    right = [t for t, c in xs.items() if abs(c[0] - 2) < 1e-12]
    gmsh.model.addPhysicalGroup(1, left, name="BD:left")
    gmsh.model.addPhysicalGroup(1, right, name="BD:right")
    gmsh.model.addPhysicalGroup(1, list(xs), name="other")  # no prefix: ignored
    gmsh.model.mesh.generate(2)


def unit_cube(h=0.3):
    occ = gmsh.model.occ
    occ.addBox(0, 0, 0, 1, 1, 1)
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.model.addPhysicalGroup(3, [1], name="M:Cube")
    faces = gmsh.model.getEntities(2)
    bottom = [f[1] for f in faces if abs(gmsh.model.occ.getCenterOfMass(*f)[2]) < 1e-12]
    gmsh.model.addPhysicalGroup(2, bottom, name="BD:bottom")
    gmsh.model.addPhysicalGroup(2, [f[1] for f in faces], name="ROI:surface")
    gmsh.model.mesh.generate(3)


def check_topology(g):
    nloc = g.dim + 1
    # reorderAC: min first, max last
    assert np.all(g.el[:, 0] == g.el.min(axis=1))
    assert np.all(g.el[:, -1] == g.el.max(axis=1))
    np.testing.assert_array_equal(g.refTet, (g.el[:, 1] > g.el[:, 2]).astype(int))
    # edges are unique, sorted and consistent with el2ed
    loc = {2: [[0, 1], [0, 2], [1, 2]], 3: [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]}[g.dim]
    assert np.all(g.ed[:, 0] < g.ed[:, 1])
    assert len(np.unique(g.ed, axis=0)) == g.Ned
    for k, (a, b) in enumerate(loc):
        np.testing.assert_array_equal(g.ed[g.el2ed[:, k]], np.sort(g.el[:, [a, b]], axis=1))
    if g.dim == 3:
        floc = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
        for k, f in enumerate(floc):
            np.testing.assert_array_equal(g.fa[g.el2fa[:, k]], np.sort(g.el[:, f], axis=1))
        for k, (a, b) in enumerate([(0, 1), (1, 2), (0, 2)]):
            np.testing.assert_array_equal(g.ed[g.fa2ed[:, k]], g.fa[:, [a, b]])
    # Euler characteristic of a disc / ball is 1
    chi = g.Nco - g.Ned + (g.Nint if g.dim == 2 else g.Nfa - g.Nint)
    assert chi == 1
    # Jacobians
    assert g.Dk.shape == (g.Nint, g.dim, g.dim) and g.detD.shape == (g.Nint,)
    np.testing.assert_allclose(g.detD, np.linalg.det(g.Dk), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.einsum("eji,ejk->eik", g.DinvT, g.Dk),
                               np.broadcast_to(np.eye(g.dim), g.Dk.shape), atol=1e-12)
    assert g.el.shape[1] == nloc


def test_2d_from_gmsh(gmsh_session):
    two_rectangles()
    g = Geometry.from_gmsh()
    assert (g.dim, g.type) == (2, "tri")
    assert g.co.shape == (g.Nco, 2)
    check_topology(g)
    # area
    assert np.abs(g.detD).sum() / 2 == pytest.approx(2.0)
    # parts split the mesh at x = 1
    assert [p.name for p in g.parts] == ["Left", "Right"]
    allel = np.sort(np.concatenate([p.elements for p in g.parts]))
    np.testing.assert_array_equal(allel, np.arange(g.Nint))
    for p, (lo, hi) in zip(g.parts, [(0, 1), (1, 2)]):
        xc = g.co[g.el[p.elements]].mean(axis=1)[:, 0]
        assert np.all((xc > lo) & (xc < hi))
        assert np.abs(g.detD[p.elements]).sum() / 2 == pytest.approx(1.0)
    # boundaries
    assert [b.name for b in g.bd] == ["left", "right"]
    left = g.boundary("left")
    assert left.cells.shape[1] == 2
    np.testing.assert_allclose(g.co[left.cells][..., 0], 0, atol=1e-14)
    np.testing.assert_allclose(g.co[g.boundary("right").cells][..., 0], 2, atol=1e-14)


def test_3d_from_gmsh(gmsh_session):
    unit_cube()
    g = Geometry.from_gmsh()
    assert (g.dim, g.type) == (3, "tet")
    check_topology(g)
    assert np.abs(g.detD).sum() / 6 == pytest.approx(1.0)
    # gmsh tetrahedra are positively oriented; reorderAC only uses even
    # permutations in 3D, so the orientation is kept
    assert np.all(g.detD > 0)
    assert set(np.unique(g.refTet)) <= {0, 1}
    b = g.boundary("bottom")
    assert b.cells.shape[1] == 3
    np.testing.assert_allclose(g.co[b.cells][..., 2], 0, atol=1e-14)
    assert g.roi[0].name == "surface" and g.roi[0].cells.shape[1] == 3


def test_reorder_ac_random():
    rng = np.random.default_rng(0)
    for dim in (2, 3):
        el = np.array([rng.permutation(50)[: dim + 1] for _ in range(500)])
        g = Geometry(dim=dim, type={2: "tri", 3: "tet"}[dim], el=el.copy())
        g.reorder_ac()
        np.testing.assert_array_equal(np.sort(g.el, axis=1), np.sort(el, axis=1))
        assert np.all(g.el[:, 0] == el.min(axis=1)) and np.all(g.el[:, -1] == el.max(axis=1))
        if dim == 3:
            # even permutation: parity of the sorting permutation unchanged
            def parity(a):
                p = np.argsort(a, axis=1)
                return np.array([np.linalg.det(np.eye(4)[r]) for r in p])

            np.testing.assert_array_equal(parity(g.el), parity(el))


def test_from_geo_numbers(tmp_path, monkeypatch):
    """Parser variables reach the .geo file (gmsh.open used to drop them: "Unknown variable")."""
    geo = tmp_path / "box.geo"
    geo.write_text('SetFactory("OpenCASCADE");\n'
                   'DefineConstant[ b = 1 ];\n'
                   'Box(1) = {0, 0, 0, a, b, 1};\n'
                   'Physical Volume("M:Box") = 1;\n'
                   'Mesh.MeshSizeMax = 0.5;\n')
    g = Geometry.from_geo(geo, a=3, b=2)
    np.testing.assert_allclose(g.co.max(axis=0), [3, 2, 1])
    assert [p.name for p in g.parts] == ["Box"]
    # Merged files are found relative to the .geo file, whatever the working directory.
    sub = tmp_path / "sub"
    sub.mkdir()
    gmsh.initialize()
    gmsh.model.occ.addBox(0, 0, 0, 2, 1, 1)
    gmsh.model.occ.synchronize()
    gmsh.write(str(sub / "part.brep"))
    gmsh.finalize()
    merged = tmp_path / "merged.geo"
    merged.write_text('SetFactory("OpenCASCADE");\nMerge "sub/part.brep";\n'
                      'Physical Volume("M:Box") = 1;\nMesh.MeshSizeMax = 0.5;\n')
    monkeypatch.chdir(sub)
    np.testing.assert_allclose(Geometry.from_geo(merged).co.max(axis=0), [2, 1, 1])
    # Last: after a parse error gmsh (4.15) cannot parse any .geo file again in this process.
    with pytest.raises(Exception, match="Unknown variable"):
        Geometry.from_geo(geo)                    # 'a' has no default


def test_from_msh_roundtrip(gmsh_session, tmp_path):
    two_rectangles()
    direct = Geometry.from_gmsh()
    path = tmp_path / "rect.msh"
    gmsh.write(str(path))
    gmsh.finalize()
    loaded = Geometry.from_msh(path.with_suffix(""))
    gmsh.initialize()  # for the fixture's finalize
    np.testing.assert_array_equal(loaded.el, direct.el)
    np.testing.assert_allclose(loaded.co, direct.co)
    assert [p.name for p in loaded.parts] == [p.name for p in direct.parts]
    for a, b in zip(loaded.bd, direct.bd):
        np.testing.assert_array_equal(a.cells, b.cells)


def test_unmeshed_model_raises(gmsh_session):
    gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
    gmsh.model.occ.synchronize()
    with pytest.raises(ValueError, match="meshed"):
        Geometry.from_gmsh()
