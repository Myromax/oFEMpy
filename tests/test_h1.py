import numpy as np
import pytest

from ofempy.elements import H1Element

VERTS = {1: np.array([[0.0], [1.0]]),
         2: np.array([[0.0, 0], [1, 0], [0, 1]]),
         3: np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])}
EDGES = {1: [(0, 1)], 2: [(0, 1), (0, 2), (1, 2)],
         3: [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]}

CASES = [(d, p) for d in (1, 2, 3) for p in range(1, 5)]


def random_points(dim, n, rng):
    b = rng.dirichlet(np.ones(dim + 1), size=n)
    return b[:, 1:]


@pytest.fixture(scope="module")
def elements():
    return {}


def get(elements, dim, p):
    if (dim, p) not in elements:
        elements[(dim, p)] = H1Element(dim, p).compute_basis()
    return elements[(dim, p)]


@pytest.mark.parametrize("dim,p", CASES)
def test_dof_counts(elements, dim, p):
    from math import comb

    fe = get(elements, dim, p)
    assert fe.DOFsPerElement == comb(p + dim, dim)  # full P_p
    rng = np.random.default_rng(1)
    pts = random_points(dim, 3 * fe.DOFsPerElement, rng)
    phi = fe.phi(pts)
    assert phi.shape == (2, pts.shape[0], 1, fe.DOFsPerElement)
    for r in range(2):
        assert np.linalg.matrix_rank(phi[r, :, 0, :]) == fe.DOFsPerElement


@pytest.mark.parametrize("dim,p", CASES)
def test_vertex_and_edge_structure(elements, dim, p):
    fe = get(elements, dim, p)
    nv = dim + 1
    for r in range(2):
        at_vertices = fe.phi(VERTS[dim])[r, :, 0, :]
        # vertex functions are nodal, all others vanish at the vertices
        np.testing.assert_allclose(at_vertices[:, :nv], np.eye(nv), atol=1e-13)
        np.testing.assert_allclose(at_vertices[:, nv:], 0, atol=1e-13)
        if dim == 1:
            continue
        # on each edge, only that edge's functions and the two vertex
        # functions are non-zero
        s = np.linspace(0.05, 0.95, 7)[:, None]
        ne = len(EDGES[dim])
        for k, (a, b) in enumerate(EDGES[dim]):
            pts = (1 - s) * VERTS[dim][a] + s * VERTS[dim][b]
            vals = fe.phi(pts)[r, :, 0, :]
            own = {a, b} | {nv + i * ne + k for i in range(fe.edgeDOFs)}
            others = [j for j in range(fe.DOFsPerElement) if j not in own]
            np.testing.assert_allclose(vals[:, others], 0, atol=1e-13)


@pytest.mark.parametrize("dim,p", CASES)
def test_gradient_matches_finite_differences(elements, dim, p):
    fe = get(elements, dim, p)
    rng = np.random.default_rng(2)
    pts = random_points(dim, 5, rng) * 0.8 + 0.05
    d = fe.dphi(pts)
    assert d.shape == (2, 5, dim, fe.DOFsPerElement)
    hstep = 1e-6
    for i in range(dim):
        e = np.zeros(dim)
        e[i] = hstep
        fd = (fe.phi(pts + e) - fe.phi(pts - e))[:, :, 0, :] / (2 * hstep)
        np.testing.assert_allclose(d[:, :, i, :], fd, atol=1e-7)


def test_constant_gradients_broadcast():
    fe = H1Element(3, 1).compute_basis()
    d = fe.dphi(np.full((7, 3), 0.1))
    assert d.shape == (2, 7, 3, 4)
    np.testing.assert_allclose(d[0, 3], [[-1, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1]])


def test_variants_3d():
    fe = H1Element(3, 3).compute_basis()
    pts = np.array([[0.2, 0.3, 0.1]])
    phi = fe.phi(pts)[:, 0, 0, :]
    # vertex and interior functions are shared, edge 3 (v1-v2) differs
    np.testing.assert_allclose(phi[0, :4], phi[1, :4])
    assert not np.allclose(phi[0], phi[1])


def test_quadrature_degrees():
    fe = H1Element(2, 3)
    assert (fe.degreeMass, fe.degreeStiff) == (6, 4)
    assert H1Element(3, 1).degreeStiff == 0
