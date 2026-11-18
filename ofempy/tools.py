"""Post-processing tools, ports of ofem_v2.tools.

* :func:`reconstruct`, :func:`reconstruct_curl`: vector fields (HCurl /
  HDiv) and their curl at the quadrature points of every element.
* :func:`nodal_recovery`, :func:`nodal_curl_recovery`: L2 projection of a
  vector field (or its curl) onto continuous P1 functions at the nodes.
* :func:`integrate_over_roi`: flux of ``-param grad u`` through a surface.
* :class:`PointLocator` / :func:`point_location`: elements containing
  query points.
* :func:`plot`: 2D solution plot; :func:`export_points`: values at
  arbitrary points (e.g. quadrature points) to ``.vtu``.

Not ported: ``shrinkMesh`` and ``degenTensorTet`` (unfinished in MATLAB)
and ``exportAtQuad`` as such (it cannot run: it uses undefined variables);
:func:`export_points` covers its purpose.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

from .assembly import points, to_sparse, to_vector
from .linalg import krylov_threads
from .quadrature import gauss_simplex

__all__ = ["PointLocator", "export_points", "integrate_over_roi", "nodal_curl_recovery", "nodal_recovery",
           "plot", "point_location", "reconstruct", "reconstruct_curl"]


# -------------------------------------------------------------- fields
def reconstruct(phys, u, order=1):
    """Field of the HCurl / HDiv solution ``u`` at the quadrature points of ``order``.

    Returns ``X`` and ``U``, both (Ne, Np, dim) (MATLAB: dim x Ne x Np);
    covers reconstruct.m and reconstruct2D.m.
    """
    _, l = gauss_simplex(phys.geometry.dim, order)
    X, U, _ = phys.element.evaluate(phys, u, l)
    return X, U


def reconstruct_curl(phys, u, order=1):
    """Curl of the HCurl solution ``u`` at the quadrature points: ``X`` (Ne, Np, dim),
    curl (Ne, Np) in 2D or (Ne, Np, 3) in 3D (reconstructCurl.m uses order 1)."""
    _, l = gauss_simplex(phys.geometry.dim, order)
    X, _, C = phys.element.evaluate(phys, u, l)
    return X, C


def _p1_projection(phys, values_at, ncomp, tol=1e-12):
    """Solve M c = b for P1 functions; ``values_at(l)`` gives the field (Ne, Nq, ncomp).

    The P1 mass matrix is spectrally equivalent to its diagonal (condition
    number of D^-1 M below 10 for any mesh size), so Jacobi preconditioned
    CG converges in a few dozen iterations; an LU factorisation of M would
    be the slowest part for large 3D meshes.
    """
    g = phys.geometry
    p = max(getattr(phys.element, "degree", 1), 1)
    w, l = gauss_simplex(g.dim, 2 * p + 1)
    lam = np.column_stack([1 - l.sum(axis=1), l])  # P1 basis at the points (Nq, dim+1)
    absdet = np.abs(g.detD)
    F = values_at(l)  # (Ne, Nq, ncomp)
    B = np.einsum("q,qi,eqc,e->eic", w, lam, F, absdet)
    Me = np.einsum("q,qi,qj,e->eij", w, lam, lam, absdet)
    M = to_sparse(Me, g.el, g.Nco)
    d = M.diagonal()
    jacobi = spla.LinearOperator(M.shape, matvec=lambda r: r / d, dtype=float)
    out = []
    for c in range(ncomp):
        rhs = to_vector(B[..., c], g.el, g.Nco)
        with krylov_threads():
            x, info = spla.cg(M, rhs, x0=rhs / d, rtol=tol, maxiter=1000, M=jacobi)
        if info != 0:
            raise RuntimeError(f"cg for the P1 mass matrix did not converge (info {info})")
        out.append(x)
    return np.column_stack(out)


def nodal_recovery(phys, u):
    """L2 projection of the vector field ``u`` (HCurl / HDiv) onto P1: (Nco, dim).

    MATLAB's nodalRecovery is fixed to 3D lowest order Nedelec; this works
    for any HCurl / HDiv element in 2D and 3D.
    """
    return _p1_projection(phys, lambda l: phys.element.evaluate(phys, u, l)[1], phys.geometry.dim)


def nodal_curl_recovery(phys, u):
    """L2 projection of ``curl u`` onto P1: (Nco, 3) in 3D, (Nco, 1) in 2D.

    matrixCurlRecovery.m omits the factor sign(detD) of the Piola map,
    i.e. assumes positively oriented elements; it is included here.
    """
    def curl_at(l):
        C = phys.element.evaluate(phys, u, l)[2]
        return C[..., None] if C.ndim == 2 else C

    return _p1_projection(phys, curl_at, 1 if phys.geometry.dim == 2 else 3)


def integrate_over_roi(phys, roi_name, u, direction, param="kappa", order=None):
    """Flux ``int_ROI (-param grad u) . direction dA`` through a surface ROI (3D, H1).

    As integrateOverROI.m: of the two elements at each ROI face the one
    with the smaller centroid coordinate along ``direction`` is used, the
    current density is ``J = -param grad u`` with the material parameter of
    that element's part (MATLAB took it from the first part), and
    ``J . direction`` is integrated over the faces.  The gradient is
    evaluated at face quadrature points, so higher order fields are
    integrated exactly (MATLAB used the P1 gradient at the centroid).

    Returns the flux, the elements used (Nf,) and the face areas (Nf,).
    """
    from .boundary.integration import BoundaryQuadrature

    g = phys.geometry
    roi = next((r for r in g.roi if r.name.startswith(roi_name)), None)
    if roi is None:
        raise KeyError(f"no ROI named {roi_name!r}")
    faces = np.sort(roi.cells, axis=1)
    fid = g.face_index(faces)
    if np.any(fid < 0):
        raise ValueError("ROI cells are not mesh faces")
    d = np.asarray(direction, dtype=float)
    pair = g.face_elements()[fid]
    pair[:, 1] = np.where(pair[:, 1] < 0, pair[:, 0], pair[:, 1])
    proj = g.co[g.el[pair]].mean(axis=2) @ d  # (Nf, 2)
    elem = np.where(proj[:, 0] > proj[:, 1], pair[:, 1], pair[:, 0])

    q = BoundaryQuadrature(g, faces, elem=elem)
    fe = phys.element
    w, X = q.rule(order if order is not None else max(2 * fe.degree - 2, 1))
    dphi = q.reference_basis(fe.dphi, X)  # (Nf, Nq, dim, Ns)
    ue = np.asarray(u)[phys.DOFs.el2DOF[elem]]
    grad = np.einsum("fij,fqjs,fs->fqi", g.DinvT[elem], dphi, ue)

    part_of = np.full(g.Nint, -1)
    for k, p in enumerate(g.parts):
        part_of[p.elements] = k
    J = np.zeros_like(grad)
    for k in np.unique(part_of[elem]):
        sel = part_of[elem] == k
        mat = getattr(g.parts[k].material, param)
        nf, nq = sel.sum(), X.shape[1]
        m = np.asarray(mat(X[sel].reshape(-1, 3)) if callable(mat) else mat, dtype=float)
        if callable(mat):
            m = m.reshape((nf, nq) + m.shape[1:])
        if m.shape[-2:] == (3, 3):
            J[sel] = -np.einsum("...ij,...j->...i", np.broadcast_to(m, (nf, nq, 3, 3)), grad[sel])
        else:
            J[sel] = -np.broadcast_to(m, (nf, nq))[..., None] * grad[sel]
    flux = np.einsum("q,fqi,i,f->", w, J, d, q.jac)
    return flux, elem, q.meas


# ------------------------------------------------------ point location
class PointLocator:
    """Find the elements containing query points (MATLAB ``pointLocation``).

    Candidates are the elements with the nearest centroids (KD tree), tested
    with barycentric coordinates.  An element can only contain a point within
    the largest centroid-vertex distance ``radius`` of its centroid, so the
    number of candidates grows until a point is found or all elements with a
    centroid that close were tested (points outside the mesh cost a few
    candidate rounds, not a test of every element).  Build once, query many
    times (MATLAB returned the AABB tree for reuse).  ``parts`` restricts
    the search to these parts (names or indices).
    """

    #: query points per batch (bounds the candidate arrays)
    batch = 65536

    def __init__(self, mesh, parts=None, tol=1e-12):
        from scipy.spatial import cKDTree

        self.mesh, self.tol = mesh, tol
        if parts is None:
            self.elems = np.arange(mesh.Nint)
        else:
            self.elems = np.unique(np.concatenate([mesh.parts[mesh._part_index(p)].elements for p in parts]))
        x = mesh.co[mesh.el[self.elems]]
        c = x.mean(axis=1)
        self.radius = np.sqrt(((x - c[:, None]) ** 2).sum(axis=2).max()) if self.elems.size else 0.0
        self.tree = cKDTree(c)

    def locate(self, xq):
        """Element index (-1 if outside; MATLAB: NaN) and barycentric coordinates (Nq, dim+1)."""
        xq = np.atleast_2d(np.asarray(xq, dtype=float))
        nq = xq.shape[0]
        idx = np.full(nq, -1, dtype=np.int64)
        bary = np.full((nq, self.mesh.dim + 1), np.nan)
        for s in range(0, nq, self.batch):
            sl = slice(s, min(s + self.batch, nq))
            idx[sl], bary[sl] = self._locate(xq[sl])
        return idx, bary

    def _locate(self, xq):
        nq, ne = xq.shape[0], self.elems.size
        idx = np.full(nq, -1, dtype=np.int64)
        bary = np.full((nq, self.mesh.dim + 1), np.nan)
        if ne == 0:
            return idx, bary
        # elements whose centroid is farther than this cannot contain the point
        bound = self.radius * (1 + 1e-6) + 1e-12 * max(1.0, self.radius)
        todo = np.arange(nq)
        k0, k = 0, min(8, ne)
        while todo.size:
            dist, cand = self.tree.query(xq[todo], k=k, distance_upper_bound=bound)
            dist, cand = dist.reshape(todo.size, -1), cand.reshape(todo.size, -1)
            # test the new candidates (columns k0..k-1) of all points at once;
            # missing neighbours (beyond the bound) have the index ne
            r, j = np.nonzero(cand[:, k0:] < ne)
            j = j + k0
            e = self.elems[cand[r, j]]
            b = self.mesh.barycentric_coordinates(xq[todo[r]], e)
            hit = np.flatnonzero(np.all(b >= -self.tol, axis=1))
            # first hit per point (nonzero is row major: candidates by distance)
            rows, first = np.unique(r[hit], return_index=True)
            h = hit[first]
            idx[todo[rows]], bary[todo[rows]] = e[h], b[h]
            found = np.zeros(todo.size, dtype=bool)
            found[rows] = True
            # done: found, or fewer than k elements within the bound (all tested)
            done = found | (cand[:, -1] >= ne)
            if k >= ne:
                break
            todo = todo[~done]
            k0, k = k, min(4 * k, ne)
        return idx, bary


def point_location(mesh, xq, locator=None, parts=None):
    """``idx, locator, bary`` like MATLAB's ``[idx, tr, bary] = pointLocation(mesh, xq, opt)``."""
    locator = locator or PointLocator(mesh, parts)
    idx, bary = locator.locate(xq)
    return idx, locator, bary


# --------------------------------------------------------------- output
def plot(mesh, u, name="u", ax=None):
    """2D plot of the nodal values ``u`` (MATLAB ``tools.plot``); needs matplotlib."""
    import matplotlib.pyplot as plt

    if mesh.dim != 2:
        raise NotImplementedError("3D solution plots are not supported; use export_vtu")
    ax = ax or plt.gca()
    tpc = ax.tripcolor(mesh.co[:, 0], mesh.co[:, 1], mesh.el, np.asarray(u)[: mesh.Nco], shading="gouraud")
    ax.set_xlabel("x-axis")
    ax.set_ylabel("y-axis")
    ax.set_aspect("equal")
    plt.colorbar(tpc, ax=ax, label=name)
    return tpc


def export_points(path, X, point_data=None):
    """Write values at arbitrary points ``X`` (N, dim) as a VTK point cloud (``.vtu``).

    Covers the purpose of exportAtQuad.m, e.g.
    ``X, U = reconstruct(phys, u); export_points(p, X.reshape(-1, 3), {"E": U.reshape(-1, 3)})``.
    """
    from .geometry import vtk_fields
    from .io.vtu import write_vtu

    X = np.asarray(X, dtype=float)
    pts = np.zeros((X.shape[0], 3))
    pts[:, : X.shape[1]] = X
    path = Path(path)
    if path.suffix == "":
        path = path.with_suffix(".vtu")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    for k, v in (point_data or {}).items():
        data.update(vtk_fields(k, v))
    return write_vtu(path, pts, np.arange(len(pts)).reshape(-1, 1), "vertex", data)
