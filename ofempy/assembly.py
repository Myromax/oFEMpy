"""Element matrix helpers shared by the element classes.

Ports of tools/refTensorMatrices.m and tools/geometryFactor.m, plus the
triplet-to-sparse step of the assembly routines.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

__all__ = ["as_values", "geometry_factor", "is_per_element", "material_times", "points", "ref_tensor_matrices",
           "to_sparse", "to_vector"]


def as_values(v):
    """``v`` as an array of floats, or of complex numbers if it is complex."""
    v = np.asarray(v)
    return v if np.iscomplexobj(v) else v.astype(float, copy=False)


def is_per_element(mat, n):
    """True if ``mat`` holds one value (or tensor) per element of n elements."""
    return isinstance(mat, np.ndarray) and mat.ndim in (1, 3) and mat.shape[0] == n


def _as_element_tensor(mat, ne):
    """Material as broadcastable (1|Ne, nc, nc) array."""
    m = np.asarray(mat, dtype=float)
    if m.ndim == 0:
        return m.reshape(1, 1, 1)
    if m.ndim == 1:
        if m.shape[0] != ne:
            raise ValueError(f"per element material has {m.shape[0]} values for {ne} elements")
        return m.reshape(-1, 1, 1)
    if m.ndim == 2:
        return m[None]
    return m


def geometry_factor(T, mat, fac):
    """Per element factor ``G = T^T mat T * fac`` (Ne, nc, nc).

    ``T`` (Ne, d, nc) transformation of the reference basis or ``None``;
    ``mat`` scalar, (nc, nc), (Ne,) or (Ne, nc, nc); ``fac`` (Ne,).
    """
    fac = np.asarray(fac).reshape(-1, 1, 1)
    m = _as_element_tensor(mat, fac.shape[0])
    if T is None:
        return np.broadcast_to(m, (fac.shape[0],) + m.shape[1:]) * fac
    if m.shape[1:] == (1, 1):
        return m * np.matmul(T.swapaxes(1, 2), T) * fac
    return np.matmul(np.matmul(T.swapaxes(1, 2), m), T) * fac


def ref_tensor_matrices(B, w, refTet, G):
    """Element matrices on affine elements via reference tensors.

    ``B`` (nv, Nq, nc, Ns): reference basis (or derivatives) of each
    variant at the quadrature points, ``w`` (Nq,), ``refTet`` (Ne,),
    ``G`` (Ne, nc, nc) everything constant per element.  Returns

        Me[e] = sum_q w_q B_q^T G[e] B_q   (Ne, Ns, Ns)

    computed as ``G[e] : R`` with ``R_ab = sum_q w_q B_q[a]^T B_q[b]``,
    i.e. one matrix product per element instead of a quadrature loop.
    """
    nv, _, nc, ns = B.shape
    ne = G.shape[0]
    R = np.einsum("q,vqai,vqbj->vijab", w, B, B).reshape(nv, ns * ns, nc * nc)
    Gf = G.reshape(ne, nc * nc)
    Me = np.empty((ne, ns * ns), dtype=np.result_type(Gf, R))
    for v in range(nv):
        e = refTet == v
        if e.any():
            Me[e] = Gf[e] @ R[v].T
    return Me.reshape(ne, ns, ns)


def to_sparse(Me, dofs, nd):
    """Sparse matrix from element matrices ``Me`` (Ne, Ns, Ns) and ``dofs`` (Ne, Ns).

    Entry ``Me[e, i, j]`` goes to row ``dofs[e, i]`` and column
    ``dofs[e, j]``; duplicates are summed.  Indices are int32 when they fit.
    """
    ne, ns, _ = Me.shape
    idx = np.int32 if nd < 2**31 else np.int64
    d = dofs.astype(idx, copy=False)
    I = np.broadcast_to(d[:, :, None], (ne, ns, ns)).ravel()
    J = np.broadcast_to(d[:, None, :], (ne, ns, ns)).ravel()
    A = sps.coo_array((Me.ravel(), (I, J)), shape=(nd, nd))
    return A.tocsr()


def to_vector(Fe, dofs, nd):
    """Vector from element vectors ``Fe`` (Ne, Ns) and ``dofs`` (Ne, Ns); real or complex."""
    d = dofs.ravel()
    Fe = np.asarray(Fe)
    if np.iscomplexobj(Fe):  # bincount takes real weights only
        return (np.bincount(d, weights=Fe.real.ravel(), minlength=nd)
                + 1j * np.bincount(d, weights=Fe.imag.ravel(), minlength=nd))
    return np.bincount(d, weights=Fe.ravel(), minlength=nd)


def points(elco, lq):
    """Physical points (Ne, dim) of the reference point ``lq`` (dim,)."""
    bary = np.concatenate([[1 - lq.sum()], lq])
    return np.einsum("k,ekd->ed", bary, elco)


def material_times(A, P):
    """Material values ``A`` (scalar, (Ne,), (d,d) or (Ne,d,d)) times basis values ``P`` (Ne, d, Ns)."""
    A = np.asarray(A)
    if A.ndim == 0:
        return A * P
    if A.ndim == 1 or A.shape[1:] == (1, 1):
        return A.reshape(-1, 1, 1) * P
    return np.matmul(A, P)
