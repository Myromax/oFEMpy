"""Helpers shared by the element classes."""

import functools

import numpy as np

_BASIS_CACHE = {}


def cached_basis(compute):
    """Decorator for ``compute_basis``: each (class, dim, degree) is built once per process.

    Building the symbolic basis takes up to seconds (H1 degree 6 or H(curl)
    degree 4 in 3D); later elements of the same kind get the attributes
    ``compute_basis`` set (sympy expressions, lambdified functions, DOF
    counts), shared and read-only.
    """
    @functools.wraps(compute)
    def wrapper(self):
        key = (type(self), self.dim, self.degree)
        state = _BASIS_CACHE.get(key)
        if state is None:
            before = dict(self.__dict__)
            compute(self)
            state = {k: v for k, v in self.__dict__.items() if k not in before or before[k] is not v}
            _BASIS_CACHE[key] = state
        else:
            self.__dict__.update(state)
        return self

    return wrapper


def reference_values(B, refTet, ue):
    """``sum_s B[refTet[e], p, c, s] ue[e, s]`` (Ne, Np, nc) for the two basis variants ``B`` (2, Np, nc, Ns).

    One matrix product per variant instead of a copy of the basis for
    every element.
    """
    _, npnt, nc, ns = B.shape
    out = np.empty((ue.shape[0], npnt, nc), dtype=np.result_type(B.dtype, ue.dtype))
    for v in range(2):
        e = refTet == v
        out[e] = (ue[e] @ B[v].reshape(-1, ns).T).reshape(-1, npnt, nc)
    return out


def physical_points(geom, l):
    """Physical coordinates (Ne, Np, dim) of the reference points ``l`` (Np, dim) in every element."""
    bary = np.column_stack([1 - l.sum(axis=1), l])
    return np.einsum("pk,ekd->epd", bary, geom.co[geom.el])


def tabulate(f, l):
    """Evaluate a lambdified nested-list function at the points ``l`` (Nq, dim).

    ``f`` returns a list of rows; entries that are constants come back as
    Python scalars, so every entry is broadcast to length Nq.  Returns an
    array of shape (Nq, rows, cols).
    """
    l = np.atleast_2d(np.asarray(l, dtype=float))
    nq = l.shape[0]
    rows = f(*l.T)
    out = np.array([[np.broadcast_to(np.asarray(e, dtype=float), (nq,)) for e in row] for row in rows])
    return np.moveaxis(out, -1, 0)
