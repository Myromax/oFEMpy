"""Shared machinery of the vector valued elements (HCurl, HDiv)."""

from __future__ import annotations

import numpy as np
import sympy as sp

from .base import tabulate

u, v, w = sp.symbols("u v w")


def grad(f, vars):
    return sp.Matrix([sp.diff(f, xi) for xi in vars])


def curl3(F, vars):
    a, b, c = vars
    return sp.Matrix([sp.diff(F[2], b) - sp.diff(F[1], c),
                      sp.diff(F[0], c) - sp.diff(F[2], a),
                      sp.diff(F[1], a) - sp.diff(F[0], b)])


def curl2(F, vars):
    """Scalar curl of a 2D field."""
    a, b = vars
    return sp.diff(F[1], a) - sp.diff(F[0], b)


def div(F, vars):
    return sum(sp.diff(F[i], xi) for i, xi in enumerate(vars))


def cross(a, b):
    return sp.Matrix([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


class VectorBasis:
    """Two variants of a vector basis (``refTet`` 0 / 1) and a derived operator.

    ``fields[r]`` is a list of dim x 1 sympy matrices, ``ops[r]`` a list of
    nc x 1 matrices (curl or divergence).  Evaluation returns
    (2, Nq, dim, Ns) and (2, Nq, nc, Ns).
    """

    def __init__(self, vars, fields, ops):
        self.vars = vars
        expand = lambda M: [sp.Matrix([sp.expand(e) for e in m]) for m in M]
        self.fields = [expand(f) for f in fields]
        self.ops = [expand(o) for o in ops]
        self.Ns = len(self.fields[0])
        rows = lambda mats: [[m[d] for m in mats] for d in range(mats[0].shape[0])]
        self._f = [sp.lambdify(vars, rows(f), "numpy") for f in self.fields]
        self._o = [sp.lambdify(vars, rows(o), "numpy") for o in self.ops]

    def eval_fields(self, l):
        return np.stack([tabulate(f, l) for f in self._f])

    def eval_ops(self, l):
        return np.stack([tabulate(f, l) for f in self._o])
