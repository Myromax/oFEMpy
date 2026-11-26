"""AMG and Hiptmair-Xu cycles on a GPU (CuPy) with parallel smoothers.

The hierarchies are set up on the CPU (:class:`~ofempy.preconditioners.HiptmairXu`,
:class:`~ofempy.preconditioners.SmoothedAggregationAMG`) and copied to the
device once; only the cycles run there.  Gauss-Seidel, the smoother of the
CPU versions, updates one row after the other; on the device it is replaced
by one of three parallel smoothers:

* ``"l1jacobi"``: Jacobi with the l1 row sums ``sum_j |a_ij|`` as diagonal
  (convergent without damping, Baker, Falgout, Kolev, Yang 2011),
* ``"chebyshev"``: Chebyshev polynomial of degree ``degree`` (default 2) in
  ``D^-1 A`` on ``[0.3, 1.1] * lambda_max(D^-1 A)`` (as hypre's AMS),
* ``"mcgs"``: multicolour Gauss-Seidel: the rows of one colour do not
  couple, so each colour is one parallel update (forward sweep before,
  backward sweep after the coarse correction).

All three keep the cycles symmetric (for CG).  Usage::

    import cupy
    from ofempy.gpu import DeviceHiptmairXu

    hx = HiptmairXu.from_problem(phys, A)                 # setup on the CPU
    dhx = DeviceHiptmairXu(hx, smoother="chebyshev")       # cycle on the GPU
    with blas_threads():
        x, info = cupyx.scipy.sparse.linalg.cg(Af_gpu, b_gpu, M=dhx.aslinearoperator())

``xp=numpy`` runs the same code with NumPy / SciPy (tests, CPU comparison).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from .preconditioners.amg import spectral_radius

__all__ = ["DeviceAMG", "DeviceHiptmairXu", "SMOOTHERS", "color_rows", "device_csr"]

SMOOTHERS = ("l1jacobi", "chebyshev", "mcgs")


class _Device:
    """Array / sparse modules of the backend and the host -> device copies."""

    def __init__(self, xp=None):
        if xp is None:
            import cupy as xp
        self.xp = xp
        if xp is np:
            import scipy.sparse.linalg as la

            self.la = la
            self.csr = lambda M: sps.csr_array(M)
        else:
            import cupyx.scipy.sparse as csp
            import cupyx.scipy.sparse.linalg as la

            self.la = la
            self.csr = lambda M: csp.csr_matrix(_int32_csr(M))

    def vec(self, v):
        return self.xp.asarray(np.ascontiguousarray(v, dtype=np.float64))


def _int32_csr(M):
    """CSR with 32-bit indices: CuPy's sparse products silently return wrong results with
    64-bit ones (ROCm, CuPy 14; seen for the discrete gradient G)."""
    M = sps.csr_matrix(M)
    M.sum_duplicates()
    if max(M.nnz, M.shape[1]) >= 2**31:
        raise ValueError("matrix too large for 32-bit sparse indices")
    return sps.csr_matrix((M.data, M.indices.astype(np.int32), M.indptr.astype(np.int32)), shape=M.shape)


def device_csr(M, xp=None):
    """``M`` as a CSR matrix of the backend (CuPy by default), with 32-bit indices."""
    return _Device(xp).csr(M)


def _full_matrix(smoother):
    """The CSR matrix of a CPU :class:`~ofempy.linalg.SymmetricGaussSeidel` (either storage)."""
    if smoother.storage == "full":
        return sps.csr_array(smoother.A)
    L = smoother.Lu @ sps.diags_array(smoother.d)  # tril(A)
    return (L + L.T - sps.diags_array(smoother.d)).tocsr()


def color_rows(A, seed=0):
    """Colours of the rows of ``A`` such that coupled rows differ (Jones-Plassmann).

    In each round the uncoloured rows whose random weight is larger than
    that of all uncoloured neighbours form an independent set and get the
    next colour.  Returns the colour of every row.
    """
    n = A.shape[0]
    S = sps.csr_array(A, copy=True)
    S.setdiag(0)
    S.eliminate_zeros()
    S.data = np.ones_like(S.data)
    w = np.random.default_rng(seed).random(n) + 1e-3  # > 0: beats the implicit zeros of the row max
    color = np.full(n, -1, dtype=np.int64)
    c = 0
    while (color < 0).any():
        wu = np.where(color < 0, w, 0.0)
        nbmax = np.asarray(S.multiply(wu[None, :]).max(axis=1).todense()).ravel()
        sel = (color < 0) & (w > nbmax)
        color[sel] = c
        c += 1
    return color


# ---------------------------------------------------------------- smoothers
class _L1Jacobi:
    """x = D_l1^-1 b from zero, x += D_l1^-1 (b - A x) after the coarse correction."""

    def __init__(self, A, dev, **_):
        self.A = dev.csr(A)
        self.dinv = dev.vec(1 / np.asarray(abs(A).sum(axis=1)).ravel())

    def pre(self, b):
        return self.dinv * b

    def post(self, b, x):
        return x + self.dinv * (b - self.A @ x)

    def precondition(self, r):  # symmetric: 2 D^-1 - D^-1 A D^-1
        return self.post(r, self.pre(r))


class _Chebyshev:
    """Chebyshev iteration of degree ``degree`` for D^-1 A x = D^-1 b (a fixed polynomial: symmetric)."""

    def __init__(self, A, dev, degree=2, lower=0.3, upper=1.1, seed=0, **_):
        d = A.diagonal()
        lam = spectral_radius(A, d, np.random.default_rng(seed), its=20)
        a, b = lower * lam, upper * lam
        self.theta, self.delta = (a + b) / 2, (b - a) / 2
        self.degree = degree
        self.A, self.dinv = dev.csr(A), dev.vec(1 / d)

    def _iterate(self, b, x):
        r = self.dinv * b if x is None else self.dinv * (b - self.A @ x)
        x = 0 * r if x is None else x
        sigma = self.theta / self.delta
        rho = 1 / sigma
        d = r / self.theta
        for i in range(self.degree):
            x = x + d
            if i == self.degree - 1:
                break
            r = r - self.dinv * (self.A @ d)
            rho_new = 1 / (2 * sigma - rho)
            d = rho_new * rho * d + (2 * rho_new / self.delta) * r
            rho = rho_new
        return x

    def pre(self, b):
        return self._iterate(b, None)

    def post(self, b, x):
        return self._iterate(b, x)

    def precondition(self, r):
        return self._iterate(r, None)


class _MulticolorGS:
    """Gauss-Seidel by colours: forward over the colours before, backward after the coarse correction."""

    def __init__(self, A, dev, seed=0, **_):
        color = color_rows(A, seed)
        d = A.diagonal()
        self.blocks = []
        for c in range(int(color.max()) + 1):
            idx = np.flatnonzero(color == c)
            self.blocks.append((dev.xp.asarray(idx), dev.csr(A[idx]), dev.vec(1 / d[idx])))
        self.ncolors = len(self.blocks)
        self.A = dev.csr(A)  # residuals of the cycles
        self.xp = dev.xp

    def _sweep(self, b, x, blocks):
        for idx, Ac, dinv in blocks:  # rows of one colour do not couple: one parallel update
            x[idx] += dinv * (b[idx] - Ac @ x)
        return x

    def pre(self, b):
        return self._sweep(b, self.xp.zeros_like(b), self.blocks)

    def post(self, b, x):
        return self._sweep(b, x.copy(), self.blocks[::-1])

    def precondition(self, r):
        return self.post(r, self.pre(r))


_SMOOTHER_CLASSES = {"l1jacobi": _L1Jacobi, "chebyshev": _Chebyshev, "mcgs": _MulticolorGS}


def _smoother(name, A, dev, options):
    if name not in _SMOOTHER_CLASSES:
        raise ValueError(f"smoother must be one of {SMOOTHERS}")
    return _SMOOTHER_CLASSES[name](A, dev, **options)


# ---------------------------------------------------------------- cycles
class DeviceAMG:
    """V-cycle of a CPU :class:`~ofempy.preconditioners.SmoothedAggregationAMG` on the device.

    Same hierarchy (matrices, prolongations), the chosen parallel smoother on
    every level, the coarsest level by its dense inverse (at most
    ``max_coarse`` rows).
    """

    def __init__(self, amg, smoother="chebyshev", xp=None, dev=None, **options):
        self.dev = dev or _Device(xp)
        self.levels = []
        for sm, P, _ in amg.levels:
            A = _full_matrix(sm)
            Pc = sps.csr_array(P)
            self.levels.append((_smoother(smoother, A, self.dev, options), self.dev.csr(Pc),
                                self.dev.csr(Pc.T)))
        self.coarse_inverse = self.dev.xp.asarray(np.linalg.inv(amg.coarse_matrix.toarray()))
        self.shape = (amg.levels[0][1].shape[0],) * 2 if amg.levels else self.coarse_inverse.shape

    def apply(self, b):
        return self._vcycle(0, b)

    __call__ = apply

    def _vcycle(self, k, b):
        if k == len(self.levels):
            return self.coarse_inverse @ b
        S, P, R = self.levels[k]
        x = S.pre(b)
        x = x + P @ self._vcycle(k + 1, R @ (b - S.A @ x))
        return S.post(b, x)


class DeviceHiptmairXu:
    """Hiptmair-Xu (:class:`~ofempy.preconditioners.HiptmairXu`) applied on the device.

    ``B = S + G B_G G^T + sum_d Pi_d B_d Pi_d^T`` (``cycle="additive"``, all
    terms independent) or the symmetric multiplicative cycle (``S``, G, Pi,
    G, ``S``), with ``S`` the chosen parallel smoother on ``A`` and ``B_G``,
    ``B_d`` V-cycles of the auxiliary AMG hierarchies (``aux_solver="amg"``)
    with the same smoother.  ``hx`` may use either ``storage``.
    """

    def __init__(self, hx, smoother="chebyshev", cycle="additive", xp=None, **options):
        if cycle not in ("additive", "multiplicative"):
            raise ValueError("cycle must be 'additive' or 'multiplicative'")
        if hx.aux_solver != "amg":
            raise ValueError("DeviceHiptmairXu needs HiptmairXu(..., aux_solver='amg')")
        self.dev = dev = _Device(xp)
        self.cycle, self.smoother_name = cycle, smoother
        A = _full_matrix(hx.smoother)
        self.S = _smoother(smoother, A, dev, options)
        self.A = self.S.A
        self.G, self.GT = dev.csr(hx.G), dev.csr(sps.csr_array(hx.G).T)
        self.Pi = [(dev.csr(P), dev.csr(sps.csr_array(P).T)) for P in hx.Pi]
        self.BG = DeviceAMG(hx.BG.__self__, smoother, dev=dev, **options)
        self.BPi = [DeviceAMG(B.__self__, smoother, dev=dev, **options) for B in hx.BPi]
        self.shape = A.shape

    def _corrections(self, r):
        x = self.G @ self.BG(self.GT @ r)
        for (P, PT), B in zip(self.Pi, self.BPi):
            x = x + P @ B(PT @ r)
        return x

    def apply(self, r):
        xp = self.dev.xp
        if xp.iscomplexobj(r):  # all operators are real
            return self.apply(r.real.copy()) + 1j * self.apply(r.imag.copy())
        if self.cycle == "additive":
            return self.S.precondition(r) + self._corrections(r)
        A, S = self.A, self.S
        x = S.pre(r)
        x = x + self.G @ self.BG(self.GT @ (r - A @ x))
        r1 = r - A @ x
        for (P, PT), B in zip(self.Pi, self.BPi):
            x = x + P @ B(PT @ r1)
        x = x + self.G @ self.BG(self.GT @ (r - A @ x))
        return S.post(r, x)

    __call__ = apply

    def aslinearoperator(self):
        return self.dev.la.LinearOperator(self.shape, matvec=self.apply, dtype=np.float64)
