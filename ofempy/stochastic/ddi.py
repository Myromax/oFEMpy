"""Distribution of a scalar output by direct domain integration, port of ``DDI.m`` (emc_2026).

The parameter box ``mean +- std_val * std`` of independent random inputs is covered by a tensor grid.
The model is evaluated at every grid point (the samples); the grid is triangulated, the probability of
every simplex is the integral of the joint pdf over it, and the pdf of the output spreads each simplex's
probability uniformly over the range of the output values at its vertices.
"""

import numpy as np
from scipy.spatial import Delaunay

from ..quadrature import gauss_simplex

__all__ = ["DDI"]


class DDI:
    """Direct domain integration over a tensor grid of independent inputs.

    Parameters
    ----------
    distributions : sequence of frozen ``scipy.stats`` distributions, one per input (``makedist``).
    n : int or sequence of int
        Grid points per input (MATLAB: the same ``n`` for all).
    std_val : float
        Half width of the box in standard deviations (3 in DDI.m).
    order : int
        Quadrature order for the simplex probabilities (7 in DDI.m).

    Attributes
    ----------
    grid : list of (n_i,) arrays, the grid lines.
    samples : (N, dim) points at which to evaluate the model.  Same order as MATLAB's ``ddi.co``
        (``meshgrid`` flattened column-major: the second input runs fastest, then the first, then the
        third), so MATLAB sample k is ``samples[k - 1]``.
    tri : (Ntri, dim + 1) simplices (indices into ``samples``).
    props : (Ntri,) simplex probabilities, after ``compute_props()``; their sum is the probability of the
        box (below 1, the rest lies outside).

    Example
    -------
    >>> ddi = DDI([makedist("Logistic", mu=32.4e6, sigma=2e6), makedist("Normal", mu=0.9, sigma=0.01)], 31)
    >>> ddi.compute_props()
    >>> Z = np.array([model(*s) for s in ddi.samples])
    >>> x, pdf, cdf = ddi.distribution(Z)
    """

    def __init__(self, distributions, n, std_val=3.0, order=7):
        self.distributions = list(distributions)
        self.dim = len(self.distributions)
        if self.dim < 1:
            raise ValueError("at least one random input is needed")
        n = np.broadcast_to(np.asarray(n, dtype=int), (self.dim,))
        self.order = order
        self.grid = [np.linspace(d.mean() - std_val * d.std(), d.mean() + std_val * d.std(), int(k))
                     for d, k in zip(self.distributions, n)]
        # MATLAB [X, Y, Z] = meshgrid(x, y, z); co = [X(:) Y(:) Z(:)]
        mesh = np.meshgrid(*self.grid)
        self.samples = np.column_stack([m.ravel(order="F") for m in mesh])
        self.tri = self._triangulate()
        self.props = None

    def _triangulate(self):
        if self.dim == 1:
            order = np.argsort(self.samples[:, 0], kind="stable")
            return np.column_stack([order[:-1], order[1:]])
        # Triangulate in normalised coordinates: inputs of very different magnitude (conductivity ~1e7
        # next to a coverage ~1) make Qhull drop most of the grid.  The probabilities use the real ones.
        lo, hi = self.samples.min(axis=0), self.samples.max(axis=0)
        return Delaunay((self.samples - lo) / np.where(hi > lo, hi - lo, 1.0)).simplices

    @property
    def num_samples(self):
        return self.samples.shape[0]

    def joint_pdf(self, X):
        """Product of the marginal pdfs at points ``X`` (..., dim)."""
        X = np.asarray(X, dtype=float)
        p = np.ones(X.shape[:-1])
        for i, d in enumerate(self.distributions):
            p = p * d.pdf(X[..., i])
        return p

    def compute_props(self):
        """Probability of every simplex: the joint pdf integrated with ``gauss_simplex(dim, order)``."""
        v = self.samples[self.tri]                                  # (Ntri, dim+1, dim)
        D = v[:, :-1, :] - v[:, -1:, :]                             # edges to the last vertex
        detD = np.abs(np.linalg.det(D)) if self.dim > 1 else np.abs(D[:, 0, 0])
        w, l = gauss_simplex(self.dim, self.order)
        # DDI.m: X = [v_1 ... v_dim+1] * [l; 1 - sum(l)]
        bary = np.column_stack([l, 1.0 - l.sum(axis=1)])            # (Nq, dim+1)
        X = np.einsum("qk,tkd->tqd", bary, v)                       # (Ntri, Nq, dim)
        self.props = (self.joint_pdf(X) @ w) * detD
        return self.props

    def compute_pdf(self, Z):
        """``computePDF.m``: piecewise constant pdf of the output ``Z`` (one real value per sample).

        Returns an (N,) array: entry i is the density on [x_i, x_{i+1}] of the sorted outputs x (evaluated
        at the midpoint); the last entry is 0.
        """
        if self.props is None:
            self.compute_props()
        Z = self._values(Z)
        Ztri = Z[self.tri]
        zmin, zmax = Ztri.min(axis=1), Ztri.max(axis=1)
        xs = np.sort(Z)
        xm = 0.5 * (xs[1:] + xs[:-1])
        keep = zmax > zmin           # a flat simplex has no width to spread over (MATLAB: Inf or nothing)
        lo = np.searchsorted(xm, zmin[keep], side="left")           # first midpoint >= zmin
        hi = np.searchsorted(xm, zmax[keep], side="right")          # first midpoint > zmax
        dens = self.props[keep] / (zmax[keep] - zmin[keep])
        acc = np.zeros(Z.size)
        np.add.at(acc, lo, dens)
        np.add.at(acc, hi, -dens)
        pdf = np.zeros(Z.size)
        pdf[:-1] = np.cumsum(acc)[:-1]
        return pdf

    def compute_cdf(self, x, pdf):
        """``computeCDF.m``: CDF at the sorted outputs ``x`` from ``compute_pdf``.

        Half of the probability outside the box is put below the smallest output and half above the
        largest, so the CDF starts at ``(1 - sum(props)) / 2``.
        """
        x = np.asarray(x, dtype=float)
        pdf = np.asarray(pdf, dtype=float)
        cdf = np.empty(pdf.size)
        cdf[0] = (1.0 - self.props.sum()) / 2
        cdf[1:-1] = cdf[0] + np.cumsum(np.diff(x[:-1]) * pdf[:-2])
        cdf[-1] = cdf[-2] + cdf[0]
        return cdf

    def distribution(self, Z):
        """Sorted outputs, pdf and CDF of ``Z`` (one real value per sample; take ``abs`` of complex ones)."""
        Z = self._values(Z)
        pdf = self.compute_pdf(Z)
        x = np.sort(Z)
        return x, pdf, self.compute_cdf(x, pdf)

    def _values(self, Z):
        Z = np.asarray(Z)
        if np.iscomplexobj(Z):
            raise TypeError("DDI needs real outputs (e.g. abs(Zt))")
        Z = Z.astype(float).ravel()
        if Z.size != self.num_samples:
            raise ValueError(f"expected {self.num_samples} outputs (one per sample), got {Z.size}")
        return Z
