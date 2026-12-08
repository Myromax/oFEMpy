"""Non-intrusive polynomial chaos expansion (PCE) of a model output.

The output is expanded in polynomials that are orthonormal for the inputs' distributions,

    Z(x) ~ sum_a c_a Psi_a(xi(x)),    Psi_a(xi) = prod_d psi_{a_d}(xi_d),

with the independent inputs x_d mapped to standard germs xi_d: a standard normal germ with
probabilists' Hermite polynomials, or a uniform germ on [-1, 1] with Legendre polynomials (the
Wiener-Askey families). The map is ``x_d = F_d^{-1}(G(xi_d))`` (F_d the input's CDF, G the germ's).
It is affine for normal inputs with a Hermite germ and for uniform inputs with a Legendre germ, so the
expansion is the classical one there. For any other input (e.g. logistic) it is the isoprobabilistic
transform, and the model becomes a smooth nonlinear function of the germ.

The basis is the total-degree set ``|a|_q <= degree`` (``q = 1``: all products of total degree at most
``degree``; ``q < 1``: hyperbolic truncation, fewer interaction terms). The coefficients come from

* ``method="quadrature"``: spectral projection ``c_a = E[Z Psi_a]`` with a tensor Gauss rule of
  ``points`` (default ``degree + 1``) nodes per input, ``points**dim`` model runs (few inputs);
* ``method="regression"``: least squares on ``n_samples`` (default ``2 * len(basis)``) Latin hypercube
  samples, or on ``samples`` you already have (for example the DDI grid). It also gives a
  leave-one-out error to choose the degree.

Mean, variance and the Sobol sensitivity indices follow from the coefficients. The output distribution
is sampled from the cheap surrogate.
"""

from itertools import product
from math import sqrt

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from numpy.polynomial.legendre import leggauss
from scipy import stats
from scipy.stats import qmc

__all__ = ["PCE", "multi_indices"]

GERMS = ("hermite", "legendre")


def multi_indices(dim, degree, q=1.0):
    """Multi-indices ``a`` (P, dim) with ``(sum a_d**q)**(1/q) <= degree``, by total degree."""
    def total(d, budget):            # all indices of d entries with total degree <= budget
        if d == 0:
            yield ()
            return
        for k in range(budget + 1):
            for rest in total(d - 1, budget - k):
                yield (k,) + rest

    out = [a for a in total(dim, degree) if sum(k ** q for k in a) ** (1 / q) <= degree + 1e-10]
    out.sort(key=lambda a: (sum(a), tuple(-k for k in a)))
    return np.array(out, dtype=int).reshape(-1, dim)


def orthonormal_polynomials(germ, xi, degree):
    """psi_0 .. psi_degree at ``xi`` (N,), orthonormal for the germ, shape (N, degree + 1)."""
    xi = np.asarray(xi, dtype=float)
    psi = np.empty(xi.shape + (degree + 1,))
    psi[..., 0] = 1.0
    if germ == "hermite":            # He_{n+1} = xi He_n - n He_{n-1}, psi_n = He_n / sqrt(n!)
        if degree >= 1:
            psi[..., 1] = xi
        for n in range(1, degree):
            psi[..., n + 1] = (xi * psi[..., n] - sqrt(n) * psi[..., n - 1]) / sqrt(n + 1)
    elif germ == "legendre":         # psi_n = sqrt(2n + 1) P_n for the uniform density 1/2 on [-1, 1]
        P = np.empty_like(psi)
        P[..., 0] = 1.0
        if degree >= 1:
            P[..., 1] = xi
        for n in range(1, degree):
            P[..., n + 1] = ((2 * n + 1) * xi * P[..., n] - n * P[..., n - 1]) / (n + 1)
        psi = P * np.sqrt(2 * np.arange(degree + 1) + 1)
    else:
        raise ValueError(f"unknown germ {germ!r}; expected one of {GERMS}")
    return psi


def _gauss(germ, n):
    """Gauss rule of n nodes for the germ's probability measure (weights sum to 1)."""
    x, w = hermegauss(n) if germ == "hermite" else leggauss(n)
    return x, w / w.sum()


def _default_germ(dist):
    return "legendre" if getattr(getattr(dist, "dist", None), "name", "") == "uniform" else "hermite"


class PCE:
    """Polynomial chaos expansion of a model with independent random inputs.

    Parameters
    ----------
    distributions : sequence of frozen ``scipy.stats`` distributions, one per input (``makedist``).
    degree : int
        Maximum total polynomial degree.
    method : "quadrature" or "regression"
    points : int or sequence of int
        Quadrature nodes per input (default ``degree + 1``, exact for a model of degree ``degree + 1``
        in each germ).
    n_samples : int
        Regression samples (default ``2 * len(basis)``).
    samples : (N, dim) array
        Your own regression points in the inputs' space (instead of the Latin hypercube).
    germ : str or sequence of str
        "hermite" or "legendre" per input; default Legendre for uniform inputs, else Hermite.
    q : float
        Hyperbolic truncation of the basis (1: total degree).
    rng : seed or Generator for the Latin hypercube.

    Attributes
    ----------
    samples : (N, dim) inputs at which to evaluate the model (quadrature: tensor nodes, the last input
        running fastest).
    xi : (N, dim) the same points as germs.
    basis : (P, dim) multi-indices; ``coefficients`` (P,) or (P, m) after ``fit``.

    Example
    -------
    >>> pce = PCE([makedist("Logistic", mu=32.4e6, sigma=2e6), makedist("Normal", mu=0.9, sigma=0.01)], 4)
    >>> pce.fit([model(*s) for s in pce.samples])                 # 25 model runs
    >>> pce.mean, pce.std, pce.sobol()
    >>> x, cdf = pce.distribution(fn=np.abs)
    """

    def __init__(self, distributions, degree, method="quadrature", points=None, n_samples=None, samples=None,
                 germ=None, q=1.0, rng=None):
        self.distributions = list(distributions)
        self.dim = len(self.distributions)
        if self.dim < 1:
            raise ValueError("at least one random input is needed")
        self.degree = int(degree)
        if germ is None:
            self.germs = [_default_germ(d) for d in self.distributions]
        else:
            self.germs = [germ] * self.dim if isinstance(germ, str) else list(germ)
        for g in self.germs:
            if g not in GERMS:
                raise ValueError(f"unknown germ {g!r}; expected one of {GERMS}")
        self.basis = multi_indices(self.dim, self.degree, q)
        self.method = method
        self.weights = None
        if samples is not None:
            method = self.method = "regression"
            self.samples = np.asarray(samples, dtype=float).reshape(-1, self.dim)
            self.xi = self.to_germ(self.samples)
        elif method == "quadrature":
            pts = np.broadcast_to(np.asarray(self.degree + 1 if points is None else points, dtype=int),
                                  (self.dim,))
            rules = [_gauss(g, int(n)) for g, n in zip(self.germs, pts)]
            self.xi = np.array(list(product(*[r[0] for r in rules]))).reshape(-1, self.dim)
            self.weights = np.prod(np.array(list(product(*[r[1] for r in rules]))).reshape(-1, self.dim), axis=1)
            self.samples = self.to_input(self.xi)
        elif method == "regression":
            n = 2 * len(self.basis) if n_samples is None else int(n_samples)
            u = qmc.LatinHypercube(d=self.dim, seed=np.random.default_rng(rng)).random(n)
            self.xi = np.column_stack([stats.norm.ppf(u[:, d]) if g == "hermite" else 2 * u[:, d] - 1
                                       for d, g in enumerate(self.germs)])
            self.samples = self.to_input(self.xi)
        else:
            raise ValueError(f"unknown method {method!r}; expected 'quadrature' or 'regression'")
        if self.method == "regression" and self.samples.shape[0] < len(self.basis):
            raise ValueError(f"{self.samples.shape[0]} samples for {len(self.basis)} basis functions")
        self.coefficients = None
        self.loo_error = None

    # ---- germ <-> input maps ----------------------------------------------------------------------
    def to_input(self, xi):
        """Inputs for germ values ``xi`` (N, dim)."""
        xi = np.atleast_2d(np.asarray(xi, dtype=float))
        X = np.empty_like(xi)
        for d, (dist, g) in enumerate(zip(self.distributions, self.germs)):
            if g == "hermite":   # tails through sf/isf to keep the precision of the upper tail
                up = xi[:, d] > 0
                X[:, d] = dist.ppf(stats.norm.cdf(xi[:, d]))
                X[up, d] = dist.isf(stats.norm.sf(xi[up, d]))
            else:
                X[:, d] = dist.ppf((xi[:, d] + 1) / 2)
        return X

    def to_germ(self, X):
        """Germ values for inputs ``X`` (N, dim)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        xi = np.empty_like(X)
        for d, (dist, g) in enumerate(zip(self.distributions, self.germs)):
            if g == "hermite":
                up = X[:, d] > dist.median()
                xi[:, d] = stats.norm.ppf(dist.cdf(X[:, d]))
                xi[up, d] = stats.norm.isf(dist.sf(X[up, d]))
            else:
                xi[:, d] = 2 * dist.cdf(X[:, d]) - 1
        return xi

    def design_matrix(self, xi):
        """Basis functions at germ points ``xi`` (N, dim), shape (N, P)."""
        xi = np.atleast_2d(np.asarray(xi, dtype=float))
        Psi = np.ones((xi.shape[0], len(self.basis)))
        for d, g in enumerate(self.germs):
            psi = orthonormal_polynomials(g, xi[:, d], int(self.basis[:, d].max()))
            Psi *= psi[:, self.basis[:, d]]
        return Psi

    # ---- fitting ----------------------------------------------------------------------------------
    def fit(self, Z):
        """Coefficients from the outputs at ``samples``: Z (N,) or (N, m), real or complex."""
        Z = np.asarray(Z)
        if Z.shape[0] != self.samples.shape[0]:
            raise ValueError(f"expected {self.samples.shape[0]} outputs (one per sample), got {Z.shape[0]}")
        Psi = self.design_matrix(self.xi)
        if self.method == "quadrature":
            self.coefficients = np.einsum("n,np,n...->p...", self.weights, Psi, Z)
        else:
            Q, R = np.linalg.qr(Psi)
            self.coefficients = np.linalg.solve(R, Q.T @ Z)
            # leave-one-out error relative to the output variance (hat matrix diagonal = row norms of Q)
            h = np.einsum("np,np->n", Q, Q)
            r = (Z - Psi @ self.coefficients) / (1 - h).reshape((-1,) + (1,) * (Z.ndim - 1))
            var = np.var(Z, axis=0)
            self.loo_error = np.mean(np.abs(r) ** 2, axis=0) / np.where(var > 0, var, 1.0)
        return self.coefficients

    def _check(self):
        if self.coefficients is None:
            raise RuntimeError("call fit(Z) first")
        return self.coefficients

    # ---- statistics -------------------------------------------------------------------------------
    @property
    def mean(self):
        return self._check()[0]

    @property
    def variance(self):
        return np.sum(np.abs(self._check()[1:]) ** 2, axis=0)

    @property
    def std(self):
        return np.sqrt(self.variance)

    def sobol(self):
        """First-order and total Sobol indices, each (dim,) or (dim, m) (0 for a constant output)."""
        c2 = np.abs(self._check()) ** 2
        var = np.sum(c2[1:], axis=0)
        var = np.where(var > 0, var, np.inf)
        active = self.basis > 0
        only = active & (active.sum(axis=1, keepdims=True) == 1)
        first = np.stack([c2[only[:, d]].sum(axis=0) for d in range(self.dim)]) / var
        total = np.stack([c2[active[:, d]].sum(axis=0) for d in range(self.dim)]) / var
        return first, total

    # ---- surrogate --------------------------------------------------------------------------------
    def __call__(self, X):
        """Surrogate at inputs ``X`` (N, dim)."""
        return self.evaluate_germ(self.to_germ(X))

    def evaluate_germ(self, xi):
        return self.design_matrix(xi) @ self._check()

    def sample_germ(self, n, rng=None):
        rng = np.random.default_rng(rng)
        return np.column_stack([rng.standard_normal(n) if g == "hermite" else rng.uniform(-1, 1, n)
                                for g in self.germs])

    def sample(self, n=100_000, rng=None, fn=None, chunk=100_000):
        """Surrogate outputs at ``n`` random inputs (``fn`` applied to each output, e.g. ``np.abs``)."""
        xi = self.sample_germ(n, rng)
        out = [self.evaluate_germ(xi[i:i + chunk]) for i in range(0, n, chunk)]
        Z = np.concatenate(out)
        return Z if fn is None else fn(Z)

    def distribution(self, n=100_000, rng=None, fn=None):
        """Sorted surrogate outputs and their empirical CDF (one real scalar output)."""
        Z = self._scalar(self.sample(n, rng, fn))
        x = np.sort(Z)
        return x, np.arange(1, x.size + 1) / x.size

    def pdf(self, bins=100, n=100_000, rng=None, fn=None):
        """Histogram density of the surrogate output: bin centres and density."""
        Z = self._scalar(self.sample(n, rng, fn))
        dens, edges = np.histogram(Z, bins=bins, density=True)
        return 0.5 * (edges[1:] + edges[:-1]), dens

    @staticmethod
    def _scalar(Z):
        Z = np.asarray(Z)
        if np.iscomplexobj(Z):
            raise TypeError("the distribution needs a real output: pass fn=np.abs (or np.real, ...)")
        if Z.ndim != 1:
            raise ValueError("the distribution needs one output per sample: pick one with fn, "
                             "e.g. fn=lambda z: abs(z[:, 0])")
        return Z
