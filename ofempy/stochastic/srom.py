"""Stochastic reduced order model, port of ``SROM.m`` (emc_2026).

An SROM represents independent random inputs by a few samples y_k with probabilities p_k (sum 1). The
samples are drawn at random; the probabilities minimise the mismatch of the SROM's marginal CDFs, moments
and second moment (correlation) matrix with those of the inputs. Several random sample sets are tried and
the best is kept. The model is then evaluated only at the samples. The output's CDF is
``sum(p_k for Z_k <= z)`` (``output_cdf``).

Differences to SROM.m (bugs there):

* the moment and correlation targets are the moments of the distributions (``dist.moment(j)``, and
  ``E[X X^T] = mu mu^T + diag(var)`` for independent inputs). SROM.m averaged over the plotting grid
  instead, i.e. it used the moments of a uniform distribution on mean +- 4 std, and treated the grid lines
  of different inputs as paired samples (perfect correlation);
* the CDF error of input i compares with that input's SROM CDF only (SROM.m subtracted the whole
  (gridsize, dim) matrix, adding the other inputs' columns, some still zero);
* runSROM.m plotted ``cumsum(best_props)`` against the sorted outputs without sorting the probabilities;
  ``output_cdf`` reorders them;
* the optimiser is SciPy's SLSQP with exact gradients (fmincon with finite differences in MATLAB), with
  an optional seed (``rng``) for reproducible sample sets.
"""

import numpy as np
from scipy.optimize import minimize

__all__ = ["SROM"]


class SROM:
    """Stochastic reduced order model of independent random inputs.

    Parameters
    ----------
    distributions : sequence of frozen ``scipy.stats`` distributions, one per input (``makedist``).
    size : int
        Number of SROM samples (``len`` in SROM.m).
    gridsize : int
        Points per input at which the CDFs are compared (on mean +- 4 std).
    max_moment : int
        Highest moment matched.
    weights : (3,) float
        Weights of the CDF, moment and correlation errors in the objective (all 1 in SROM.m).

    Attributes after ``optimize``: ``best_samples`` (size, dim), ``best_props`` (size,), ``err`` (best
    objective), ``run_errors`` (objective of every run).

    Example
    -------
    >>> srom = SROM([makedist("Logistic", mu=32.4e6, sigma=2e6), makedist("Normal", mu=0.9, sigma=0.01)], 100)
    >>> srom.optimize(10, rng=0)
    >>> Z = np.array([model(*s) for s in srom.best_samples])
    >>> x, cdf = srom.output_cdf(abs(Z))
    """

    def __init__(self, distributions, size, gridsize=100, max_moment=5, weights=(1.0, 1.0, 1.0)):
        self.distributions = list(distributions)
        self.dim = len(self.distributions)
        self.size = int(size)
        self.gridsize = int(gridsize)
        self.max_moment = int(max_moment)
        self.weights = np.asarray(weights, dtype=float)
        mu = np.array([d.mean() for d in self.distributions])
        sd = np.array([d.std() for d in self.distributions])
        self.grid = np.column_stack([np.linspace(m - 4 * s, m + 4 * s, self.gridsize) for m, s in zip(mu, sd)])
        self.cdf_target = np.column_stack([d.cdf(self.grid[:, i]) for i, d in enumerate(self.distributions)])
        j = np.arange(1, self.max_moment + 1)
        self.moments = np.array([[d.moment(k) for d in self.distributions] for k in j])   # (max_moment, dim)
        # Relative errors; for a zero target (odd moment of a centred input) relative to std**j instead
        self._mom_scale = _scale(self.moments, sd[None, :] ** j[:, None])
        self.correlation = np.outer(mu, mu) + np.diag(sd ** 2)                            # E[X X^T]
        self._corr_scale = _scale(self.correlation, np.outer(sd, sd))
        self.samples = None
        self.props = None
        self.best_samples = None
        self.best_props = None
        self.err = None
        self.run_errors = None

    # ---- sampling -------------------------------------------------------------------------------
    def draw(self, rng=None):
        """``size`` independent random samples of the inputs, (size, dim)."""
        rng = np.random.default_rng(rng)
        return np.column_stack([d.rvs(size=self.size, random_state=rng) for d in self.distributions])

    def generate_samples(self, rng=None):
        """Plain Monte Carlo set (equal probabilities), for comparison; ``generateSamples`` in SROM.m."""
        self.samples = self.draw(rng)
        self.props = np.full(self.size, 1.0 / self.size)
        return self.samples, self.props

    # ---- objective ------------------------------------------------------------------------------
    def _terms(self, y):
        """Matrices that make every error term linear in the probabilities p."""
        A = (y[None, :, :] < self.grid[:, None, :]).astype(float)                # (G, size, dim) CDF
        B = (y.T[None, :, :] ** np.arange(1, self.max_moment + 1)[:, None, None]
             / self._mom_scale[:, :, None])                                       # (J, dim, size)
        C = y[:, :, None] * y[:, None, :] / self._corr_scale[None]                # (size, dim, dim)
        return A, B, C

    def objective(self, p, y, terms=None):
        """Total error (CDF + moments + correlation) and its gradient for probabilities ``p``."""
        return self._objective(p, y, terms)[:2]

    def errors(self, p, y):
        """The three error terms (cdf, moment, correlation), unweighted."""
        return self._objective(p, y, None)[2]

    def _objective(self, p, y, terms):
        A, B, C = self._terms(y) if terms is None else terms
        rc = np.einsum("gkd,k->gd", A, p) - self.cdf_target                     # (G, dim)
        rm = np.einsum("jdk,k->jd", B, p) - self.moments / self._mom_scale      # (J, dim)
        rr = np.einsum("kab,k->ab", C, p) - self.correlation / self._corr_scale  # (dim, dim)
        e = np.array([0.5 * np.sum(rc ** 2), 0.5 * np.sum(rm ** 2), np.sum(rr ** 2)])
        grad = (self.weights[0] * np.einsum("gkd,gd->k", A, rc)
                + self.weights[1] * np.einsum("jdk,jd->k", B, rm)
                + self.weights[2] * 2 * np.einsum("kab,ab->k", C, rr))
        return float(self.weights @ e), grad, e

    # ---- optimisation ---------------------------------------------------------------------------
    def optimize_probabilities(self, y, maxiter=1000, tol=1e-12):
        """Optimal probabilities for fixed samples ``y`` (size, dim); returns ``(p, objective)``."""
        y = np.asarray(y, dtype=float)
        terms = self._terms(y)
        p0 = np.full(self.size, 1.0 / self.size)
        res = minimize(self.objective, p0, args=(y, terms), jac=True, method="SLSQP",
                       bounds=[(0.0, 1.0)] * self.size,
                       constraints=[{"type": "eq", "fun": lambda p: p.sum() - 1.0,
                                     "jac": lambda p: np.ones_like(p)}],
                       options={"maxiter": maxiter, "ftol": tol})
        p = np.clip(res.x, 0.0, None)
        p /= p.sum()
        return p, self.objective(p, y, terms)[0]

    def optimize(self, n_runs=10, rng=None, maxiter=1000, tol=1e-12):
        """Try ``n_runs`` random sample sets, optimise their probabilities and keep the best."""
        rng = np.random.default_rng(rng)
        best = None
        self.run_errors = np.empty(n_runs)
        for r in range(n_runs):
            y = self.draw(rng)
            p, f = self.optimize_probabilities(y, maxiter, tol)
            self.run_errors[r] = f
            if best is None or f < best[2]:
                best = (y, p, f)
        self.best_samples, self.best_props, self.err = best
        return self.best_samples, self.best_props

    # ---- evaluation -----------------------------------------------------------------------------
    def input_cdf(self, samples=None, props=None):
        """SROM CDF of every input on ``grid`` (gridsize, dim); ``compCDF`` in SROM.m (best set by default)."""
        y = self.best_samples if samples is None else np.asarray(samples, dtype=float)
        p = self.best_props if props is None else np.asarray(props, dtype=float)
        return np.einsum("gkd,k->gd", (y[None, :, :] < self.grid[:, None, :]).astype(float), p)

    def output_cdf(self, Z, props=None):
        """Sorted outputs and their CDF, ``Z`` with one real value per sample of the best set."""
        Z = np.asarray(Z)
        if np.iscomplexobj(Z):
            raise TypeError("SROM.output_cdf needs real outputs (e.g. abs(Zt))")
        p = self.best_props if props is None else np.asarray(props, dtype=float)
        if Z.size != p.size:
            raise ValueError(f"expected {p.size} outputs (one per sample), got {Z.size}")
        order = np.argsort(Z.ravel(), kind="stable")
        return Z.ravel()[order].astype(float), np.cumsum(p[order])

    def output_moment(self, Z, j=1, props=None):
        """j-th moment of the output, ``sum p_k Z_k**j``."""
        p = self.best_props if props is None else np.asarray(props, dtype=float)
        return float(p @ np.asarray(Z).ravel() ** j)

    def plot_cdf(self):
        """Input CDFs: exact, plain Monte Carlo set (if generated) and SROM (``plotCDF`` in SROM.m)."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, self.dim, figsize=(5 * self.dim, 4), constrained_layout=True, squeeze=False)
        srom = self.input_cdf()
        mc = self.input_cdf(self.samples, self.props) if self.samples is not None else None
        for i, ax in enumerate(axes[0]):
            ax.plot(self.grid[:, i], self.cdf_target[:, i], lw=2, label="exact")
            if mc is not None:
                ax.plot(self.grid[:, i], mc[:, i], lw=2, label=f"Monte Carlo, {self.size} samples")
            ax.plot(self.grid[:, i], srom[:, i], lw=2, label=f"SROM, {self.size} samples")
            ax.set(xlabel=f"input {i}", ylabel="CDF")
            ax.legend()
        return fig


def _scale(target, fallback):
    """Denominator for relative errors: the target, or ``fallback`` where the target is (nearly) zero."""
    return np.where(np.abs(target) > 1e-8 * fallback, target, fallback)
