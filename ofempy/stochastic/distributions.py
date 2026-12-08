"""MATLAB ``makedist`` names and parameters mapped to frozen SciPy distributions.

Every method in :mod:`ofempy.stochastic` takes frozen ``scipy.stats`` distributions (anything with
``mean()``, ``std()``, ``pdf``, ``cdf``, ``moment`` and ``rvs``); this helper only saves translating
MATLAB parameter names when porting a study.
"""

import math

from scipy import stats

__all__ = ["makedist"]


def _triangular(a, b, c):
    return stats.triang(c=(b - a) / (c - a), loc=a, scale=c - a)


_DISTS = {
    # name: (MATLAB parameters with defaults, constructor)
    "normal": ({"mu": 0.0, "sigma": 1.0}, lambda mu, sigma: stats.norm(loc=mu, scale=sigma)),
    "logistic": ({"mu": 0.0, "sigma": 1.0}, lambda mu, sigma: stats.logistic(loc=mu, scale=sigma)),
    "uniform": ({"lower": 0.0, "upper": 1.0}, lambda lower, upper: stats.uniform(loc=lower, scale=upper - lower)),
    "lognormal": ({"mu": 0.0, "sigma": 1.0}, lambda mu, sigma: stats.lognorm(s=sigma, scale=math.exp(mu))),
    "exponential": ({"mu": 1.0}, lambda mu: stats.expon(scale=mu)),
    "weibull": ({"a": 1.0, "b": 1.0}, lambda a, b: stats.weibull_min(c=b, scale=a)),
    "gamma": ({"a": 1.0, "b": 1.0}, lambda a, b: stats.gamma(a=a, scale=b)),
    "beta": ({"a": 1.0, "b": 1.0}, lambda a, b: stats.beta(a=a, b=b)),
    "triangular": ({"a": 0.0, "b": 0.5, "c": 1.0}, _triangular),
}


def makedist(name, **params):
    """``makedist('Logistic', 'mu', mu, 'sigma', s)`` -> ``makedist("Logistic", mu=mu, sigma=s)``.

    Supported (MATLAB parameter names and defaults): Normal (mu, sigma), Logistic (mu, sigma; sigma is the
    scale, std = sigma*pi/sqrt(3)), Uniform (lower, upper), Lognormal (mu, sigma of log X), Exponential (mu,
    the mean), Weibull (a scale, b shape), Gamma (a shape, b scale), Beta (a, b), Triangular (a lower,
    b peak, c upper).
    """
    key = name.lower()
    if key not in _DISTS:
        raise ValueError(f"unknown distribution {name!r}; supported: {', '.join(sorted(_DISTS))}")
    defaults, make = _DISTS[key]
    unknown = set(params) - set(defaults)
    if unknown:
        raise ValueError(f"{name}: unknown parameter(s) {sorted(unknown)}; expected {list(defaults)}")
    return make(**{**defaults, **params})
