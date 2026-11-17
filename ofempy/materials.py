"""Material properties, port of materials/Material.m."""

import numpy as np

__all__ = ["Material"]


class Material:
    """Container for material parameters, accessed by name.

    ``Material(epsilon=1e-4, kappa=2)``; any attribute may be set later.
    A parameter can be

    * a scalar,
    * a constant tensor of shape (d, d),
    * per element values of the part, shape (Ne,) or (Ne, d, d),
    * a function ``f(X)`` of the points ``X`` (Ne, dim) returning (Ne,)
      or (Ne, d, d).
    """

    eps0 = 8.8541878176e-12
    mu0 = 4 * np.pi * 1e-7

    def __init__(self, **props):
        self.__dict__.update(props)

    def __repr__(self):
        return f"Material({', '.join(f'{k}={v!r}' for k, v in self.__dict__.items())})"
