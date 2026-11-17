"""Symbolic (scaled, integrated) Legendre polynomials, port of tools/LegPoly.m."""

import sympy as sp

x, t = sp.symbols("x t")


class LegPoly:
    """Legendre polynomials and their scaled / integrated variants.

    After ``compute_polynomials(order)``:

    * ``leg[n]``     Legendre polynomial P_n(x)
    * ``legS[n]``    scaled Legendre polynomial t^n P_n(x/t)
    * ``legInt[n]``  integrated Legendre polynomial, legInt[1] = (x^2-1)/2,
                     vanishing at x = +-1 for n >= 1
    * ``legIntS[n]`` scaled integrated Legendre polynomial (homogeneous in
                     x, t; vanishes at x = +-t for n >= 1)

    The lists are indexed exactly like the MATLAB arrays minus one, i.e.
    MATLAB ``leg(n+1)`` is ``leg[n]``.
    """

    def __init__(self):
        self.leg = []
        self.legS = []
        self.legInt = []
        self.legIntS = []

    def compute_polynomials(self, order):
        self.leg = [sp.Integer(1), x]
        self.legS = [sp.Integer(1), x]
        self.legInt = [x, (x**2 - 1) / 2]
        self.legIntS = [x, (x**2 - t**2) / 2]
        for n in range(1, order + 1):
            # Bonnet: (n+1) P_{n+1} = (2n+1) x P_n - n P_{n-1}
            self.leg.append(sp.expand(((2 * n + 1) * x * self.leg[n] - n * self.leg[n - 1]) / (n + 1)))
            self.legS.append(
                sp.expand(((2 * n + 1) * x * self.legS[n] - n * t**2 * self.legS[n - 1]) / (n + 1))
            )
        for n in range(2, order + 1):
            self.legInt.append(
                sp.expand(((2 * n - 1) * x * self.legInt[n - 1] - (n - 2) * self.legInt[n - 2]) / (n + 1))
            )
            self.legIntS.append(
                sp.expand(
                    ((2 * n - 1) * x * self.legIntS[n - 1] - (n - 2) * t**2 * self.legIntS[n - 2]) / (n + 1)
                )
            )
        return self
