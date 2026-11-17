import sympy as sp

from ofempy.legendre import LegPoly, t, x

ORDER = 7


def test_legendre_matches_sympy():
    leg = LegPoly().compute_polynomials(ORDER)
    assert len(leg.leg) == ORDER + 2
    for n, p in enumerate(leg.leg):
        assert sp.expand(p - sp.legendre(n, x)) == 0


def test_scaled_legendre():
    leg = LegPoly().compute_polynomials(ORDER)
    for n, p in enumerate(leg.legS):
        assert sp.simplify(p - t**n * sp.legendre(n, x / t)) == 0


def test_integrated_legendre():
    leg = LegPoly().compute_polynomials(ORDER)
    assert len(leg.legInt) == ORDER + 1
    for n in range(1, ORDER + 1):
        # legInt[n]' = P_n and it vanishes at both ends
        assert sp.expand(sp.diff(leg.legInt[n], x) - sp.legendre(n, x)) == 0
        assert leg.legInt[n].subs(x, 1) == 0 and leg.legInt[n].subs(x, -1) == 0
        # scaled version is the homogenisation of the unscaled one
        assert sp.simplify(leg.legIntS[n] - t ** (n + 1) * leg.legInt[n].subs(x, x / t)) == 0
