from itertools import product
from math import factorial

import numpy as np
import pytest

from ofempy.quadrature import MAX_ORDER, gauss_simplex


def exact_monomial(exps):
    """int over the reference simplex of prod x_i^a_i = prod a_i! / (sum a_i + dim)!"""
    num = np.prod([factorial(a) for a in exps])
    return num / factorial(sum(exps) + len(exps))


CASES = [(d, o) for d in (1, 2, 3) for o in range(1, (20 if d == 1 else MAX_ORDER[d]) + 1)]


@pytest.mark.parametrize("dim,order", CASES)
def test_exact_up_to_order(dim, order):
    w, l = gauss_simplex(dim, order)
    assert w.ndim == 1 and l.shape == (w.size, dim)
    # points inside the reference simplex
    assert np.all(l >= -1e-15) and np.all(l.sum(axis=1) <= 1 + 1e-15)
    for exps in product(range(order + 1), repeat=dim):
        if sum(exps) > order:
            continue
        val = np.sum(w * np.prod(l ** np.array(exps), axis=1))
        ref = exact_monomial(exps)
        assert abs(val - ref) <= 2e-14 * max(ref, 1e-3), (exps, val, ref)


@pytest.mark.parametrize("dim", [2, 3])
def test_order_zero_and_too_high(dim):
    w0, l0 = gauss_simplex(dim, 0)
    w1, l1 = gauss_simplex(dim, 1)
    np.testing.assert_array_equal(w0, w1)
    np.testing.assert_array_equal(l0, l1)
    with pytest.raises(ValueError):
        gauss_simplex(dim, MAX_ORDER[dim] + 1)


def test_returns_copies():
    w, l = gauss_simplex(2, 3)
    w[:] = 0
    assert gauss_simplex(2, 3)[0].sum() == pytest.approx(0.5)
