import numpy as np
import pytest
from scipy import stats

from ofempy.stochastic import DDI, PCE, makedist, multi_indices
from ofempy.stochastic.pce import _gauss, orthonormal_polynomials


def test_multi_indices():
    a = multi_indices(2, 3)
    assert len(a) == 10 and tuple(a[0]) == (0, 0) and a.sum(axis=1).max() == 3
    assert np.all(np.diff(a.sum(axis=1)) >= 0)
    assert len(multi_indices(3, 4)) == 35                       # binom(3 + 4, 4)
    assert len(multi_indices(10, 3)) == 286                     # binom(13, 3), no 4**10 loop
    hyp = set(map(tuple, multi_indices(2, 4, q=0.5)))           # (a1^q + a2^q)^(1/q) <= 4
    assert (1, 1) in hyp and (4, 0) in hyp and (2, 1) not in hyp and (2, 2) not in hyp


@pytest.mark.parametrize("germ", ["hermite", "legendre"])
def test_polynomials_orthonormal(germ):
    x, w = _gauss(germ, 12)
    psi = orthonormal_polynomials(germ, x, 8)
    np.testing.assert_allclose(psi.T @ (w[:, None] * psi), np.eye(9), atol=1e-12)


def test_polynomial_model_exact():
    # Z = 1 + 2 x1 + x1 x2^2, x1 ~ N(1, 0.5), x2 ~ N(-1, 2): a polynomial of degree 3 in the germs
    d1, d2 = stats.norm(1, 0.5), stats.norm(-1, 2)
    model = lambda X: 1 + 2 * X[:, 0] + X[:, 0] * X[:, 1] ** 2
    mean = 1 + 2 * 1 + 1 * (4 + 1)
    # E[Z^2] by independence: E[(1 + 2x1)^2] + 2 E[(1+2x1) x1] E[x2^2] + E[x1^2] E[x2^4]
    Ex1, Ex1_2 = 1, 1.25
    Ex2_2, Ex2_4 = 5, stats.norm(-1, 2).moment(4)
    EZ2 = (1 + 4 * Ex1 + 4 * Ex1_2) + 2 * (Ex1 + 2 * Ex1_2) * Ex2_2 + Ex1_2 * Ex2_4
    for kw in [dict(method="quadrature"), dict(method="regression", rng=0)]:
        pce = PCE([d1, d2], 3, **kw)
        pce.fit(model(pce.samples))
        assert pce.mean == pytest.approx(mean, rel=1e-12)
        assert pce.variance == pytest.approx(EZ2 - mean ** 2, rel=1e-11)
        X = np.random.default_rng(1).normal([1, -1], [0.5, 2], (20, 2))
        np.testing.assert_allclose(pce(X), model(X), rtol=1e-10, atol=1e-10)
        if kw["method"] == "regression":
            assert pce.loo_error < 1e-20


def test_ishigami_sobol():
    a, b = 7.0, 0.1
    dists = [stats.uniform(-np.pi, 2 * np.pi)] * 3
    pce = PCE(dists, 14, points=16)
    assert pce.germs == ["legendre"] * 3
    X = pce.samples
    pce.fit(np.sin(X[:, 0]) + a * np.sin(X[:, 1]) ** 2 + b * X[:, 2] ** 4 * np.sin(X[:, 0]))
    V1 = 0.5 * (1 + b * np.pi ** 4 / 5) ** 2
    V2 = a ** 2 / 8
    V13 = 8 * b ** 2 * np.pi ** 8 / 225
    V = V1 + V2 + V13
    assert pce.mean == pytest.approx(a / 2, rel=1e-6)
    assert pce.variance == pytest.approx(V, rel=1e-4)
    first, total = pce.sobol()
    np.testing.assert_allclose(first, [V1 / V, V2 / V, 0], atol=2e-4)
    np.testing.assert_allclose(total, [(V1 + V13) / V, V2 / V, V13 / V], atol=2e-4)


def test_logistic_input_through_transform():
    # Z = x for a logistic input: not a polynomial in the Hermite germ, the expansion converges
    d = makedist("Logistic", mu=32.4e6, sigma=2e6)
    pce = PCE([d], 10)
    assert pce.germs == ["hermite"]
    pce.fit(pce.samples[:, 0])
    assert pce.mean == pytest.approx(d.mean(), rel=1e-9)
    assert pce.std == pytest.approx(d.std(), rel=2e-3)
    np.testing.assert_allclose(pce.to_input(pce.to_germ(pce.samples)), pce.samples, rtol=1e-12)


def test_distribution_of_linear_output():
    dists = [stats.norm(1, 1), stats.norm(2, 0.5)]
    pce = PCE(dists, 1)
    pce.fit(pce.samples.sum(axis=1))
    exact = stats.norm(3, np.sqrt(1.25))
    x, cdf = pce.distribution(200_000, rng=0)
    assert np.max(np.abs(cdf - exact.cdf(x))) < 5e-3
    c, dens = pce.pdf(50, 200_000, rng=0)
    assert np.max(np.abs(dens - exact.pdf(c))) < 0.03 * exact.pdf(3)


def test_vector_and_complex_outputs():
    dists = [stats.norm(0, 1), stats.uniform(0, 1)]
    pce = PCE(dists, 3)
    X = pce.samples
    Z = np.column_stack([X[:, 0] + 1j * X[:, 1], X[:, 0] * X[:, 1]])      # two outputs, complex
    c = pce.fit(Z)
    assert c.shape == (len(pce.basis), 2) and np.iscomplexobj(c)
    np.testing.assert_allclose(pce.mean, [0.5j, 0], atol=1e-14)
    np.testing.assert_allclose(pce.variance, [1 + 1 / 12, 1 / 3], rtol=1e-12)
    first, total = pce.sobol()
    assert first.shape == (2, 2)
    with pytest.raises(TypeError):
        pce.distribution(10)
    x, cdf = pce.distribution(1000, rng=0, fn=lambda z: np.abs(z[:, 0]))
    assert x.shape == (1000,)


def test_regression_on_ddi_samples():
    # fit a PCE to model runs that exist already, e.g. a DDI grid
    dists = [makedist("Logistic", mu=32.4e6, sigma=2e6), makedist("Normal", mu=0.9, sigma=0.01)]
    ddi = DDI(dists, 11)
    model = lambda X: 1e-3 * (1 + 30 * (X[:, 1] - 0.9)) / np.sqrt(X[:, 0] / 3e7)
    pce = PCE(dists, 6, samples=ddi.samples)
    assert pce.method == "regression"
    pce.fit(model(ddi.samples))
    assert pce.loo_error < 1e-6
    ref = PCE(dists, 6)
    ref.fit(model(ref.samples))
    assert pce.mean == pytest.approx(ref.mean, rel=1e-5)
    assert pce.std == pytest.approx(ref.std, rel=1e-3)


def test_errors():
    with pytest.raises(ValueError):
        PCE([stats.norm()], 2, method="sparse")
    with pytest.raises(ValueError):
        PCE([stats.norm()], 2, germ="laguerre")
    with pytest.raises(ValueError):
        PCE([stats.norm()] * 2, 3, method="regression", n_samples=5)
    pce = PCE([stats.norm()], 2)
    with pytest.raises(RuntimeError):
        pce.mean
    with pytest.raises(ValueError):
        pce.fit(np.ones(2))
