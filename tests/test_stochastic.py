import numpy as np
import pytest
from scipy import stats
from scipy.optimize import check_grad

from ofempy.stochastic import DDI, SROM, makedist


def tube_inputs():
    """The two inputs of emc_2026 runFullTube.m (conductivity, optical coverage)."""
    return [makedist("Logistic", mu=32.4e6, sigma=2e6), makedist("Normal", mu=0.9, sigma=0.01)]


def box_probability(dists, std_val=3.0):
    return np.prod([d.cdf(d.mean() + std_val * d.std()) - d.cdf(d.mean() - std_val * d.std()) for d in dists])


# ---- makedist -----------------------------------------------------------------------------------
def test_makedist():
    d = makedist("Logistic", mu=2.0, sigma=0.5)
    assert d.mean() == pytest.approx(2.0) and d.std() == pytest.approx(0.5 * np.pi / np.sqrt(3))
    assert makedist("lognormal", mu=0.1, sigma=0.2).mean() == pytest.approx(np.exp(0.1 + 0.02))
    assert makedist("Uniform", lower=1, upper=3).std() == pytest.approx(2 / np.sqrt(12))
    assert makedist("Triangular", a=0, b=1, c=4).mean() == pytest.approx(5 / 3)
    with pytest.raises(ValueError):
        makedist("Cauchy")
    with pytest.raises(ValueError):
        makedist("Normal", mean=1)


# ---- DDI ----------------------------------------------------------------------------------------
def test_ddi_sample_order_matches_matlab_meshgrid():
    # MATLAB: [X, Y] = meshgrid(x, y); co(:, k) = [X(k); Y(k)] -> the second input runs fastest
    ddi = DDI(tube_inputs(), 4)
    x, y = ddi.grid
    np.testing.assert_array_equal(ddi.samples[:4], np.column_stack([np.full(4, x[0]), y]))
    np.testing.assert_array_equal(ddi.samples[4], [x[1], y[0]])
    # 3D: meshgrid(x, y, z) -> y fastest, then x, then z
    ddi3 = DDI([stats.norm(), stats.norm(1, 2), stats.uniform()], (2, 3, 4))
    assert ddi3.samples.shape == (24, 3)
    np.testing.assert_array_equal(ddi3.samples[1], [ddi3.grid[0][0], ddi3.grid[1][1], ddi3.grid[2][0]])
    np.testing.assert_array_equal(ddi3.samples[3], [ddi3.grid[0][1], ddi3.grid[1][0], ddi3.grid[2][0]])
    np.testing.assert_array_equal(ddi3.samples[6], [ddi3.grid[0][0], ddi3.grid[1][0], ddi3.grid[2][1]])


@pytest.mark.parametrize("dists", [[stats.norm(1, 2)],
                                   tube_inputs(),
                                   [stats.norm(), stats.logistic(1, 0.3), stats.norm(-1, 2)]],
                         ids=["1d", "2d", "3d"])
def test_ddi_props_sum_to_box_probability(dists):
    ddi = DDI(dists, 9 if len(dists) == 3 else 31)
    props = ddi.compute_props()
    assert np.all(props >= 0)
    # the simplices tile the box
    v = ddi.samples[ddi.tri]
    vol = np.abs(np.linalg.det(v[:, 1:] - v[:, :1])) if len(dists) > 1 else np.abs(v[:, 1, 0] - v[:, 0, 0])
    box = np.prod([g[-1] - g[0] for g in ddi.grid])
    assert vol.sum() / np.prod(range(1, len(dists) + 1)) == pytest.approx(box, rel=1e-12)
    assert props.sum() == pytest.approx(box_probability(dists), rel=1e-3)


def test_ddi_pdf_matches_matlab_loop():
    ddi = DDI(tube_inputs(), 11)
    ddi.compute_props()
    Z = np.random.default_rng(0).random(ddi.num_samples)
    # computePDF.m, literally
    Ztri = Z[ddi.tri]
    zmin, zmax = Ztri.min(axis=1), Ztri.max(axis=1)
    xs = np.sort(Z)
    xm = 0.5 * (xs[1:] + xs[:-1])
    ref = np.zeros(Z.size)
    for i in range(ddi.tri.shape[0]):
        m = (xm >= zmin[i]) & (xm <= zmax[i])
        ref[:-1][m] += ddi.props[i] / (zmax[i] - zmin[i])
    np.testing.assert_allclose(ddi.compute_pdf(Z), ref, rtol=1e-12, atol=1e-12 * ref.max())


def test_ddi_recovers_distribution_of_linear_output():
    # Z = X1 + c X2 with independent normals is normal; c irrational avoids tied outputs on the grid
    c = np.sqrt(2)
    dists = [stats.norm(1, 1), stats.norm(2, 0.5)]
    ddi = DDI(dists, 41)
    x, pdf, cdf = ddi.distribution(ddi.samples @ [1, c])
    exact = stats.norm(1 + 2 * c, np.sqrt(1 + 0.25 * c ** 2))
    assert np.all(np.diff(cdf) >= 0)
    inner = (x > exact.ppf(0.05)) & (x < exact.ppf(0.95))
    assert np.max(np.abs(cdf - exact.cdf(x))[inner]) < 0.01
    xm = 0.5 * (x[1:] + x[:-1])
    # the piecewise constant pdf converges slowly (n = 41: max 7 %, median 1.2 % of the peak)
    err = np.abs(pdf[:-1] - exact.pdf(xm))[inner[:-1]] / exact.pdf(exact.mean())
    assert err.max() < 0.1 and np.median(err) < 0.02


def test_ddi_rejects_wrong_outputs():
    ddi = DDI(tube_inputs(), 5)
    with pytest.raises(ValueError):
        ddi.compute_pdf(np.ones(24))
    with pytest.raises(TypeError):
        ddi.distribution(np.ones(25) * (1 + 1j))


# ---- SROM ---------------------------------------------------------------------------------------
def test_srom_targets():
    srom = SROM(tube_inputs(), 10)
    k, T = tube_inputs()
    np.testing.assert_allclose(srom.moments[:, 0], [k.moment(j) for j in range(1, 6)])
    np.testing.assert_allclose(srom.correlation, [[k.mean() ** 2 + k.var(), k.mean() * T.mean()],
                                                  [k.mean() * T.mean(), T.mean() ** 2 + T.var()]])
    # zero-mean input: odd moments are 0, the relative error falls back to std**j
    srom0 = SROM([stats.norm(0, 2)], 10)
    assert np.all(np.isfinite(srom0._mom_scale)) and srom0._mom_scale[0, 0] == 2.0


def test_srom_gradient():
    srom = SROM(tube_inputs(), 30)
    y = srom.draw(1)
    p = np.random.default_rng(2).random(30)
    p /= p.sum()
    g = srom.objective(p, y)[1]
    assert check_grad(lambda q: srom.objective(q, y)[0], lambda q: srom.objective(q, y)[1], p) < 1e-5 * np.linalg.norm(g)


def test_srom_optimize_beats_monte_carlo():
    srom = SROM(tube_inputs(), 50)
    srom.generate_samples(rng=0)
    mc = srom.errors(srom.props, srom.samples)
    y, p = srom.optimize(4, rng=0)
    assert y.shape == (50, 2) and p.shape == (50,)
    assert p.sum() == pytest.approx(1.0) and np.all(p >= 0)
    assert srom.err == pytest.approx(srom.run_errors.min())
    opt = srom.errors(p, y)
    assert opt[0] < 0.5 * mc[0] and opt[1] < mc[1]
    # same seed, same model
    np.testing.assert_array_equal(SROM(tube_inputs(), 50).optimize(4, rng=0)[0], y)
    # the input CDFs follow the exact ones
    assert np.max(np.abs(srom.input_cdf() - srom.cdf_target)) < 0.1


def test_srom_output_cdf_sorts_probabilities():
    srom = SROM([stats.norm()], 3)
    x, cdf = srom.output_cdf(np.array([3.0, 1.0, 2.0]), props=np.array([0.5, 0.2, 0.3]))
    np.testing.assert_array_equal(x, [1, 2, 3])
    np.testing.assert_allclose(cdf, [0.2, 0.5, 1.0])
    assert srom.output_moment([3.0, 1.0, 2.0], props=np.array([0.5, 0.2, 0.3])) == pytest.approx(2.3)
