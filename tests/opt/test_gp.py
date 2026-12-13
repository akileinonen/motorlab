"""Gaussian-process regression: kernel formulas, likelihood gradients, closed forms, calibration."""
import math

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from motorlab.opt.gp import GaussianProcess, _blas_controls, blas_threads, kernel_matrix


def _smooth(X):
    X = np.atleast_2d(X)
    return np.sin(3.0 * X[:, 0]) + np.cos(2.0 * X[:, 1]) * (0.5 + X[:, 2]) + 0.5 * X[:, 0] * X[:, 2]


def _theta(d, rng):
    """Random hyperparameters [log l, log sf2, log sn2, mu] of moderate size."""
    return np.concatenate([rng.normal(-0.5, 0.5, d), [rng.normal(0.0, 0.5)],
                           [rng.uniform(math.log(1e-4), math.log(1e-1))], [rng.normal(0, 0.3)]])


# ---------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------
def test_matern52_formula_at_known_points():
    # r = 0, 1, 2 with unit length scale and unit variance
    K = kernel_matrix([[0.0], [1.0], [2.0]])
    s5 = math.sqrt(5.0)
    k1 = (1 + s5 + 5.0 / 3.0) * math.exp(-s5)                 # 0.5239941...
    k2 = (1 + 2 * s5 + 20.0 / 3.0) * math.exp(-2 * s5)        # 0.1386602...
    assert k1 == pytest.approx(0.523994108, abs=1e-8)
    assert k2 == pytest.approx(0.138660219, abs=1e-8)
    assert np.allclose(K, [[1, k1, k2], [k1, 1, k1], [k2, k1, 1]], atol=1e-14)


def test_kernel_ard_scaling_variance_and_se():
    # ARD: r^2 = (dx/l1)^2 + (dy/l2)^2;  dx = 0.6, l1 = 0.3; dy = 2, l2 = 4  ->  r^2 = 4.25
    a, b = np.array([[0.1, 1.0]]), np.array([[0.7, 3.0]])
    r = math.sqrt(4.25)
    s5 = math.sqrt(5.0)
    want = 2.5 * (1 + s5 * r + 5 * r * r / 3) * math.exp(-s5 * r)
    assert kernel_matrix(a, b, [0.3, 4.0], 2.5)[0, 0] == pytest.approx(want, rel=1e-12)
    assert kernel_matrix(a, b, [0.3, 4.0], 2.5, "se")[0, 0] == pytest.approx(
        2.5 * math.exp(-0.5 * 4.25), rel=1e-12)
    # a scalar length scale is isotropic
    assert kernel_matrix(a, b, 0.5)[0, 0] == pytest.approx(kernel_matrix(a, b, [0.5, 0.5])[0, 0])
    with pytest.raises(ValueError):
        kernel_matrix(a, b, kind="cubic")
    with pytest.raises(ValueError):
        kernel_matrix(a, b, lengthscales=[1.0, -1.0])


@pytest.mark.parametrize("kind", ["matern52", "se"])
def test_kernel_matrix_is_symmetric_positive_definite(kind):
    rng = np.random.default_rng(0)
    X = rng.random((60, 4))
    K = kernel_matrix(X, lengthscales=[0.2, 0.3, 0.5, 0.25], variance=1.7, kind=kind)
    assert np.array_equal(K, K.T)
    assert np.allclose(np.diag(K), 1.7)
    assert np.all(np.abs(K) <= 1.7 + 1e-12)
    eig = np.linalg.eigvalsh(K)
    assert eig.min() > 1e-8
    # the cross-kernel agrees with the square one
    assert np.allclose(kernel_matrix(X, X, [0.2, 0.3, 0.5, 0.25], 1.7, kind), K, atol=1e-12)


# ---------------------------------------------------------------------------
# marginal likelihood
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["matern52", "se"])
def test_log_marginal_likelihood_matches_multivariate_normal(kind):
    rng = np.random.default_rng(1)
    X, y = rng.random((15, 3)), rng.normal(size=15)
    gp = GaussianProcess(kernel=kind, standardize=False, jitter=0.0).fit(X, y, optimize=False)
    th = _theta(3, rng)
    K = kernel_matrix(X, lengthscales=np.exp(th[:3]), variance=math.exp(th[3]), kind=kind)
    K += math.exp(th[4]) * np.eye(15)
    want = multivariate_normal(mean=np.full(15, th[5]), cov=K).logpdf(y)
    assert gp.log_marginal_likelihood(th) == pytest.approx(want, rel=1e-10)


@pytest.mark.parametrize("kind", ["matern52", "se"])
@pytest.mark.parametrize("prior", [False, True])
def test_likelihood_gradient_matches_central_differences(kind, prior):
    rng = np.random.default_rng(2)
    X = rng.random((25, 4))
    y = _smooth(X) + 0.05 * rng.normal(size=25)
    gp = GaussianProcess(kernel=kind, prior=prior).fit(X, y, optimize=False)
    fun = gp.log_posterior if prior else gp.log_marginal_likelihood
    for _ in range(3):
        th = _theta(4, rng)
        val, grad = fun(th, return_grad=True)
        assert val == pytest.approx(fun(th))
        h = 1e-5
        num = np.array([(fun(th + h * e) - fun(th - h * e)) / (2 * h) for e in np.eye(len(th))])
        assert np.allclose(grad, num, rtol=2e-6, atol=2e-6), (grad, num)
    if prior:   # the prior actually contributes
        assert gp.log_posterior(th) < gp.log_marginal_likelihood(th)


def test_fit_reaches_a_stationary_point_and_beats_its_starting_point():
    rng = np.random.default_rng(3)
    X = rng.random((40, 3))
    y = _smooth(X)
    gp = GaussianProcess(prior=True, seed=0).fit(X, y, optimize=False)
    before = gp.log_posterior()
    gp.fit(X, y)
    val, grad = gp.log_posterior(return_grad=True)
    assert val > before + 10.0
    # interior coordinates of the optimum have (numerically) zero gradient
    lo = np.concatenate([np.full(3, math.log(1e-3)), [math.log(1e-4), math.log(1e-10), -10]])
    interior = gp.theta > lo + 1e-6
    assert np.all(np.abs(grad[interior]) < 1e-2 * max(1.0, abs(val)))
    assert gp.fit_info["optimized"] and gp.fit_info["n_starts"] >= 3


# ---------------------------------------------------------------------------
# posterior
# ---------------------------------------------------------------------------
def test_posterior_equals_hand_computed_two_point_closed_form():
    """n = 2, 1-D, fixed hyperparameters: invert the 2x2 covariance by hand."""
    l, sf2, sn2, mu = 0.7, 1.3, 0.05, 0.4
    x1, x2, y1, y2 = 0.0, 1.0, 1.0, -0.5
    gp = GaussianProcess(standardize=False, jitter=0.0).fit([[x1], [x2]], [y1, y2], optimize=False)
    gp.set_hyperparameters(l, sf2, sn2, mu)

    def k(a, b):
        r = abs(a - b) / l
        return sf2 * (1 + math.sqrt(5) * r + 5 * r * r / 3) * math.exp(-math.sqrt(5) * r)

    a, b = sf2 + sn2, k(x1, x2)                      # K = [[a, b], [b, a]]
    det = a * a - b * b
    for xs in (-0.3, 0.25, 0.5, 1.0, 2.2):
        k1, k2 = k(xs, x1), k(xs, x2)
        r1, r2 = y1 - mu, y2 - mu
        mean = mu + (k1 * (a * r1 - b * r2) + k2 * (a * r2 - b * r1)) / det
        var = sf2 - (a * k1 * k1 - 2 * b * k1 * k2 + a * k2 * k2) / det
        m, v = gp.predict([[xs]])
        assert m[0] == pytest.approx(mean, rel=1e-12)
        assert v[0] == pytest.approx(var, rel=1e-10)
        _, vn = gp.predict([[xs]], include_noise=True)
        assert vn[0] == pytest.approx(var + sn2, rel=1e-10)
    assert gp.hyperparameters() == pytest.approx(
        {"kernel": "matern52", "lengthscales": [l], "signal_variance": sf2,
         "noise_variance": sn2, "mean": mu})


@pytest.mark.parametrize("kind", ["matern52", "se"])
def test_noise_free_interpolation_and_reversion_to_the_prior(kind):
    rng = np.random.default_rng(4)
    X = rng.random((30, 3))
    y = 50.0 + 20.0 * _smooth(X)
    gp = GaussianProcess(kernel=kind, noise=0.0, seed=1).fit(X, y)
    m, v = gp.predict(X)
    spread = np.std(y)
    # the relative nugget (1e-8 of the signal variance) limits exactness; the SE kernel is
    # far worse conditioned, hence the looser bound
    assert np.max(np.abs(m - y)) < (1e-5 if kind == "matern52" else 2e-4) * spread
    assert np.max(v) < 1e-6 * gp.signal_variance
    assert np.min(v) >= 0.0
    # far from the data: prior mean and prior variance
    far = np.array([[60.0, -40.0, 80.0], [-1e3, 1e3, 0.5]])
    mf, vf = gp.predict(far)
    assert np.allclose(mf, gp.mean, rtol=0, atol=1e-9 * spread)
    assert np.allclose(vf, gp.signal_variance, rtol=1e-9)
    # between the data the variance is strictly between 0 and the prior variance
    _, vm = gp.predict(rng.random((200, 3)))
    assert np.all(vm > 0) and np.all(vm < gp.signal_variance)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_predictive_calibration_on_draws_from_the_model(seed):
    """Data drawn from a Matern-5/2 GP with known hyperparameters: standardised held-out
    residuals must be ~N(0, 1) and the length scales recovered.  Measured over seeds 0-5:
    std(z) 0.87-1.12, 95 % coverage 0.90-0.98."""
    rng = np.random.default_rng(seed)
    n, ell = 80, np.array([0.3, 0.5, 0.8])
    X = rng.random((n + 400, 3))
    K = kernel_matrix(X, lengthscales=ell, variance=4.0) + 1e-10 * np.eye(n + 400)
    y = 10.0 + np.linalg.cholesky(K) @ rng.normal(size=n + 400)
    gp = GaussianProcess(seed=0).fit(X[:n], y[:n])
    m, v = gp.predict(X[n:], include_noise=True)
    z = (y[n:] - m) / np.sqrt(v)
    assert 0.8 < np.std(z) < 1.25
    assert abs(np.mean(z)) < 0.3
    assert 0.88 < np.mean(np.abs(z) < 1.96) < 0.995
    assert math.sqrt(np.mean((m - y[n:]) ** 2)) < 0.3 * np.std(y[n:])
    assert np.all(gp.lengthscales > ell / 1.5) and np.all(gp.lengthscales < ell * 1.5)
    assert 1.5 < gp.signal_variance < 8.0
    assert gp.noise_variance < 1e-3


def test_accuracy_and_no_overconfidence_on_a_smooth_function():
    """Analytic 3-D function, 60 points: RMSE two orders below the mean predictor.  The
    Matern-5/2 prior is rougher than an analytic function, so the error bars are
    conservative (measured std of standardised residuals 0.38) - never overconfident."""
    rng = np.random.default_rng(5)
    Xtr, Xte = rng.random((60, 3)), rng.random((400, 3))
    ytr, yte = _smooth(Xtr), _smooth(Xte)
    gp = GaussianProcess(seed=0).fit(Xtr, ytr)
    m, v = gp.predict(Xte, include_noise=True)
    rmse = math.sqrt(np.mean((m - yte) ** 2))
    rmse_mean = math.sqrt(np.mean((np.mean(ytr) - yte) ** 2))
    assert rmse < 0.03 * rmse_mean
    z = (yte - m) / np.sqrt(v)
    assert 0.2 < np.std(z) < 1.3
    assert abs(np.mean(z)) < 0.3
    assert np.mean(np.abs(z) < 1.96) > 0.93
    assert np.mean(np.abs(z) < 4.0) > 0.995


def test_noisy_data_noise_level_is_recovered_and_predictions_calibrated():
    rng = np.random.default_rng(6)
    sigma = 0.1
    Xtr, Xte = rng.random((120, 3)), rng.random((400, 3))
    ytr = _smooth(Xtr) + sigma * rng.normal(size=120)
    yte_clean = _smooth(Xte)
    yte = yte_clean + sigma * rng.normal(size=400)
    gp = GaussianProcess(seed=0).fit(Xtr, ytr)
    assert 0.7 * sigma < math.sqrt(gp.noise_variance) < 1.4 * sigma
    m, v = gp.predict(Xte, include_noise=True)
    z = (yte - m) / np.sqrt(v)
    assert 0.8 < np.std(z) < 1.25
    # the latent function is recovered better than the noise level
    assert math.sqrt(np.mean((m - yte_clean) ** 2)) < 0.6 * sigma
    # the latent variance excludes the noise
    _, v_lat = gp.predict(Xte)
    assert np.allclose(v - v_lat, gp.noise_variance)


def test_fixed_noise_is_respected():
    rng = np.random.default_rng(7)
    X = rng.random((20, 2))
    y = 3.0 * np.sin(4 * X[:, 0]) + X[:, 1]
    gp = GaussianProcess(noise=0.25, seed=0).fit(X, y)
    assert gp.noise_variance == pytest.approx(0.0625, rel=1e-12)
    with pytest.raises(ValueError):
        GaussianProcess(noise=-1.0)


@pytest.mark.parametrize("kind", ["matern52", "se"])
def test_input_gradients_of_mean_and_variance(kind):
    rng = np.random.default_rng(8)
    X = rng.random((30, 4))
    y = 5.0 + 3.0 * _smooth(X) + 0.01 * rng.normal(size=30)
    gp = GaussianProcess(kernel=kind, seed=0).fit(X, y)
    P = rng.random((6, 4))
    m, v, dm, dv = gp.predict_grad(P)
    m0, v0 = gp.predict(P)
    assert np.allclose(m, m0, rtol=1e-12) and np.allclose(v, v0, rtol=1e-7, atol=1e-12)
    h = 1e-6
    for j in range(4):
        e = np.zeros(4)
        e[j] = h
        mp, vp = gp.predict(P + e)
        mm, vm = gp.predict(P - e)
        assert np.allclose(dm[:, j], (mp - mm) / (2 * h), rtol=1e-5, atol=1e-6)
        assert np.allclose(dv[:, j], (vp - vm) / (2 * h), rtol=1e-4, atol=1e-6)
    # at a training point of a (nearly) interpolating model the variance has a minimum
    _, v_at, _, dv_at = gp.predict_grad(X[:1])
    assert v_at[0] < 1e-2 * gp.signal_variance
    assert np.all(np.abs(dv_at) < 1e-2 * gp.signal_variance)


def test_ard_identifies_the_irrelevant_variable():
    rng = np.random.default_rng(9)
    X = rng.random((50, 3))
    y = np.sin(6.0 * X[:, 0]) + 0.3 * X[:, 2]          # x2 has no effect at all
    gp = GaussianProcess(seed=0).fit(X, y)
    l = gp.lengthscales
    assert l[1] > 5.0 * l[0]
    assert l[2] > 2.0 * l[0]


def test_predictions_are_equivariant_under_affine_output_maps():
    rng = np.random.default_rng(10)
    X, P = rng.random((25, 2)), rng.random((40, 2))
    y = np.sin(5 * X[:, 0]) * np.cos(3 * X[:, 1])
    a, b = 1.0e4, -3.0e6
    g1 = GaussianProcess(seed=3).fit(X, y)
    g2 = GaussianProcess(seed=3).fit(X, a * y + b)
    m1, v1 = g1.predict(P)
    m2, v2 = g2.predict(P)
    assert np.allclose(m2, a * m1 + b, rtol=1e-6, atol=1e-6 * a)
    assert np.allclose(v2, a * a * v1, rtol=1e-4, atol=1e-10 * a * a)
    assert np.allclose(g1.lengthscales, g2.lengthscales, rtol=1e-4)


def test_condition_keeps_hyperparameters_and_fit_is_deterministic():
    rng = np.random.default_rng(11)
    X = rng.random((30, 3))
    y = _smooth(X)
    g1 = GaussianProcess(seed=5).fit(X[:20], y[:20])
    g2 = GaussianProcess(seed=5).fit(X[:20], y[:20])
    assert np.array_equal(g1.theta, g2.theta)
    theta = g1.theta.copy()
    _, v_before = g1.predict(X[20:])
    g1.condition(X, y)
    assert np.array_equal(g1.theta, theta) and g1.n == 30
    m, v_after = g1.predict(X[20:])
    assert np.all(v_after < v_before)                  # more data, less uncertainty
    assert np.allclose(m, y[20:], atol=1e-3)


def test_degenerate_inputs():
    gp = GaussianProcess()
    with pytest.raises(RuntimeError):
        gp.predict([[0.0]])
    with pytest.raises(ValueError):
        gp.fit([[0.0], [1.0]], [1.0])
    with pytest.raises(ValueError):
        gp.fit([[0.0], [1.0]], [1.0, np.inf])
    with pytest.raises(ValueError):
        GaussianProcess(kernel="rbf")
    # constant data and a single point are handled (no division by a zero spread)
    gp.fit([[0.1], [0.5], [0.9]], [2.0, 2.0, 2.0])
    m, v = gp.predict([[0.3]])
    assert m[0] == pytest.approx(2.0, abs=1e-6) and np.isfinite(v[0])
    gp1 = GaussianProcess().fit([[0.2, 0.3]], [7.0])
    m, v = gp1.predict([[0.2, 0.3], [0.9, 0.9]])
    assert m[0] == pytest.approx(7.0, abs=1e-6) and v[1] > v[0]
    with pytest.raises(ValueError):
        gp1.predict([[0.1, 0.2, 0.3]])
    # duplicated rows do not break the factorisation
    X = np.array([[0.2], [0.2], [0.7], [0.7], [0.4]])
    gpd = GaussianProcess(noise=0.0).fit(X, [1.0, 1.0, 2.0, 2.0, 1.2])
    assert np.allclose(gpd.predict(X, return_var=False), [1.0, 1.0, 2.0, 2.0, 1.2], atol=1e-4)


def test_blas_thread_limit_is_temporary_and_harmless():
    controls = _blas_controls()
    before = [get() for get, _ in controls]
    A = np.random.default_rng(0).random((50, 50))
    want = A @ A.T
    with blas_threads(1):
        assert all(get() == 1 for get, _ in controls)
        assert np.allclose(A @ A.T, want)
    assert [get() for get, _ in controls] == before
    with pytest.raises(RuntimeError):
        with blas_threads(1):
            raise RuntimeError("restored even on error")
    assert [get() for get, _ in controls] == before
    with blas_threads(None):                       # explicit no-op
        assert [get() for get, _ in controls] == before
