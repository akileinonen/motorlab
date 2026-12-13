"""Gaussian-process regression (from scratch, NumPy/SciPy only).

Model
-----
Observations ``y_i = f(x_i) + eps_i`` with ``eps_i ~ N(0, s_n^2)`` and a GP
prior ``f ~ GP(mu, k)`` with constant mean ``mu`` and an anisotropic ("ARD")
stationary kernel.  With the scaled distance

    r(x, x')^2 = sum_j (x_j - x'_j)^2 / l_j^2

the two kernels are

    Matern-5/2:           k = s_f^2 (1 + sqrt(5) r + 5 r^2 / 3) exp(-sqrt(5) r)
    squared exponential:  k = s_f^2 exp(-r^2 / 2)

The covariance of the data is

    K = s_f^2 (R + delta I) + s_n^2 I,

where ``R`` is the correlation matrix and ``delta`` (``jitter``, 1e-8 by
default) is a nugget *relative to the signal variance* that bounds the
condition number of ``K`` by about ``n / delta`` whatever the hyperparameters.

Hyperparameters
---------------
``theta = [log l_1 .. log l_d, log s_f^2, log s_n^2, mu]`` (in standardised
output units, see below).  The log marginal likelihood is

    L(theta) = -1/2 r^T K^-1 r - sum_i log L_ii - n/2 log(2 pi),   r = y - mu 1,

with ``K = L L^T`` (Cholesky).  With ``alpha = K^-1 r`` and
``W = alpha alpha^T - K^-1`` the gradient is (Rasmussen & Williams 2006, eq. 5.9)

    dL/dtheta_k = 1/2 tr(W dK/dtheta_k),         dL/dmu = 1^T alpha.

For both kernels ``dK/dlog l_j = s_f^2 G o D_j / l_j^2`` where ``D_j`` holds
the squared coordinate differences and

    Matern-5/2:  G = (5/3) (1 + sqrt(5) r) exp(-sqrt(5) r),     SE:  G = exp(-r^2/2),

so with ``M = W o (s_f^2 G)``, ``z = x / l`` the ARD gradient costs O(n^2 d):

    tr(W dK/dlog l_j) = 2 sum_a z_aj^2 (M 1)_a - 2 z_j^T M z_j.

By default the fit maximises the log *posterior* ``L(theta) + log p(theta)``
(MAP) with weak independent Gaussian priors on the entries of ``theta``
(log-normal on length scales and variances).  The priors only matter when the
data do not determine a hyperparameter (few points, inactive variable); they
keep the problem well posed.  The optimiser is multi-start L-BFGS-B with the
analytic gradient inside box bounds.

Prediction
----------
With ``k* = k(X, x*)`` and ``v = L^-1 k*``:

    mean(x*) = mu + k*^T alpha,        var(x*) = s_f^2 - v^T v   (latent f)

and their input gradients (used for acquisition optimisation), with
``dk*_i/dx_j = -s_f^2 G(r_i) (x_j - X_ij) / l_j^2``:

    dmean/dx = (dk*/dx)^T alpha,       dvar/dx = -2 (dk*/dx)^T K^-1 k*.

Outputs are standardised internally (``y -> (y - mean) / std``); every public
method takes and returns values in the original units.  Inputs are expected
to be scaled to a range of order one (the optimisers use the unit cube).
"""
from __future__ import annotations

import contextlib
import ctypes
import sys
from math import log, pi, sqrt

import numpy as np
from scipy.linalg import LinAlgError, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

from .sampling import as_rng

KERNELS = ("matern52", "se")
_SQRT5 = sqrt(5.0)
_BAD = 1e25


# ---------------------------------------------------------------------------
# BLAS threading
# ---------------------------------------------------------------------------
_BLAS_CONTROLS: list | None = None


def _blas_controls() -> list:
    """(get, set) thread-count functions of every OpenBLAS copy loaded in this process."""
    global _BLAS_CONTROLS
    if _BLAS_CONTROLS is not None:
        return _BLAS_CONTROLS
    found = []
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/self/maps") as fh:
                paths = sorted({line.split(None, 5)[5].strip() for line in fh
                                if "openblas" in line.lower() and len(line.split(None, 5)) == 6})
            for path in paths:
                lib = ctypes.CDLL(path)
                for pre in ("", "scipy_"):
                    for suf in ("", "64_", "_64", "64"):
                        get = getattr(lib, f"{pre}openblas_get_num_threads{suf}", None)
                        put = getattr(lib, f"{pre}openblas_set_num_threads{suf}", None)
                        if get is not None and put is not None:
                            get.restype = ctypes.c_int
                            put.argtypes = [ctypes.c_int]
                            put.restype = None
                            found.append((get, put))
                            break
                    else:
                        continue
                    break
    except Exception:          # best effort only: never let this break a computation
        found = []
    _BLAS_CONTROLS = found
    return found


@contextlib.contextmanager
def blas_threads(n: int | None):
    """Temporarily limit OpenBLAS to ``n`` threads (best effort; no-op if it cannot be done).

    The matrices of a GP with a few hundred points are small enough that
    multi-threaded BLAS is *slower* (measured: 2x wall time and 7x CPU time
    with 4 threads on a 60-evaluation 6-D run), because the threads spend
    their time spinning.  Uses ``threadpoolctl`` when it is installed,
    otherwise the ``openblas_set_num_threads`` entry points of the OpenBLAS
    libraries found in ``/proc/self/maps`` (Linux).  Setting the environment
    variable ``OMP_NUM_THREADS=1`` before starting Python has the same effect.
    """
    if n is None:
        yield
        return
    try:
        from threadpoolctl import threadpool_limits
    except Exception:
        threadpool_limits = None
    if threadpool_limits is not None:
        with threadpool_limits(limits=int(n), user_api="blas"):
            yield
        return
    saved = []
    for get, put in _blas_controls():
        try:
            saved.append((put, int(get())))
            put(int(n))
        except Exception:
            pass
    try:
        yield
    finally:
        for put, old in saved:
            try:
                put(old)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------
def _sqdist(A: np.ndarray, B: np.ndarray | None = None) -> np.ndarray:
    """Squared Euclidean distances between the rows of A and B (exact zeros on the diagonal)."""
    if B is None:
        s = np.einsum("ij,ij->i", A, A)
        d2 = s[:, None] + s[None, :] - 2.0 * (A @ A.T)
        np.fill_diagonal(d2, 0.0)
    else:
        d2 = (np.einsum("ij,ij->i", A, A)[:, None] + np.einsum("ij,ij->i", B, B)[None, :]
              - 2.0 * (A @ B.T))
    return np.maximum(d2, 0.0, out=d2)


def _corr(r2: np.ndarray, kind: str, need_g: bool = True):
    """Correlation ``R(r)`` and ``G(r) = -(1/r) dR/dr`` for scaled squared distances ``r2``."""
    if kind == "matern52":
        a = _SQRT5 * np.sqrt(r2)
        e = np.exp(-a)
        R = (1.0 + a + (5.0 / 3.0) * r2) * e
        G = (5.0 / 3.0) * (1.0 + a) * e if need_g else None
        return R, G
    if kind == "se":
        R = np.exp(-0.5 * r2)
        return R, (R if need_g else None)
    raise ValueError(f"kernel must be one of {KERNELS}")


def kernel_matrix(XA, XB=None, lengthscales=1.0, variance: float = 1.0,
                  kind: str = "matern52") -> np.ndarray:
    """Kernel matrix ``k(XA, XB)`` (``XB = XA`` if omitted) for ARD length scales.

    ``lengthscales`` is a scalar or one value per input dimension; ``variance``
    is the signal variance ``s_f^2``.
    """
    XA = np.atleast_2d(np.asarray(XA, dtype=float))
    ell = np.broadcast_to(np.asarray(lengthscales, dtype=float), (XA.shape[1],))
    if np.any(ell <= 0) or variance < 0:
        raise ValueError("length scales must be positive and the variance non-negative")
    ZB = None if XB is None else np.atleast_2d(np.asarray(XB, dtype=float)) / ell
    R, _ = _corr(_sqdist(XA / ell, ZB), kind, need_g=False)
    return variance * R


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------
class GaussianProcess:
    """GP regression with constant mean, ARD kernel and Gaussian noise.

    Parameters
    ----------
    kernel : "matern52" (default) or "se".
    noise : ``None`` to learn the noise variance, or a fixed noise *standard
        deviation* in the units of ``y`` (0 for noise-free interpolation; the
        relative nugget ``jitter`` is always present).
    standardize : subtract the mean of ``y`` and divide by its standard
        deviation before fitting (recommended; hyperparameter priors and
        bounds assume it).
    prior : use the weak hyperparameter priors (MAP).  ``False`` gives plain
        maximum marginal likelihood.
    jitter : nugget relative to the signal variance (see the module docstring).
    n_restarts : number of starting points of the hyperparameter search in
        addition to a warm start from the current hyperparameters (if any).
    maxiter : L-BFGS-B iteration limit per start.
    seed : seed of the random restarts.

    Priors (all Gaussian in the stated variable; ``d`` = input dimension)::

        log l_j   ~ N(log(0.5 sqrt(d)), 1)         bounds [1e-3, 1e3]
        log s_f^2 ~ N(0, 2^2)                      bounds [1e-4, 1e6]
        log s_n^2 ~ N(log 1e-6, 3^2)               bounds [1e-10, 1]   (if learned)
        mu        ~ N(0, 1.5^2)                    bounds [-10, 10]

    in standardised output units.  The length-scale prior is the one that matters in
    practice: without it a variable with a weak effect is assigned a huge length scale from
    few points, the model becomes confidently flat along it and an optimiser never explores
    that variable again (observed on the mixed-integer benchmark).
    """

    def __init__(self, kernel: str = "matern52", noise: float | None = None,
                 standardize: bool = True, prior: bool = True, jitter: float = 1e-8,
                 n_restarts: int = 3, maxiter: int = 80, seed=0):
        if kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {KERNELS}")
        if noise is not None and noise < 0:
            raise ValueError("noise must be non-negative")
        self.kernel = kernel
        self.noise = noise
        self.standardize = standardize
        self.prior = prior
        self.jitter = float(jitter)
        self.n_restarts = int(n_restarts)
        self.maxiter = int(maxiter)
        self._rng = as_rng(seed)
        self.theta: np.ndarray | None = None      # internal (standardised) hyperparameters
        self._X = None
        self.fit_info: dict = {}

    # -- data -------------------------------------------------------------------
    def _set_data(self, X, y) -> None:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float).ravel()
        if X.shape[0] != y.shape[0] or X.shape[0] < 1:
            raise ValueError("X and y must have the same, non-zero number of rows")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))):
            raise ValueError("X and y must be finite")
        self._X = X
        self._n, self._d = X.shape
        self._y_raw = y
        if self.standardize:
            self._ym = float(np.mean(y))
            s = float(np.std(y))
            self._ys = s if s > 0 else 1.0
        else:
            self._ym, self._ys = 0.0, 1.0
        self._y = (y - self._ym) / self._ys

    def _fixed_log_noise(self) -> float | None:
        if self.noise is None:
            return None
        return log(max((self.noise / self._ys) ** 2, 1e-300))

    def _prior_params(self):
        d = self._d
        m = np.concatenate([np.full(d, log(0.5 * sqrt(d))), [0.0, log(1e-6), 0.0]])
        s = np.concatenate([np.full(d, 1.0), [2.0, 3.0, 1.5]])
        return m, s

    def _bounds(self) -> np.ndarray:
        d = self._d
        lo = np.concatenate([np.full(d, log(1e-3)), [log(1e-4), log(1e-10), -10.0]])
        hi = np.concatenate([np.full(d, log(1e3)), [log(1e6), 0.0, 10.0]])
        fixed = self._fixed_log_noise()
        if fixed is not None:
            lo[d + 1] = hi[d + 1] = fixed
        return np.column_stack([lo, hi])

    # -- likelihood -------------------------------------------------------------
    def _factor(self, theta):
        """Cholesky factor of K and the pieces needed by likelihood and prediction."""
        d = self._d
        ell = np.exp(theta[:d])
        sf2, sn2, mu = float(np.exp(theta[d])), float(np.exp(theta[d + 1])), float(theta[d + 2])
        Z = self._X / ell
        R, G = _corr(_sqdist(Z), self.kernel)
        K = sf2 * R
        K[np.diag_indices_from(K)] += sf2 * self.jitter + sn2
        L = cholesky(K, lower=True, check_finite=False)
        return ell, sf2, sn2, mu, Z, R, G, L

    def _objective(self, theta, use_prior: bool):
        """Negative log marginal likelihood (minus log prior) and its gradient."""
        theta = np.asarray(theta, dtype=float)
        n, d = self._n, self._d
        try:
            ell, sf2, sn2, mu, Z, R, G, L = self._factor(theta)
        except (LinAlgError, ValueError, FloatingPointError):
            return _BAD, np.zeros_like(theta)
        res = self._y - mu
        alpha = cho_solve((L, True), res, check_finite=False)
        lml = -0.5 * float(res @ alpha) - float(np.sum(np.log(np.diag(L)))) - 0.5 * n * log(2 * pi)
        Kinv = cho_solve((L, True), np.eye(n), check_finite=False)
        W = np.outer(alpha, alpha) - Kinv
        M = W * G
        M *= sf2
        g = np.empty_like(theta)
        g[:d] = (Z * Z).T @ M.sum(axis=1) - np.einsum("ij,ij->j", Z, M @ Z)
        trW = float(np.trace(W))
        g[d] = 0.5 * sf2 * (float(np.sum(W * R)) + self.jitter * trW)
        g[d + 1] = 0.5 * sn2 * trW
        g[d + 2] = float(np.sum(alpha))
        val = -lml
        g = -g
        if use_prior:
            pm, ps = self._prior_params()
            active = np.ones(len(theta), dtype=bool)
            if self.noise is not None:
                active[d + 1] = False
            t = np.where(active, (theta - pm) / ps, 0.0)
            val += 0.5 * float(t @ t)
            g += t / ps
        if not np.isfinite(val) or not np.all(np.isfinite(g)):
            return _BAD, np.zeros_like(theta)
        return val, g

    def log_marginal_likelihood(self, theta=None, return_grad: bool = False):
        """Log marginal likelihood of the (standardised) data at ``theta``.

        ``theta = [log l_1..log l_d, log s_f^2, log s_n^2, mu]`` in standardised
        output units; defaults to the fitted values.  With ``return_grad`` the
        analytic gradient with respect to ``theta`` is returned as well.
        """
        self._require_data()
        theta = self._require_theta() if theta is None else np.asarray(theta, dtype=float)
        v, g = self._objective(theta, use_prior=False)
        return (-v, -g) if return_grad else -v

    def log_posterior(self, theta=None, return_grad: bool = False):
        """Log marginal likelihood plus log prior density (up to a constant)."""
        self._require_data()
        theta = self._require_theta() if theta is None else np.asarray(theta, dtype=float)
        v, g = self._objective(theta, use_prior=self.prior)
        return (-v, -g) if return_grad else -v

    # -- fitting ----------------------------------------------------------------
    def fit(self, X, y, theta0=None, optimize: bool = True,
            n_restarts: int | None = None) -> "GaussianProcess":
        """Condition on ``(X, y)`` and (re)estimate the hyperparameters.

        Starting points: ``theta0`` or the current hyperparameters (warm
        start), the prior mode, and ``n_restarts - 1`` random draws
        (``n_restarts`` defaults to the constructor value; 0 uses the warm
        start alone when there is one).  With ``optimize=False`` the
        hyperparameters are kept (``theta0``, the current ones, or the prior
        mode) and only the factorisation is redone.
        """
        self._set_data(X, y)
        bounds = self._bounds()
        d = self._d
        pm, _ = self._prior_params()
        default = np.clip(pm, bounds[:, 0], bounds[:, 1])
        warm = None
        if theta0 is not None:
            warm = np.asarray(theta0, dtype=float)
        elif self.theta is not None and len(self.theta) == d + 3:
            warm = self.theta
        if warm is not None:
            if warm.shape != (d + 3,):
                raise ValueError(f"theta must have length {d + 3}")
            warm = np.clip(warm, bounds[:, 0], bounds[:, 1])
        if not optimize or self._n < 2:
            self.theta = default if warm is None else warm
            self.fit_info = {"optimized": False}
            self._finalise()
            return self
        n_restarts = self.n_restarts if n_restarts is None else int(n_restarts)
        starts = [] if warm is None else [warm]
        if warm is None or n_restarts >= 1:
            starts.append(default)
        for _ in range(max(n_restarts - 1, 0)):
            t = default.copy()
            t[:d] += self._rng.normal(0.0, 1.0, d)
            t[d] += self._rng.normal(0.0, 0.5)
            t[d + 1] = self._rng.uniform(log(1e-8), log(1e-2))
            t[d + 2] += self._rng.normal(0.0, 0.3)
            starts.append(np.clip(t, bounds[:, 0], bounds[:, 1]))
        best_v, best_t, n_fev = np.inf, None, 0
        for t0 in starts:
            res = minimize(self._objective, t0, args=(self.prior,), jac=True, method="L-BFGS-B",
                           bounds=bounds, options={"maxiter": self.maxiter})
            n_fev += res.nfev
            if res.fun < best_v:
                best_v, best_t = float(res.fun), np.clip(res.x, bounds[:, 0], bounds[:, 1])
        if best_t is None or best_v >= _BAD:
            best_t = default if warm is None else warm
        self.theta = best_t
        self.fit_info = {"optimized": True, "objective": best_v, "n_starts": len(starts),
                         "n_fev": n_fev}
        self._finalise()
        return self

    def condition(self, X, y) -> "GaussianProcess":
        """Replace the data, keeping the current hyperparameters (no optimisation)."""
        return self.fit(X, y, optimize=False)

    def set_hyperparameters(self, lengthscales, signal_variance: float, noise_variance: float,
                            mean: float = 0.0) -> "GaussianProcess":
        """Set hyperparameters given in the *original* output units (data must be set)."""
        self._require_data()
        ell = np.broadcast_to(np.asarray(lengthscales, dtype=float), (self._d,))
        s2 = self._ys ** 2
        self.theta = np.concatenate([np.log(ell), [log(signal_variance / s2),
                                                   log(max(noise_variance / s2, 1e-300)),
                                                   (mean - self._ym) / self._ys]])
        self._finalise()
        return self

    def _finalise(self) -> None:
        theta = self.theta
        jit0 = self.jitter
        for k in range(8):
            try:
                ell, sf2, sn2, mu, Z, R, G, L = self._factor(theta)
                break
            except LinAlgError:
                self.jitter = max(self.jitter, 1e-10) * 10.0
        else:
            self.jitter = jit0
            raise LinAlgError("covariance matrix is not positive definite")
        self._jitter_used = self.jitter
        self.jitter = jit0
        self._ell, self._sf2, self._sn2, self._mu, self._L = ell, sf2, sn2, mu, L
        self._Z = Z
        self._alpha = cho_solve((L, True), self._y - mu, check_finite=False)

    def _require_data(self):
        if self._X is None:
            raise RuntimeError("the model has no data; call fit() first")

    def _require_theta(self):
        if self.theta is None:
            raise RuntimeError("the model has no hyperparameters; call fit() first")
        return self.theta

    # -- hyperparameters in original units -------------------------------------
    @property
    def lengthscales(self) -> np.ndarray:
        self._require_theta()
        return self._ell.copy()

    @property
    def signal_variance(self) -> float:
        self._require_theta()
        return self._sf2 * self._ys ** 2

    @property
    def noise_variance(self) -> float:
        self._require_theta()
        return self._sn2 * self._ys ** 2

    @property
    def mean(self) -> float:
        self._require_theta()
        return self._ym + self._ys * self._mu

    @property
    def n(self) -> int:
        return 0 if self._X is None else self._n

    def hyperparameters(self) -> dict:
        return {"kernel": self.kernel, "lengthscales": self.lengthscales.tolist(),
                "signal_variance": self.signal_variance, "noise_variance": self.noise_variance,
                "mean": self.mean}

    # -- prediction -------------------------------------------------------------
    def _cross(self, Xs, need_g: bool):
        Xs = np.atleast_2d(np.asarray(Xs, dtype=float))
        if Xs.shape[1] != self._d:
            raise ValueError(f"expected points with {self._d} coordinates")
        Zs = Xs / self._ell
        R, G = _corr(_sqdist(Zs, self._Z), self.kernel, need_g=need_g)
        return Zs, R, G

    def predict(self, Xs, return_var: bool = True, include_noise: bool = False):
        """Posterior mean (and variance) at the rows of ``Xs``.

        The variance is that of the latent function; ``include_noise`` adds the
        noise variance (predictive variance of a new observation).
        """
        self._require_theta()
        _, R, _ = self._cross(Xs, need_g=False)
        Ks = self._sf2 * R                                   # (m, n)
        mean = self._ym + self._ys * (self._mu + Ks @ self._alpha)
        if not return_var:
            return mean
        V = solve_triangular(self._L, Ks.T, lower=True, check_finite=False)
        var = self._sf2 - np.einsum("ij,ij->j", V, V)
        if include_noise:
            var = var + self._sn2
        return mean, np.maximum(var, 0.0) * self._ys ** 2

    def predict_grad(self, Xs):
        """Posterior mean, latent variance and their gradients w.r.t. the input.

        Returns ``mean (m,), var (m,), dmean (m, d), dvar (m, d)``.
        """
        self._require_theta()
        Zs, R, G = self._cross(Xs, need_g=True)
        Ks = self._sf2 * R
        mean = self._ym + self._ys * (self._mu + Ks @ self._alpha)
        # two triangular solves; an explicit K^-1 is measurably less accurate when K is
        # ill conditioned (near-polynomial data, long length scales)
        B = cho_solve((self._L, True), Ks.T, check_finite=False).T      # (m, n) = k*^T K^-1
        var = self._sf2 - np.einsum("ij,ij->i", Ks, B)
        C = -self._sf2 * G                                              # dk/dx_j = C * dz_j / l_j
        # sum_i c_i (z_j - Z_ij) = z_j sum_i c_i - (c @ Z)_j
        Ca = C * self._alpha
        dmean = (Zs * Ca.sum(axis=1)[:, None] - Ca @ self._Z) / self._ell
        Cb = C * B
        dvar = -2.0 * (Zs * Cb.sum(axis=1)[:, None] - Cb @ self._Z) / self._ell
        s = self._ys
        return mean, np.maximum(var, 0.0) * s * s, dmean * s, dvar * s * s
