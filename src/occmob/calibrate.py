"""Gradient-based calibration of the model to aggregate unemployment and vacancy rates.

The latent driver is an aggregate demand index a(t) that scales every occupation's
target demand. It follows a random walk in logs. The four structural parameters and
the whole path of a(t) are estimated jointly by maximising the posterior, a nonlinear
least-squares problem solved by Levenberg-Marquardt with Jacobians taken through the
simulator. Uncertainty comes from a Gauss-Newton Laplace approximation at the optimum.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .jaxmodel import Theta, simulate
from .optim import levenberg_marquardt

STEP_WEEKS = 6.75
STEPS_PER_YEAR = 52.0 / STEP_WEEKS


def theta_from_raw(raw):
    """Map four unconstrained numbers to (delta_u, delta_v, gamma_u, gamma_v)."""
    s = jax.nn.sigmoid(raw)
    return Theta(0.1 * s[0], 0.1 * s[1], s[2], s[3])


def raw_from_theta(theta: Theta):
    t = np.array([theta.delta_u / 0.1, theta.delta_v / 0.1, theta.gamma_u, theta.gamma_v])
    return jnp.asarray(np.log(t / (1 - t)))


def aggregate_rates(raw, z, e0, A, n_burn):
    """Simulate with demand index a(t) and return aggregate (u rate, vacancy rate) paths."""
    theta = theta_from_raw(raw)
    log_a = jnp.cumsum(z)
    a = jnp.exp(jnp.concatenate([jnp.full((n_burn,), log_a[0]), log_a]))
    u0 = theta.delta_u * e0
    v0 = theta.delta_v * e0
    demand = a[:, None] * (e0 + u0)[None, :]
    out = simulate(e0, u0, v0, demand, A, theta, tau=3)
    E, U, V = (out[k][n_burn:].sum(axis=1) for k in ("E", "U", "V"))
    return U / (U + E), V / (V + E)


def residuals(params, u_obs, v_obs, e0, A, n_burn, sigma, s_rw):
    """Stacked standardised residuals: data misfit, then the random-walk prior on a(t)."""
    raw, z = params
    u, v = aggregate_rates(raw, z, e0, A, n_burn)
    return jnp.concatenate([(u - u_obs) / sigma, (v - v_obs) / sigma, z[1:] / s_rw])


def fit_aggregate(u_obs, v_obs, e0, A, theta0: Theta = Theta(), n_burn=60, sigma=0.0015, s_rw=0.01,
                  iters=40, tol=5e-4, verbose=True, fix_theta=False):
    """Estimate structural parameters and the demand index from aggregate u and v rates.

    The posterior mode is found by Levenberg-Marquardt with Jacobians taken through the
    simulator. Returns a dict with the estimates, fitted paths, the loss history and
    Laplace standard deviations of the structural parameters. With ``fix_theta=True``
    the structural parameters stay at ``theta0`` and only the demand index is estimated.
    Iterations stop once the relative improvement of the loss falls below ``tol``.
    """
    u_obs, v_obs, e0, A = (jnp.asarray(x) for x in (u_obs, v_obs, e0, A))
    T = u_obs.shape[0]
    raw0 = raw_from_theta(theta0)
    if fix_theta:
        split = lambda f: (raw0, f)
        x0 = jnp.zeros(T)
    else:
        split = lambda f: (f[:4], f[4:])
        x0 = jnp.concatenate([raw0, jnp.zeros(T)])
    res = lambda f: residuals(split(f), u_obs, v_obs, e0, A, n_burn, sigma, s_rw)
    x, hist, J = levenberg_marquardt(res, x0, iters=iters, tol=tol, verbose=verbose)
    raw, z = split(x)
    u_fit, v_fit = aggregate_rates(raw, z, e0, A, n_burn)

    out = {
        "theta": Theta(*[float(v) for v in theta_from_raw(raw)]),
        "raw": np.asarray(raw), "z": np.asarray(z), "a": np.exp(np.cumsum(np.asarray(z))),
        "u_fit": np.asarray(u_fit), "v_fit": np.asarray(v_fit), "loss": hist,
    }
    if not fix_theta:
        # Gauss-Newton Laplace approximation: covariance = (J'J)^-1 at the optimum,
        # then the delta method from raw parameters to the natural scale
        cov = jnp.linalg.inv(J.T @ J + 1e-8 * jnp.eye(J.shape[1]))
        Jn = jax.jacfwd(lambda r: jnp.array(list(theta_from_raw(r))))(raw)
        cov_nat = Jn @ cov[:4, :4] @ Jn.T
        out["theta_sd"] = np.sqrt(np.diag(np.asarray(cov_nat)))
        out["theta_corr"] = np.asarray(cov_nat / jnp.sqrt(jnp.outer(jnp.diag(cov_nat), jnp.diag(cov_nat))))
    return out


def to_model_grid(dates, values, start, n_steps):
    """Linearly interpolate a monthly series onto the model's 6.75-week grid."""
    t_data = (np.asarray(dates, dtype="datetime64[D]") - np.datetime64(start, "D")).astype(float) / 365.25
    t_grid = np.arange(n_steps) / STEPS_PER_YEAR
    return np.interp(t_grid, t_data, np.asarray(values, dtype=float))
