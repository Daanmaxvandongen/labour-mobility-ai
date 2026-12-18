"""Exposure-proportional demand shocks from an observed starting point.

Target demand of occupation i at step t is

    d_i(t) = a(t) * share_i(t),   share_i(t) proportional to  d_i(0) * exp(g_i * years) * (1 - kappa * x_i * ramp(t))

``a(t)`` is the aggregate demand index, ``g_i`` a pre-period trend, ``x_i`` the exposure
score and ``kappa`` the share of a fully exposed occupation's labour demand removed once
the ramp reaches one. Two closures are offered:

* reallocation (default): total demand is unchanged, so demand moves to less exposed occupations;
* displacement: the removed demand is not replaced anywhere.

Anything in between is available through ``replaced``, the share of the removed demand that
reappears in other occupations (1 = reallocation, 0 = displacement). Both spread the replaced
demand in proportion to occupation size. ``destination`` and ``added`` put demand back in
particular occupations instead.

The simulation starts from a rest point of the model that reproduces observed employment
and unemployment in every occupation (:func:`rest_point`). Without it the model would
spend the first years moving each occupation's unemployment towards a common rate, and
those transients would be confounded with the shock.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .calibrate import STEPS_PER_YEAR
from .jaxmodel import Theta, simulate
from .optim import levenberg_marquardt


def _flows(v, u, A):
    """Hires into each occupation and exits from unemployment out of each occupation."""
    w = u / (A @ v)
    applications = A.T @ w
    p_match = (1.0 - jnp.exp(-applications)) / applications
    return v * applications * p_match, w * (A @ (v * p_match))


def job_finding_rate(u, v, A):
    """Share of the unemployed of each occupation who find a job within one step, given vacancies ``v``.

    The model has no exit from the labour force, so this is the whole outflow from
    unemployment. ``u`` and ``v`` may be one state or arrays of shape (T, n).
    """
    u, v = jnp.asarray(u), jnp.asarray(v)
    if u.ndim == 2:
        return jnp.stack([_flows(v[t], u[t], A)[1] / u[t] for t in range(u.shape[0])])
    return _flows(v, u, A)[1] / u


def rest_point(e, u, A, theta, iters=100):
    """Make observed employment ``e`` and unemployment ``u`` a rest point of the model.

    In the published model every occupation has the same spontaneous separation and
    vacancy rates, so unemployment rates converge across occupations. In the data they
    differ persistently. This function finds, for each occupation, a turnover multiplier
    ``m_i`` on both spontaneous rates, a stock of vacancies ``v_i`` and a level of target
    demand ``d_i`` such that the observed state does not move:

    * hires into each occupation equal exits from unemployment out of it (this pins the
      relative vacancies);
    * separations ``delta_u * m_i * e_i`` equal those exits (this pins ``m_i``); the scale of
      vacancies is set so that aggregate separations equal ``delta_u`` times employment,
      which keeps average turnover at its calibrated value;
    * vacancy openings equal hires (this pins ``d_i``).

    Returns a dict with ``v``, ``m``, ``d`` and the largest remaining imbalance.
    """
    e, u, A = (jnp.asarray(z) for z in (e, u, A))
    delta_u, delta_v, _, gamma_v = (theta[k] for k in range(4))
    n = e.shape[0]

    def resid(log_v):
        hired, exited = _flows(jnp.exp(log_v), u, A)
        scale = jnp.log(exited.sum() / (delta_u * e.sum()))
        return jnp.concatenate([jnp.log(hired) - jnp.log(exited), jnp.sqrt(n) * scale[None]])

    log_v, _, _ = levenberg_marquardt(resid, jnp.log(0.05 * e), iters=iters, tol=1e-14)
    v = jnp.exp(log_v)
    hired, exited = _flows(v, u, A)
    m = exited / (delta_u * e)
    d = e + v + (delta_u - delta_v) * m * e / ((1.0 - delta_v * m) * gamma_v)
    return {"v": np.asarray(v), "m": np.asarray(m), "d": np.asarray(d), "imbalance": float(jnp.max(jnp.abs(hired / exited - 1.0)))}


def demand_path(a, d_base, g, x, kappa, ramp, displacement=False, replaced=None, destination=None, added=0.0):
    """Target-demand array of shape (T, n).

    ``replaced`` is the share of the removed demand that reappears in the other occupations,
    in proportion to their demand. If it is given it overrides ``displacement``.

    ``destination`` and ``added`` describe demand that reappears in particular occupations.
    ``destination`` is an intensity per unit of occupation size (all ones: in proportion to
    size) and ``added`` the amount, in the units of ``kappa``: with ``added = kappa`` all the
    demand that the shock removes comes back, distributed by ``destination``. The closure
    then applies to what is left: under displacement the rest is lost, under reallocation
    total demand is kept.
    """
    years = jnp.arange(a.shape[0]) / STEPS_PER_YEAR
    trend = d_base[None, :] * jnp.exp(g[None, :] * years[:, None])
    trend = trend * (d_base.sum() / trend.sum(axis=1, keepdims=True))
    shocked = trend * (1.0 - kappa * x[None, :] * ramp[:, None])
    if destination is not None:
        weights = trend * destination[None, :]
        weights = weights / weights.sum(axis=1, keepdims=True)
        removed_per_unit = (trend * x[None, :]).sum(axis=1, keepdims=True) * ramp[:, None]   # demand that kappa = 1 removes
        shocked = shocked + added * removed_per_unit * weights
    realloc = shocked * (trend.sum(axis=1, keepdims=True) / shocked.sum(axis=1, keepdims=True))
    if replaced is None:
        return a[:, None] * jnp.where(displacement, shocked, realloc)
    return a[:, None] * (shocked + replaced * (realloc - shocked))


def run(cfg, kappa, a=None, displacement=False, trend_scale=1.0, replaced=None, destination=None, added=0.0):
    """Simulate from the initial state in ``cfg``.

    ``cfg`` is a dict of arrays: ``a`` (demand index), ``d_base`` (initial target demand),
    ``g`` (trends), ``x`` (exposure), ``ramp``, the initial state ``e_init``, ``u_init``,
    ``v_init``, the network ``A``, the four structural parameters ``theta`` and,
    optionally, ``turnover`` (occupation multipliers on the two spontaneous rates, see
    :func:`rest_point`). ``trend_scale`` multiplies the pre-period trends (1 = trends
    persist in full, 0 = no trends). ``displacement``, ``replaced``, ``destination`` and
    ``added`` choose the closure (see :func:`demand_path`).
    """
    a = cfg["a"] if a is None else a
    m = cfg.get("turnover", 1.0)
    theta = Theta(cfg["theta"][0] * m, cfg["theta"][1] * m, cfg["theta"][2], cfg["theta"][3])
    D = demand_path(a, cfg["d_base"], trend_scale * cfg["g"], cfg["x"], kappa, cfg["ramp"], displacement, replaced, destination, added)
    return simulate(cfg["e_init"], cfg["u_init"], cfg["v_init"], D, cfg["A"], theta, tau=3)


def fit_index(cfg, u_obs, v_obs=None, kappa=0.0, displacement=False, sigma_u=0.0015, sigma_v=0.0015, s_rw=0.01, iters=40):
    """Demand index a(t) that makes the model track the aggregate unemployment rate, given kappa.

    The index is a random walk in logs that starts at one. If ``v_obs`` is given the job
    openings rate is targeted as well. Returns the index, the model's unemployment and
    vacancy rates, and the final loss.
    """
    u_obs = jnp.asarray(u_obs)
    v_target = None if v_obs is None else jnp.asarray(v_obs)

    def resid(z):
        out = run(cfg, kappa, a=jnp.exp(jnp.cumsum(z)), displacement=displacement)
        E, U, V = (out[k].sum(axis=1) for k in ("E", "U", "V"))
        parts = [(U / (U + E) - u_obs)[1:] / sigma_u, z / s_rw]
        if v_target is not None:
            parts.append((V / (V + E) - v_target)[1:] / sigma_v)
        return jnp.concatenate(parts)

    z, hist, _ = levenberg_marquardt(resid, jnp.zeros(u_obs.shape[0]), iters=iters)
    a = jnp.exp(jnp.cumsum(z))
    out = run(cfg, kappa, a=a, displacement=displacement)
    E, U, V = (np.asarray(out[k].sum(axis=1)) for k in ("E", "U", "V"))
    return np.asarray(a), U / (U + E), V / (V + E), float(hist[-1])


def log_change(cfg, kappa, mask, a=None, displacement=False, trend_scale=1.0, replaced=None, destination=None, added=0.0):
    """Model log change in employment between the initial state and the masked steps' mean."""
    E = run(cfg, kappa, a=a, displacement=displacement, trend_scale=trend_scale, replaced=replaced, destination=destination, added=added)["E"]
    e_bar = (mask[:, None] * E).sum(axis=0) / mask.sum()
    return jnp.log(e_bar / cfg["e_init"])


def shrink_trends(slopes, ses, weights):
    """Empirical-Bayes shrinkage of noisy occupation trends towards zero, then weighted demeaning."""
    slopes, ses, weights = (np.asarray(v, dtype=float) for v in (slopes, ses, weights))
    tau2 = max(0.0, np.average((slopes - np.average(slopes, weights=weights)) ** 2, weights=weights) - np.average(ses ** 2, weights=weights))
    g = slopes * tau2 / (tau2 + ses ** 2)
    return g - np.average(g, weights=weights), tau2
