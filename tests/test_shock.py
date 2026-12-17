"""Tests of the exposure shock, the fitting routines and the inference code on small synthetic economies."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("optax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from occmob import aishock, inference  # noqa: E402
from occmob.jaxmodel import Theta  # noqa: E402
from occmob.optim import levenberg_marquardt  # noqa: E402


def small_cfg(n=8, T=14, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n)) + 3 * np.eye(n)
    A /= A.sum(axis=1, keepdims=True)
    e = rng.uniform(1, 5, n)
    return dict(a=1.05 * jnp.ones(T), d_base=jnp.asarray(e), g=jnp.asarray(rng.normal(0, 0.01, n)), x=jnp.asarray(rng.uniform(0, 1, n)),
                ramp=jnp.linspace(0.0, 1.0, T), e_init=jnp.asarray(e), u_init=jnp.asarray(0.04 * e), v_init=jnp.asarray(0.05 * e),
                A=jnp.asarray(A), theta=jnp.asarray([float(v) for v in Theta()]))


def last_steps(T, k=3):
    return jnp.asarray((np.arange(T) >= T - k).astype(float))


def test_reallocation_keeps_total_demand_and_displacement_lowers_it():
    c = small_cfg()
    args = (c["a"], c["d_base"], c["g"], c["x"])
    D0 = aishock.demand_path(*args, 0.0, c["ramp"])
    D1 = aishock.demand_path(*args, 0.3, c["ramp"])
    D2 = aishock.demand_path(*args, 0.3, c["ramp"], displacement=True)
    np.testing.assert_allclose(D1.sum(axis=1), D0.sum(axis=1), rtol=1e-12)
    removed = 1 - D2.sum(axis=1) / D0.sum(axis=1)
    expected = 0.3 * c["ramp"] * (D0 * c["x"][None, :]).sum(axis=1) / D0.sum(axis=1)
    np.testing.assert_allclose(removed, expected, rtol=1e-10, atol=1e-14)


def test_shock_moves_employment_away_from_exposed_occupations():
    c = small_cfg()
    mask = last_steps(14)
    diff = np.asarray(aishock.log_change(c, 0.3, mask) - aishock.log_change(c, 0.0, mask))
    assert np.corrcoef(diff, np.asarray(c["x"]))[0, 1] < -0.9


def test_trend_scale_zero_switches_trends_off():
    c = small_cfg()
    c0 = dict(c, g=jnp.zeros_like(c["g"]))
    mask = last_steps(14)
    np.testing.assert_allclose(aishock.log_change(c, 0.1, mask, trend_scale=0.0), aishock.log_change(c0, 0.1, mask), rtol=1e-12)


def test_levenberg_marquardt_solves_a_linear_problem():
    rng = np.random.default_rng(1)
    M, b = rng.normal(size=(20, 5)), rng.normal(size=20)
    x, hist, J = levenberg_marquardt(lambda z: jnp.asarray(M) @ z - jnp.asarray(b), jnp.zeros(5), tol=1e-14)
    np.testing.assert_allclose(x, np.linalg.lstsq(M, b, rcond=None)[0], atol=1e-6)
    assert hist[-1] <= hist[0]


def test_fit_index_recovers_a_known_unemployment_path():
    c = small_cfg(T=16)
    c["d_base"] = 1.05 * c["d_base"]
    a_true = jnp.asarray(np.exp(np.cumsum(np.r_[0.0, 0.004 * np.sin(np.arange(15))])))
    out = aishock.run(c, 0.0, a=a_true)
    E, U, V = (np.asarray(out[k].sum(axis=1)) for k in ("E", "U", "V"))
    a_hat, u_fit, v_fit, _ = aishock.fit_index(c, U / (U + E), V / (V + E))
    assert np.max(np.abs(u_fit - U / (U + E))) < 5e-4


def test_rest_point_does_not_move():
    c = small_cfg(n=10, T=20, seed=7)
    theta = [float(v) for v in Theta()]
    u = c["u_init"] * jnp.linspace(0.5, 2.0, 10)                 # unemployment rates that differ across occupations
    R = aishock.rest_point(c["e_init"], u, c["A"], theta)
    assert R["imbalance"] < 1e-8
    np.testing.assert_allclose(np.average(R["m"], weights=np.asarray(c["e_init"])), 1.0, rtol=1e-8)
    cfg = dict(c, a=jnp.ones(20), u_init=u, d_base=jnp.asarray(R["d"]), v_init=jnp.asarray(R["v"]), turnover=jnp.asarray(R["m"]), g=jnp.zeros(10))
    out = aishock.run(cfg, 0.0)
    for k in ("E", "U", "V"):
        np.testing.assert_allclose(out[k][-1], out[k][0], rtol=1e-8)


def test_shrink_trends_limits():
    slopes, w = np.array([0.02, -0.01, 0.03, -0.04]), np.ones(4)
    exact, _ = aishock.shrink_trends(slopes, np.zeros(4), w)
    np.testing.assert_allclose(exact, slopes - slopes.mean())
    noisy, tau2 = aishock.shrink_trends(slopes, 10.0 * np.ones(4), w)
    assert tau2 == 0.0 and np.allclose(noisy, 0.0)


def test_posterior_mode_recovers_a_known_shock():
    n, T, kappa_true = 40, 14, 0.25
    c = small_cfg(n=n, T=T, seed=3)
    mask = last_steps(T)
    rng = np.random.default_rng(4)
    f = np.asarray(aishock.log_change(c, kappa_true, mask))
    size = rng.integers(50, 5000, n).astype(float)             # sample sizes differ, as in the survey
    noise = rng.normal(0, np.sqrt(1.0 / size + 0.01 ** 2))
    obs = dict(y=jnp.asarray(f + 0.01 + noise), c=jnp.asarray(rng.normal(0, 0.1, n)), n=jnp.asarray(size), w=jnp.ones(n), mask=mask)
    mode, cov = inference.fit_map(c, obs)
    sd = np.sqrt(cov[0, 0])
    assert abs(mode[0] - kappa_true) < 4 * sd and sd < 0.1
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_metropolis_chains_and_r_hat():
    rng = np.random.default_rng(5)
    good = rng.normal(size=(2000, 4, 3))
    assert np.all(inference.r_hat(good) < 1.02)
    bad = good + np.arange(4)[None, :, None]            # chains that sit in different places
    assert np.all(inference.r_hat(bad) > 1.5)

    n, T = 20, 12
    c = small_cfg(n=n, T=T, seed=6)
    mask = last_steps(T)
    f = np.asarray(aishock.log_change(c, 0.2, mask))
    obs = dict(y=jnp.asarray(f + rng.normal(0, 0.01, n)), c=jnp.zeros(n), n=jnp.full(n, 500.0), w=jnp.ones(n), mask=mask)
    draws, acc = inference.sample_rwm(c, obs, np.asarray(inference.PRIOR_MEAN), 0.01 * np.eye(6), n_steps=200, n_chains=4)
    assert draws.shape == (200, 4, 6) and 0.0 < acc < 1.0
