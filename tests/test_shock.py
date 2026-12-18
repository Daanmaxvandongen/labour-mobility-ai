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


def test_partial_replacement_lies_between_the_two_closures():
    c = small_cfg()
    args = (c["a"], c["d_base"], c["g"], c["x"], 0.3, c["ramp"])
    realloc, displaced = aishock.demand_path(*args), aishock.demand_path(*args, displacement=True)
    np.testing.assert_allclose(aishock.demand_path(*args, replaced=1.0), realloc, rtol=1e-12)
    np.testing.assert_allclose(aishock.demand_path(*args, replaced=0.0), displaced, rtol=1e-12)
    half = aishock.demand_path(*args, replaced=0.5)
    np.testing.assert_allclose(half.sum(axis=1), 0.5 * (realloc.sum(axis=1) + displaced.sum(axis=1)), rtol=1e-12)
    # the closure changes the level of demand, not its distribution across occupations
    np.testing.assert_allclose(half / half.sum(axis=1, keepdims=True), realloc / realloc.sum(axis=1, keepdims=True), rtol=1e-12)


def test_displacement_is_reallocation_with_a_lower_demand_index():
    # the closure and the demand index enter only as a product, so the two runs are the same economy
    c = small_cfg()
    args = (c["d_base"], c["g"], c["x"], 0.3, c["ramp"])
    scale = aishock.demand_path(c["a"], *args, displacement=True).sum(axis=1) / aishock.demand_path(c["a"], *args).sum(axis=1)
    displaced = aishock.run(c, 0.3, displacement=True)
    reallocated = aishock.run(c, 0.3, a=c["a"] * scale)
    for k in ("E", "U", "V", "LTU"):
        np.testing.assert_allclose(displaced[k], reallocated[k], rtol=1e-10, atol=1e-12)


def test_a_destination_that_is_linear_in_exposure_is_a_reallocation_with_another_shock_size():
    c = small_cfg()
    c["g"] = jnp.zeros_like(c["g"])
    kappa, share, x, ramp = 0.3, 0.6, c["x"], c["ramp"]
    trend = c["d_base"][None, :] * jnp.ones((ramp.shape[0], 1))
    xbar = float((c["d_base"] * x).sum() / c["d_base"].sum())
    for b1 in (-0.4, 0.0, 1.0 / xbar):                                    # towards the unexposed, in proportion to size, back to the exposed
        b0 = 1.0 - b1 * xbar
        D = aishock.demand_path(c["a"], c["d_base"], c["g"], x, kappa, ramp, displacement=True, destination=b0 + b1 * x, added=share * kappa)
        level = 1.0 + share * kappa * ramp * xbar * b0
        kappa_seen = kappa * (1.0 - share * xbar * b1) / level
        expected = c["a"][:, None] * level[:, None] * trend * (1.0 - kappa_seen[:, None] * ramp[:, None] * x[None, :])
        np.testing.assert_allclose(D, expected, rtol=1e-12)
        # what is not replaced never exceeds a full displacement of the shock size that the data see
        assert np.all(np.asarray((1.0 - share) * kappa <= kappa_seen * level + 1e-12))
    back = aishock.demand_path(c["a"], c["d_base"], c["g"], x, kappa, ramp, displacement=True, destination=x, added=share * kappa)
    np.testing.assert_allclose(back, aishock.demand_path(c["a"], c["d_base"], c["g"], x, (1.0 - share) * kappa, ramp, displacement=True), rtol=1e-12)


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


def test_job_finding_rate_balances_separations_at_the_rest_point():
    c = small_cfg(n=10, T=20, seed=7)
    theta = [float(v) for v in Theta()]
    u = c["u_init"] * jnp.linspace(0.5, 2.0, 10)
    R = aishock.rest_point(c["e_init"], u, c["A"], theta)
    f = np.asarray(aishock.job_finding_rate(u, jnp.asarray(R["v"]), c["A"]))
    assert np.all((f > 0) & (f < 1))
    # outflow from unemployment equals the inflow of separated workers, occupation by occupation
    np.testing.assert_allclose(np.asarray(u) * f, theta[0] * R["m"] * np.asarray(c["e_init"]), rtol=1e-7)
    both = aishock.job_finding_rate(jnp.stack([u, u]), jnp.stack([jnp.asarray(R["v"])] * 2), c["A"])
    np.testing.assert_allclose(both[1], f, rtol=1e-12)


def test_sampler_diagnostics_on_chains_with_known_dependence():
    rng = np.random.default_rng(3)
    n, m, phi = 4000, 8, 0.5
    x = np.zeros((n, m))
    x[0] = rng.normal(size=m)
    for t in range(1, n):                                         # autoregressive chains: one draw is worth (1 - phi) / (1 + phi) independent ones
        x[t] = phi * x[t - 1] + np.sqrt(1 - phi ** 2) * rng.normal(size=m)
    d = inference.diagnostics(x[:, :, None], names=("a",))["a"]
    expected = n * m * (1 - phi) / (1 + phi)
    assert 0.8 * expected < d["ess_bulk"] < 1.25 * expected and d["ess_tail"] > 0.3 * expected
    assert d["r_hat"] < 1.01 and 0.7 / np.sqrt(expected) < d["mcse_mean"] < 1.4 / np.sqrt(expected)
    assert 0.003 < d["mcse_q025"] < 0.08                          # of the order of sqrt(p (1 - p) / n_eff) / density
    shifted = x + np.arange(m) * 0.5                              # chains that sit in different places
    assert inference.diagnostics(shifted[:, :, None], names=("a",))["a"]["r_hat"] > 1.2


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


def test_profile_at_the_mode_returns_the_mode_and_closure_is_read_from_the_configuration():
    n, T = 30, 14
    c = small_cfg(n=n, T=T, seed=5)
    mask = last_steps(T)
    rng = np.random.default_rng(6)
    size = rng.integers(50, 5000, n).astype(float)
    y = np.asarray(aishock.log_change(c, 0.2, mask)) + rng.normal(0, np.sqrt(1.0 / size + 0.01 ** 2))
    obs = dict(y=jnp.asarray(y), c=jnp.asarray(rng.normal(0, 0.1, n)), n=jnp.asarray(size), w=jnp.ones(n), mask=mask)
    mode, _ = inference.fit_map(c, obs)
    best = float(inference.log_post(jnp.asarray(mode), c, obs))
    lp, phi = inference.profile_kappa(c, obs, mode[0], inference.PRIOR_MEAN)
    assert abs(lp - best) < 1e-6 and np.allclose(phi, mode, atol=1e-4)
    assert inference.profile_kappa(c, obs, mode[0] + 0.2, mode)[0] < best
    # full replacement is the default closure; displacement gives another log posterior
    phi0 = jnp.asarray(mode)
    same = float(inference.log_post(phi0, dict(c, replaced=jnp.asarray(1.0)), obs))
    other = float(inference.log_post(phi0, dict(c, replaced=jnp.asarray(0.0)), obs))
    assert abs(same - best) < 1e-8 and abs(other - best) > 1e-6


def test_demand_added_at_a_destination_is_a_seventh_parameter():
    n, T = 30, 14
    c = small_cfg(n=n, T=T, seed=8)
    mask = last_steps(T)
    rng = np.random.default_rng(9)
    z = jnp.asarray((rng.random(n) < 0.3).astype(float))                  # a destination that is not linear in exposure
    size = rng.integers(200, 5000, n).astype(float)
    y = np.asarray(aishock.log_change(c, 0.25, mask, destination=z, added=0.15)) + rng.normal(0, np.sqrt(1.0 / size + 0.005 ** 2))
    obs = dict(y=jnp.asarray(y), c=jnp.asarray(rng.normal(0, 0.1, n)), n=jnp.asarray(size), w=jnp.ones(n), mask=mask)
    cz = dict(c, destination=z)
    six = jnp.asarray([0.1, 0.0, 0.0, 1.0, 0.0, -3.0])
    assert abs(float(inference.log_post(jnp.concatenate([six, jnp.zeros(1)]), cz, obs)) - float(inference.log_post(six, c, obs))) < 1e-9
    mode, cov = inference.fit_map(cz, obs, init=np.r_[np.asarray(inference.PRIOR_MEAN), 0.0])
    sd = np.sqrt(np.diag(cov))
    assert abs(mode[0] - 0.25) < 4 * sd[0] and abs(mode[6] - 0.15) < 4 * sd[6] and sd[6] < 0.2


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
