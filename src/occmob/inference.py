"""Inference on the size of the exposure shock from the cross-section of occupations.

Observation model for occupation i:

    y_i = f_i(kappa, lam) + alpha + rho * c_i + eps_i,    eps_i ~ N(0, c0 / n_i + omega^2)

``y_i`` is the observed log change in employment, ``f_i`` the simulator's prediction,
``lam`` the share of the pre-period trend that persists, ``c_i`` a covariate (deviation
of base-year employment from its pre-pandemic trend) and ``n_i`` the survey sample
behind the occupation. The parameter vector is

    phi = (kappa, alpha, rho, lam, log c0, log omega).

Three estimators share the same log posterior: a Laplace approximation at the mode,
full-rank Gaussian variational inference with reparameterisation gradients through
the simulator, and a random-walk Metropolis sampler used as a check.

The simulator runs under reallocation unless the configuration carries ``replaced``, the
share of the removed demand that reappears in other occupations (0 = displacement).

If the configuration carries ``destination`` (see :func:`occmob.aishock.demand_path`) the
parameter vector has a seventh entry, ``psi``: demand that reappears in those occupations,
in the units of ``kappa``, with a standard normal prior.
"""
from __future__ import annotations

from statistics import NormalDist

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .aishock import log_change

NAMES = ("kappa", "alpha", "rho", "lam", "log_c0", "log_omega")
PRIOR_MEAN = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, jnp.log(0.1)])
PRIOR_SD = jnp.array([1.0, 0.5, 1.0, 0.5, 2.0, 2.0])


def log_post(phi, cfg, obs):
    """Unnormalised log posterior. ``obs`` has y, c, n, weights w and the outcome step mask."""
    kappa, alpha, rho, lam, log_c0, log_om = (phi[k] for k in range(6))
    if "destination" in cfg:
        f = log_change(cfg, kappa, obs["mask"], trend_scale=lam, replaced=cfg.get("replaced"), destination=cfg["destination"], added=phi[6])
        lp = -0.5 * jnp.sum(((phi[:6] - PRIOR_MEAN) / PRIOR_SD) ** 2) - 0.5 * phi[6] ** 2
    else:
        f = log_change(cfg, kappa, obs["mask"], trend_scale=lam, replaced=cfg.get("replaced"))
        lp = -0.5 * jnp.sum(((phi - PRIOR_MEAN) / PRIOR_SD) ** 2)
    var = jnp.exp(log_c0) / obs["n"] + jnp.exp(2.0 * log_om)
    resid = obs["y"] - f - alpha - rho * obs["c"]
    ll = -0.5 * jnp.sum(obs["w"] * (resid ** 2 / var + jnp.log(var)))
    return ll + lp


def _neg(phi, cfg, obs):
    return -log_post(phi, cfg, obs)


_value_and_grad = jax.jit(jax.value_and_grad(_neg))
_hessian = jax.jit(jax.hessian(_neg))
_value = jax.jit(_neg)


def fit_map(cfg, obs, steps=150, lr=0.02, init=None, newton_steps=25):
    """Posterior mode and Laplace covariance.

    Adam brings the parameters close to the mode; Newton steps with the exact Hessian
    (obtained by differentiating through the simulator twice) finish the job. Negative
    curvature is flipped in sign, so each step is a descent direction. The covariance
    is the inverse Hessian of the negative log posterior at the mode.
    """
    phi = PRIOR_MEAN if init is None else jnp.asarray(init)
    opt = optax.adam(lr)
    state = opt.init(phi)
    for _ in range(steps):
        _, g = _value_and_grad(phi, cfg, obs)
        upd, state = opt.update(g, state)
        phi = optax.apply_updates(phi, upd)
    for _ in range(newton_steps):
        val, g = _value_and_grad(phi, cfg, obs)
        evals, evecs = jnp.linalg.eigh(_hessian(phi, cfg, obs))
        delta = evecs @ ((evecs.T @ g) / jnp.maximum(jnp.abs(evals), 1e-8))   # Newton step that also descends near saddles
        scale = 1.0
        while scale > 1e-4 and not float(_value(phi - scale * delta, cfg, obs)) <= float(val):
            scale *= 0.5
        phi = phi - scale * delta
        if float(jnp.max(jnp.abs(scale * delta))) < 1e-9:
            break
    cov = np.linalg.inv(np.asarray(_hessian(phi, cfg, obs)))
    return np.asarray(phi), cov


def profile_kappa(cfg, obs, kappa, init, newton_steps=50):
    """Largest log posterior with the shock size held at ``kappa``.

    The other five parameters are re-fitted by Newton steps from ``init``. Comparing the
    result across configurations (two closures, say) shows how well each one fits the
    cross-section at the same shock size. Returns the log posterior and the parameters.
    """
    phi = jnp.asarray(init).at[0].set(kappa)
    for _ in range(newton_steps):
        val, g = _value_and_grad(phi, cfg, obs)
        evals, evecs = jnp.linalg.eigh(_hessian(phi, cfg, obs)[1:, 1:])
        delta = evecs @ ((evecs.T @ g[1:]) / jnp.maximum(jnp.abs(evals), 1e-8))
        scale = 1.0
        while scale > 1e-4 and not float(_value(phi.at[1:].add(-scale * delta), cfg, obs)) <= float(val):
            scale *= 0.5
        phi = phi.at[1:].add(-scale * delta)
        if float(jnp.max(jnp.abs(scale * delta))) < 1e-9:
            break
    return -float(_value(phi, cfg, obs)), np.asarray(phi)


def fit_vi(cfg, obs, init_mean, init_cov, steps=1000, n_samples=16, lr=0.02, seed=0, average_last=0.25):
    """Full-rank Gaussian variational inference with reparameterisation gradients.

    The variational family is N(m, L L') with L lower triangular. Each step draws
    ``n_samples`` parameter vectors, pushes them through the simulator and follows the
    gradient of the evidence lower bound with Adam on a cosine learning-rate schedule.
    The returned mean and covariance are averages over the last ``average_last`` share
    of the iterations, which removes most of the remaining gradient noise.
    Returns mean, covariance and the path of the evidence lower bound.
    """
    d = len(init_mean)
    L0 = np.linalg.cholesky(np.asarray(init_cov) + 1e-10 * np.eye(d))
    params = {"m": jnp.asarray(init_mean), "L": jnp.asarray(L0)}
    tril = jnp.tril(jnp.ones((d, d)))

    def neg_elbo(p, key):
        L = p["L"] * tril
        eps = jax.random.normal(key, (n_samples, d))
        phis = p["m"][None, :] + eps @ L.T
        lps = jax.vmap(lambda ph: log_post(ph, cfg, obs))(phis)
        entropy = jnp.sum(jnp.log(jnp.abs(jnp.diag(L))))
        return -(jnp.mean(lps) + entropy)

    opt = optax.adam(optax.cosine_decay_schedule(lr, steps))
    state = opt.init(params)

    @jax.jit
    def update(p, s, key):
        val, g = jax.value_and_grad(neg_elbo)(p, key)
        upd, s = opt.update(g, s)
        return optax.apply_updates(p, upd), s, val

    key = jax.random.PRNGKey(seed)
    hist, tail_m, tail_L = [], [], []
    for i in range(steps):
        key, sub = jax.random.split(key)
        params, state, val = update(params, state, sub)
        hist.append(-float(val))
        if i >= int(steps * (1.0 - average_last)):
            tail_m.append(np.asarray(params["m"]))
            tail_L.append(np.asarray(params["L"] * tril))
    L = np.mean(tail_L, axis=0)
    return np.mean(tail_m, axis=0), L @ L.T, np.array(hist)


def sample_rwm(cfg, obs, init, prop_cov, n_steps=6000, n_chains=8, seed=1):
    """Random-walk Metropolis with a fixed Gaussian proposal, several chains in parallel.

    Chains start from points spread around ``init`` (twice the scale of ``prop_cov``), so
    that their agreement is informative. Returns the draws, of shape
    (n_steps, n_chains, n_parameters), and the acceptance rate.
    """
    d = len(init)
    L0 = jnp.asarray(np.linalg.cholesky(np.asarray(prop_cov)))
    Lp = L0 * (2.4 / np.sqrt(d))
    batch_lp = jax.vmap(lambda ph: log_post(ph, cfg, obs))
    k_start, k_run = jax.random.split(jax.random.PRNGKey(seed))
    start = jnp.asarray(init)[None, :] + 2.0 * jax.random.normal(k_start, (n_chains, d)) @ L0.T

    def body(carry, key):
        phi, lp = carry
        k1, k2 = jax.random.split(key)
        prop = phi + jax.random.normal(k1, (n_chains, d)) @ Lp.T
        lp_prop = batch_lp(prop)
        accept = jnp.log(jax.random.uniform(k2, (n_chains,))) < lp_prop - lp
        phi = jnp.where(accept[:, None], prop, phi)
        lp = jnp.where(accept, lp_prop, lp)
        return (phi, lp), (phi, accept)

    run_chains = jax.jit(lambda s0, keys: jax.lax.scan(body, (s0, batch_lp(s0)), keys))
    _, (draws, acc) = run_chains(start, jax.random.split(k_run, n_steps))
    return np.asarray(draws), float(np.mean(np.asarray(acc)))


def _split(x):
    half = x.shape[0] // 2
    return np.concatenate([x[:half], x[half:2 * half]], axis=1)


def _rank_normal(x):
    """Replace draws by normal scores of their ranks over all chains."""
    ranks = np.argsort(np.argsort(x.ravel(), kind="stable"), kind="stable") + 1.0
    return np.vectorize(NormalDist().inv_cdf)((ranks - 0.375) / (x.size + 0.25)).reshape(x.shape)


def _r_hat_1d(x):
    n = x.shape[0]
    within = x.var(axis=0, ddof=1).mean()
    return float(np.sqrt(((n - 1) / n * within + x.mean(axis=0).var(ddof=1)) / within))


def _ess(x):
    """Effective sample size of draws of shape (n_steps, n_chains), from the autocorrelations of the chains."""
    n, m = x.shape
    centred = x - x.mean(axis=0)
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(centred, size, axis=0)
    acov = np.fft.irfft(f * np.conj(f), size, axis=0)[:n] / n
    mean_var = acov[0].mean() * n / (n - 1)
    var_plus = mean_var * (n - 1) / n + (x.mean(axis=0).var(ddof=1) if m > 1 else 0.0)
    if var_plus <= 0:
        return float(n * m)
    rho = 1.0 - (mean_var - acov.mean(axis=1)) / var_plus
    rho[0] = 1.0
    pairs = rho[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)           # sums of adjacent autocorrelations
    stop = np.argmax(pairs <= 0) if np.any(pairs <= 0) else len(pairs)
    pairs = np.minimum.accumulate(pairs[:stop])                      # ... kept positive and decreasing
    return float(n * m / max(-1.0 + 2.0 * pairs.sum(), 1.0 / np.log10(n * m)))


def diagnostics(draws, names=NAMES, quantiles=(0.025, 0.975)):
    """Convergence and precision of a sample of shape (n_steps, n_chains, d), per parameter.

    Rank-normalised split R-hat and the bulk and tail effective sample sizes follow
    Vehtari et al. (2021). The Monte Carlo standard error of the mean uses the effective
    sample size; that of each quantile is the spread of the chains' own quantiles.
    """
    out = {}
    m = draws.shape[1]
    for k, name in enumerate(names):
        x = draws[:, :, k]
        s = _split(x)
        folded = np.abs(s - np.median(s))
        tails = [_ess(_split((x <= np.quantile(x, p)).astype(float))) for p in (0.05, 0.95)]
        out[name] = dict(r_hat=max(_r_hat_1d(_rank_normal(s)), _r_hat_1d(_rank_normal(folded))), ess_bulk=_ess(_rank_normal(s)), ess_tail=min(tails),
                         mcse_mean=float(x.std(ddof=1) / np.sqrt(_ess(s))),
                         **{f"mcse_q{1000 * p:03.0f}": float(np.quantile(x, p, axis=0).std(ddof=1) / np.sqrt(m)) for p in quantiles})
    return out


def r_hat(draws):
    """Gelman-Rubin convergence statistic per parameter, from draws of shape (n_steps, n_chains, d)."""
    n = draws.shape[0]
    within = draws.var(axis=0, ddof=1).mean(axis=0)
    between = n * draws.mean(axis=0).var(axis=0, ddof=1)
    return np.sqrt(((n - 1) / n * within + between / n) / within)
