"""Estimate the size of the AI exposure shock, 2022 to 2026, and run the spillover experiments.

Usage:  python scripts/run_analysis.py

Reads data/processed and results/calibration.json, writes results/analysis.json and the
CSV files behind the figures and tables. Takes a few minutes on two CPU cores.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from occmob import aishock, inference  # noqa: E402
from occmob.calibrate import STEPS_PER_YEAR, to_model_grid  # noqa: E402
from occmob.model import complete_network  # noqa: E402

T0 = pd.Timestamp("2022-06-15")        # centre of the base window, January to November 2022
RELEASE = pd.Timestamp("2022-11-30")   # public release of ChatGPT: the shock ramp starts here
RAMP_END = pd.Timestamp("2026-11-30")  # ... and reaches one here
T = 35                                 # model steps, June 2022 to November 2026
STEP_DAYS = 365.25 / STEPS_PER_YEAR
LAST_MONTH = 11                        # December 2026 was not yet published
OUT = ROOT / "results"
EXPOSURES = {"aei": "aei_2026_12", "aei_mar": "aei_2026_03", "eloundou_gpt4": "eloundou_gpt4_beta", "eloundou_human": "eloundou_human_beta"}


def load():
    proc, orig = ROOT / "data" / "processed", ROOT / "data" / "original"
    panel = pd.read_csv(proc / "panel_model_occ_month.csv.gz")
    panel["date"] = pd.to_datetime(panel.ym.astype(str), format="%Y%m")
    expo = pd.read_csv(proc / "exposure_by_model_occ.csv")
    expo["model"] = expo["model"].astype(int)
    expo = expo.set_index("model")
    order = pd.read_csv(orig / "ipums_employment_2016.csv")["ipums_code"].astype(int).values
    assert (expo.index.values == order).all(), "exposure file is not in the network's occupation order"
    agg = pd.read_csv(proc / "aggregate_monthly.csv", parse_dates=["date"]).set_index("date")
    A = np.genfromtxt(orig / "occupational_mobility_network.csv", delimiter=",")
    assert A.shape == (len(order), len(order))
    theta = np.array(json.loads((OUT / "calibration.json").read_text())["theta"])
    return panel, expo, agg, A, theta


def step_dates():
    return T0 + pd.to_timedelta(np.arange(T) * STEP_DAYS, unit="D")


def year_mask(year):
    d = step_dates()
    return jnp.asarray(((d.year == year) & (d.month <= LAST_MONTH)).astype(float))


def ramp():
    d = step_dates()
    return np.clip(np.asarray((d - RELEASE) / (RAMP_END - RELEASE), dtype=float), 0.0, 1.0)


def initial_stocks(emp_mean, unemp_mean, n_emp_mean, u_rate):
    """Employment and unemployment by occupation of last job, in millions, from monthly means of the base window."""
    e_init = np.maximum(emp_mean, 100.0) / 1e6
    u_raw = unemp_mean / 1e6
    rel = (u_raw / e_init) / (u_raw.sum() / e_init.sum())
    rel = np.where(n_emp_mean >= 10, np.clip(rel, 0.2, 5.0), 1.0)
    u_init = e_init * rel
    u_init = u_init * (u_rate / (1 - u_rate) * e_init.sum()) / u_init.sum()
    return e_init, u_init


def prepare(panel, expo, agg, A, theta):
    """Initial state, trends, covariate and outcomes shared by all variants."""
    codes = expo.index.values
    wide = lambda col: panel.pivot(index="date", columns="model", values=col)[codes]
    emp, unemp, n_emp = wide("emp"), wide("unemp"), wide("n_emp")
    months = lambda yr: emp.index[(emp.index.year == yr) & (emp.index.month <= LAST_MONTH)]
    base = months(2022)
    months_obs = agg.loc["2022-06-01":]
    mid = (months_obs.index + pd.Timedelta(days=14)).values
    u_obs = to_model_grid(mid, months_obs.urate_sa.values / 100, T0, T)
    v_obs = to_model_grid(mid, months_obs.job_openings_rate.values / 100, T0, T)

    # initial state: employment and unemployment by occupation of last job, January to November 2022.
    # Relative unemployment rates are kept within a fifth and five times the aggregate rate, cells with
    # fewer than ten sampled workers a month take the aggregate rate, and the total is scaled to the
    # published seasonally adjusted rate (the unemployed without work experience have no occupation).
    e_init, u_init = initial_stocks(emp.loc[base].mean().values, unemp.loc[base].mean().values, n_emp.loc[base].mean().values, u_obs[0])

    # pre-period trends in log employment shares, 2015 to 2019, shrunk towards zero
    ann = emp.groupby(emp.index.year).mean()
    share = ann.div(ann.sum(axis=1), axis=0)
    yrs = np.arange(2015, 2020)
    ls = np.log(np.maximum(share.loc[yrs].values, 1e-7))
    X = np.column_stack([np.ones(5), yrs - yrs.mean()])
    beta, *_ = np.linalg.lstsq(X, ls, rcond=None)
    resid = ls - X @ beta
    se = np.sqrt((resid ** 2).sum(axis=0) / 3 / ((yrs - yrs.mean()) ** 2).sum())
    w19 = ann.loc[2019].values
    g, tau2 = aishock.shrink_trends(beta[1], se, w19)

    # how far 2022 employment shares sit from their 2019 level extrapolated on trend
    share22 = e_init / e_init.sum()
    covid = np.log(share22 / np.maximum(share.loc[2019].values, 1e-7)) - 3.0 * g

    # outcomes: log change in mean employment, same calendar months in the outcome year and in 2022
    y, n_months = {}, {}
    for yr in (2023, 2024, 2025, 2026):
        m = months(yr)
        m22 = [pd.Timestamp(2022, d.month, 1) for d in m]
        y[yr] = np.log(np.maximum(emp.loc[m].mean().values, 100.0) / np.maximum(emp.loc[m22].mean().values, 100.0))
        n_months[yr] = len(m)
    n = pd.concat([n_emp.loc[base], n_emp.loc[months(2026)]]).mean().values
    return dict(codes=codes, e_init=e_init, u_init=u_init, g=g, tau2=tau2, covid=covid, y=y, n=n,
                n_months=n_months, keep=(n >= 10).astype(float), u_obs=u_obs, v_obs=v_obs, A=A, theta=theta, w19=w19,
                unemp=unemp, emp=emp, base=base, months=months, _rest={}, _index={})


def network(P, name):
    return P["A"] if name == "omn" else complete_network(len(P["e_init"]))


def initial_state(P, net="omn", theta=None):
    """Rest point of the model at the observed 2022 state, for a network and a parameter vector (cached)."""
    theta = np.asarray(P["theta"] if theta is None else theta)
    key = (net, tuple(np.round(theta, 12)))
    if key not in P["_rest"]:
        P["_rest"][key] = aishock.rest_point(P["e_init"], P["u_init"], network(P, net), theta)
    return P["_rest"][key]


def make_cfg(P, x, trend=True, net="omn", a=None, theta=None):
    theta = np.asarray(P["theta"] if theta is None else theta)
    R = initial_state(P, net, theta)
    return dict(a=jnp.ones(T) if a is None else jnp.asarray(a), d_base=jnp.asarray(R["d"]),
                g=jnp.asarray(P["g"] if trend else np.zeros_like(P["g"])), x=jnp.asarray(x), ramp=jnp.asarray(ramp()),
                e_init=jnp.asarray(P["e_init"]), u_init=jnp.asarray(P["u_init"]), v_init=jnp.asarray(R["v"]),
                A=jnp.asarray(network(P, net)), theta=jnp.asarray(theta), turnover=jnp.asarray(R["m"]))


def demand_index(P, net="omn", theta=None):
    """Demand index that makes the model follow aggregate unemployment with no exposure shock (cached)."""
    theta = np.asarray(P["theta"] if theta is None else theta)
    key = (net, tuple(np.round(theta, 12)))
    if key not in P["_index"]:
        P["_index"][key] = aishock.fit_index(make_cfg(P, np.zeros(len(P["e_init"])), net=net, theta=theta), P["u_obs"])
    return P["_index"][key]


def make_obs(P, year=2026, covid=True):
    return dict(y=jnp.asarray(P["y"][year]), c=jnp.asarray(P["covid"] if covid else np.zeros_like(P["covid"])),
                n=jnp.asarray(np.maximum(P["n"], 1.0)), w=jnp.asarray(P["keep"]), mask=year_mask(year))


def wls(y, X, w):
    """Weighted least squares with heteroskedasticity-robust (HC1) standard errors."""
    Xw = X * w[:, None]
    bread = np.linalg.inv(X.T @ Xw)
    b = bread @ (Xw.T @ y)
    r = y - X @ b
    meat = (Xw * r[:, None]).T @ (Xw * r[:, None])
    V = bread @ meat @ bread * len(y) / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(V))


def summarise(draws):
    return dict(mean=float(np.mean(draws)), sd=float(np.std(draws)), q025=float(np.quantile(draws, 0.025)),
                q50=float(np.quantile(draws, 0.5)), q975=float(np.quantile(draws, 0.975)))


def quintiles(x, w):
    """Exposure groups holding a fifth of employment each (1 = least exposed).

    Occupations with the same exposure keep the order of the occupation list, so the
    occupations without exposure that do not fit in the first group open the second.
    """
    return _equal_parts(x, w, 5)


def groups_with_zero_together(x, w):
    """Group 1: all occupations without exposure. Groups 2 to 5: the others, in four parts of equal employment."""
    g = np.ones(len(x), dtype=int)
    pos = x > 0
    g[pos] = _equal_parts(x[pos], w[pos], 4) + 1
    return g


def _equal_parts(x, w, k):
    order = np.argsort(x, kind="stable")
    cum = (np.cumsum(w[order]) - 0.5 * w[order]) / w.sum()
    part = np.empty(len(x), dtype=int)
    part[order] = np.minimum((cum * k).astype(int), k - 1) + 1
    return part


def shock_outcomes(P, cfg, kappa, lam, x, q, base=None, displacement=False, replaced=None, destination=None, added=0.0):
    """Effects of a shock of size ``kappa`` by the 2026 outcome months, relative to the same run without it.

    Returns the true aggregate effects and what regressions across occupations recover from the
    simulated data (percentage points unless the name says otherwise). ``base`` is the run without
    a shock, ``q`` the exposure group of each occupation and ``lam`` the share of the trends that persists.
    """
    m26 = np.asarray(year_mask(2026))
    avg = lambda arr: (m26[:, None] * np.asarray(arr)).sum(axis=0) / m26.sum()
    ramp26 = float((m26 * ramp()).sum() / m26.sum())
    xbar = float(np.average(x, weights=P["e_init"]))
    lf = P["e_init"] + P["u_init"]
    base = aishock.run(cfg, 0.0, trend_scale=lam) if base is None else base
    Ub, Eb, Lb = avg(base["U"]), avg(base["E"]), avg(base["LTU"])
    shock = aishock.run(cfg, kappa, displacement=displacement, trend_scale=lam, replaced=replaced, destination=destination, added=added)
    Us, Es, Ls = avg(shock["U"]), avg(shock["E"]), avg(shock["LTU"])
    du_rate = 100 * (Us / (Us + Es) - Ub / (Ub + Eb))
    dloge = np.log(Es / Eb)
    agg_du = 100 * (Us.sum() / (Us.sum() + Es.sum()) - Ub.sum() / (Ub.sum() + Eb.sum()))
    Xs = np.column_stack([np.ones(len(q)), x])
    bu = wls(du_rate, Xs, P["e_init"])[0]
    be = wls(dloge, Xs, P["e_init"])[0]
    low = q <= 3
    extra = Us - Ub
    return dict(hours_removed_pct=100 * kappa * xbar * ramp26, agg_du_pp=float(agg_du), agg_dltu_pp=float(100 * (Ls.sum() - Lb.sum()) / lf.sum()),
                agg_dloge_pct=float(100 * np.log(Es.sum() / Eb.sum())), did_u_slope_pp=float(bu[1]), did_u_intercept_pp=float(bu[0]),
                did_implied_agg_pp=float(bu[1] * xbar), did_e_slope=float(be[1]), did_implied_kappa=float(-be[1] / ramp26),
                low_exposure_share_of_extra_unemployed=float(extra[low].sum() / extra.sum()) if abs(extra.sum()) > 1e-9 else float("nan"),
                **{f"du_q{j}": float(100 * (Us[q == j].sum() / (Us[q == j].sum() + Es[q == j].sum()) - Ub[q == j].sum() / (Ub[q == j].sum() + Eb[q == j].sum()))) for j in range(1, 6)},
                **{f"dloge_q{j}": float(100 * np.log(Es[q == j].sum() / Eb[q == j].sum())) for j in range(1, 6)})


def main():
    OUT.mkdir(exist_ok=True)
    clock = time.time()
    tick = lambda msg: print(f"[{time.time() - clock:6.0f} s] {msg}", flush=True)
    panel, expo, agg, A, theta = load()
    P = prepare(panel, expo, agg, A, theta)
    keep = np.asarray(P["keep"]) > 0
    x_main = expo[EXPOSURES["aei"]].values
    m26 = np.asarray(year_mask(2026))
    ramp26 = float((m26 * ramp()).sum() / m26.sum())                           # mean of the ramp over the 2026 steps
    years26 = float((m26 * np.arange(T)).sum() / m26.sum() / STEPS_PER_YEAR)    # years from the base window to the outcome
    xbar = float(np.average(x_main, weights=P["e_init"]))
    q = quintiles(x_main, P["e_init"])
    res = {"t0": str(T0.date()), "steps": T, "theta": theta.tolist(), "trend_prior_var": float(P["tau2"]),
           "n_occupations": int(len(x_main)), "n_occupations_in_likelihood": int(keep.sum()),
           "employment_share_in_likelihood": float(P["e_init"][keep].sum() / P["e_init"].sum()),
           "ramp_2026": ramp26, "years_2026": years26, "mean_exposure": xbar,
           "exposure_by_quintile": {int(j): float(np.average(x_main[q == j], weights=P["e_init"][q == j])) for j in range(1, 6)},
           "outcome_sd": {int(k): float(np.sqrt(np.cov(v[keep], aweights=P["e_init"][keep]))) for k, v in P["y"].items()}}

    # 1. rest point at the observed 2022 state, and the demand index that tracks aggregate unemployment
    R = initial_state(P)
    a0, u_fit, v_fit, _ = demand_index(P)
    pd.DataFrame({"date": step_dates(), "u_obs": P["u_obs"], "v_obs": P["v_obs"], "u_fit": u_fit, "v_fit": v_fit, "a": a0}).to_csv(OUT / "aggregate_fit_2022_2026.csv", index=False)
    wq = lambda z, qs: [float(v) for v in np.interp(qs, np.cumsum(P["e_init"][np.argsort(z)]) / P["e_init"].sum(), np.sort(z))]
    res["rest_point"] = dict(imbalance=R["imbalance"], vacancy_rate=float(R["v"].sum() / (R["v"].sum() + P["e_init"].sum())), vacancy_rate_data=float(P["v_obs"][0]),
                             unemployment_rate=float(P["u_init"].sum() / (P["u_init"].sum() + P["e_init"].sum())),
                             turnover_p10_p50_p90=wq(R["m"], [0.1, 0.5, 0.9]), turnover_min_max=[float(R["m"].min()), float(R["m"].max())])
    drift = aishock.run(make_cfg(P, x_main), 0.0, trend_scale=0.0)
    res["rest_point"]["max_drift"] = float(max(np.max(np.abs(np.asarray(drift[k][-1]) / np.asarray(drift[k][0]) - 1)) for k in ("E", "U", "V")))
    res["aggregate_rmse_pp"] = dict(u=float(100 * np.sqrt(np.mean((u_fit - P["u_obs"])[1:] ** 2))), v=float(100 * np.sqrt(np.mean((v_fit - P["v_obs"])[1:] ** 2))),
                                    v_last_year=float(100 * np.sqrt(np.mean((v_fit - P["v_obs"])[m26 > 0] ** 2))))
    tick(f"rest point (imbalance {R['imbalance']:.1e}, vacancy rate {100 * res['rest_point']['vacancy_rate']:.2f}%) and demand index: rmse u {res['aggregate_rmse_pp']['u']:.3f} pp")

    # 2. headline: Laplace, variational inference and Metropolis on the same posterior
    cfg, obs = make_cfg(P, x_main, a=a0), make_obs(P)
    mode, cov = inference.fit_map(cfg, obs)
    tick(f"mode found: kappa {mode[0]:.4f} (sd {np.sqrt(cov[0, 0]):.4f})")
    vi_mean, vi_cov, elbo = inference.fit_vi(cfg, obs, mode + np.array([0.1, 0.02, 0.1, 0.2, 0.3, 0.3]), 4 * cov)
    tick(f"variational fit: kappa {vi_mean[0]:.4f} (sd {np.sqrt(vi_cov[0, 0]):.4f})")
    chains, acc = inference.sample_rwm(cfg, obs, mode, cov, n_steps=6000, n_chains=8)
    rhat = inference.r_hat(chains[1000:])
    draws = chains[1000:].reshape(-1, chains.shape[-1])
    tick(f"Metropolis: kappa {draws[:, 0].mean():.4f} (sd {draws[:, 0].std():.4f}), acceptance {acc:.2f}, largest R-hat {rhat.max():.3f}")
    sd = np.sqrt(np.diag(cov))
    res["headline"] = dict(laplace=dict(mean=float(mode[0]), sd=float(sd[0])), vi=dict(mean=float(vi_mean[0]), sd=float(np.sqrt(vi_cov[0, 0]))),
                           mcmc=summarise(draws[:, 0]), mcmc_acceptance=acc, mcmc_r_hat=dict(zip(inference.NAMES, map(float, rhat))), mcmc_draws=int(len(draws)), prob_kappa_positive=float((draws[:, 0] > 0).mean()),
                           params_mode=dict(zip(inference.NAMES, map(float, mode))), params_sd=dict(zip(inference.NAMES, map(float, sd))),
                           params_vi_mean=dict(zip(inference.NAMES, map(float, vi_mean))), params_vi_sd=dict(zip(inference.NAMES, map(float, np.sqrt(np.diag(vi_cov))))),
                           params_mcmc_mean=dict(zip(inference.NAMES, map(float, draws.mean(axis=0)))), params_mcmc_sd=dict(zip(inference.NAMES, map(float, draws.std(axis=0)))))
    pd.DataFrame(draws, columns=inference.NAMES).to_csv(OUT / "posterior_draws.csv", index=False)
    pd.DataFrame({"elbo": elbo}).to_csv(OUT / "elbo.csv", index=False)
    k_mid, k_hi = float(np.quantile(draws[:, 0], 0.5)), float(np.quantile(draws[:, 0], 0.975))

    # 3. reduced-form benchmark with the same controls, and the model's own pass-through
    Xr = np.column_stack([np.ones(keep.sum()), x_main[keep], (P["g"] * years26)[keep], P["covid"][keep]])
    yk, wk = P["y"][2026][keep], P["e_init"][keep]
    b_w, se_w = wls(yk, Xr, wk)
    prec = 1.0 / (np.exp(mode[4]) / np.maximum(P["n"], 1.0) + np.exp(2 * mode[5]))[keep]
    b_p, se_p = wls(yk, Xr, prec)
    res["reduced_form"] = dict(employment_weights=dict(beta=float(b_w[1]), se=float(se_w[1]), trend=float(b_w[2]), covid=float(b_w[3])),
                               precision_weights=dict(beta=float(b_p[1]), se=float(se_p[1]), trend=float(b_p[2]), covid=float(b_p[3])),
                               naive_kappa=float(-b_p[1] / ramp26), naive_kappa_se=float(se_p[1] / ramp26))
    cfg_nt = make_cfg(P, x_main, trend=False, a=a0)
    f0 = np.asarray(aishock.log_change(cfg_nt, 0.0, year_mask(2026)))
    grid, slopes = [0.05, 0.1, 0.2, 0.3], []
    for k in grid:
        fk = np.asarray(aishock.log_change(cfg_nt, k, year_mask(2026))) - f0
        slopes.append(float(wls(fk[keep], Xr[:, :2], prec)[0][1]))
    res["pass_through"] = dict(kappa=grid, slope=slopes, ratio=[float(-s / (k * ramp26)) for s, k in zip(slopes, grid)])
    cfg_kn = make_cfg(P, x_main, trend=False, net="kn", a=demand_index(P, "kn")[0])
    fk = np.asarray(aishock.log_change(cfg_kn, 0.1, year_mask(2026))) - np.asarray(aishock.log_change(cfg_kn, 0.0, year_mask(2026)))
    res["pass_through_frictionless"] = float(-wls(fk[keep], Xr[:, :2], prec)[0][1] / (0.1 * ramp26))
    tick("reduced form and pass-through done")

    # 4. robustness: exposure measure, controls, network, outcome year, demand index
    variants = [("Baseline", "aei", True, "omn", True, 2026), ("Exposure: Anthropic index, March 2026", "aei_mar", True, "omn", True, 2026),
                ("Exposure: Eloundou et al., GPT-4 rating", "eloundou_gpt4", True, "omn", True, 2026),
                ("Exposure: Eloundou et al., human rating", "eloundou_human", True, "omn", True, 2026),
                ("No pre-period trends", "aei", False, "omn", True, 2026), ("No pandemic covariate", "aei", True, "omn", False, 2026),
                ("Frictionless network", "aei", True, "kn", True, 2026), ("Outcome year 2025", "aei", True, "omn", True, 2025),
                ("Outcome year 2024", "aei", True, "omn", True, 2024)]
    rows = []
    for name, ex, trend, net, cov_on, year in variants:
        xv = expo[EXPOSURES[ex]].values
        m, C = inference.fit_map(make_cfg(P, xv, trend=trend, net=net, a=demand_index(P, net)[0]), make_obs(P, year=year, covid=cov_on), init=mode)
        s = float(np.sqrt(C[0, 0]))
        xb = float(np.average(xv, weights=P["e_init"]))
        rows.append(dict(variant=name, kappa=float(m[0]), sd=s, lo=float(m[0] - 1.96 * s), hi=float(m[0] + 1.96 * s), mean_exposure=xb,
                         hours_removed_pct=float(100 * m[0] * xb), hours_removed_sd=float(100 * s * xb), lam=float(m[3]), rho=float(m[2])))
        tick(f"variant {name}: kappa {m[0]:.4f} (sd {s:.4f})")
    a1, *_ = aishock.fit_index(cfg, P["u_obs"], kappa=float(mode[0]))
    m, C = inference.fit_map(make_cfg(P, x_main, a=a1), obs, init=mode)
    s = float(np.sqrt(C[0, 0]))
    rows.append(dict(variant="Demand index re-fitted at the estimate", kappa=float(m[0]), sd=s, lo=float(m[0] - 1.96 * s), hi=float(m[0] + 1.96 * s),
                     mean_exposure=xbar, hours_removed_pct=float(100 * m[0] * xbar), hours_removed_sd=float(100 * s * xbar), lam=float(m[3]), rho=float(m[2])))
    # the published parameters of del Rio-Chanona et al. (2021): slower adjustment of employment to demand
    theta_pub = np.array(json.loads((OUT / "calibration.json").read_text())["theta_published"])
    a_pub, u_pub, v_pub, _ = demand_index(P, theta=theta_pub)
    cfg_pub = make_cfg(P, x_main, a=a_pub, theta=theta_pub)
    m, C = inference.fit_map(cfg_pub, obs, init=mode)
    s = float(np.sqrt(C[0, 0]))
    rows.append(dict(variant="Published model parameters", kappa=float(m[0]), sd=s, lo=float(m[0] - 1.96 * s), hi=float(m[0] + 1.96 * s),
                     mean_exposure=xbar, hours_removed_pct=float(100 * m[0] * xbar), hours_removed_sd=float(100 * s * xbar), lam=float(m[3]), rho=float(m[2])))
    tick(f"variant published parameters: kappa {m[0]:.4f} (sd {s:.4f})")
    cfg_pub_nt = make_cfg(P, x_main, trend=False, a=a_pub, theta=theta_pub)
    f0p = np.asarray(aishock.log_change(cfg_pub_nt, 0.0, year_mask(2026)))
    fkp = np.asarray(aishock.log_change(cfg_pub_nt, 0.1, year_mask(2026))) - f0p
    res["pass_through_published_theta"] = float(-wls(fkp[keep], Xr[:, :2], prec)[0][1] / (0.1 * ramp26))
    res["aggregate_rmse_pp_published_theta"] = dict(u=float(100 * np.sqrt(np.mean((u_pub - P["u_obs"])[1:] ** 2))), v=float(100 * np.sqrt(np.mean((v_pub - P["v_obs"])[1:] ** 2))))
    pd.DataFrame(rows).to_csv(OUT / "robustness.csv", index=False)

    # 5. backtest: how well each layer predicts occupational employment changes, 2022 to 2026
    cfg_x0 = make_cfg(P, np.zeros_like(x_main), a=a0)
    m_ns, _ = inference.fit_map(cfg_x0, obs, init=mode)
    pred_ns = np.asarray(aishock.log_change(cfg_x0, 0.0, obs["mask"], trend_scale=m_ns[3])) + m_ns[1] + m_ns[2] * P["covid"]
    pred_s = np.asarray(aishock.log_change(cfg, float(mode[0]), obs["mask"], trend_scale=mode[3])) + mode[1] + mode[2] * P["covid"]
    bt = pd.DataFrame({"model": P["codes"], "x": x_main, "q": q, "w": P["e_init"], "n": P["n"], "keep": keep, "y_obs": P["y"][2026],
                       "pred_no_shock": pred_ns, "pred_shock": pred_s})
    bt.to_csv(OUT / "backtest_occupations.csv", index=False)
    kq = bt[bt.keep]
    wr = lambda r: float(np.sqrt(np.average(np.asarray(r) ** 2, weights=prec)))
    wcorr = lambda a_, b_: float(np.cov(a_, b_, aweights=prec)[0, 1] / np.sqrt(np.cov(a_, aweights=prec) * np.cov(b_, aweights=prec)))
    const = np.average(yk, weights=prec)
    b_c, _ = wls(yk, Xr[:, [0, 2, 3]], prec)
    res["backtest_wrmse"] = dict(constant=wr(yk - const), controls_regression=wr(yk - Xr[:, [0, 2, 3]] @ b_c), controls_and_exposure_regression=wr(yk - Xr @ b_p),
                                 model_no_shock=wr(kq.y_obs - kq.pred_no_shock), model_shock=wr(kq.y_obs - kq.pred_shock))
    res["backtest_corr"] = dict(controls_regression=wcorr(yk, Xr[:, [0, 2, 3]] @ b_c), model_no_shock=wcorr(kq.y_obs.values, kq.pred_no_shock.values),
                                model_shock=wcorr(kq.y_obs.values, kq.pred_shock.values))
    res["no_shock_params"] = dict(zip(inference.NAMES, map(float, m_ns)))
    kq = kq.assign(prec=prec)
    res["backtest_by_quintile"] = {int(k): dict(obs=float(100 * np.average(d.y_obs, weights=d.prec)), no_shock=float(100 * np.average(d.pred_no_shock, weights=d.prec)),
                                                shock=float(100 * np.average(d.pred_shock, weights=d.prec)), obs_employment_weighted=float(100 * np.average(d.y_obs, weights=d.w)))
                                   for k, d in kq.groupby("q")}

    # untargeted: change in unemployment rates by exposure group, same months of 2022 and 2026
    U, E = P["unemp"], P["emp"]
    rate = lambda idx, cols: 100 * U.loc[idx].iloc[:, cols].sum().sum() / (U.loc[idx].iloc[:, cols].sum().sum() + E.loc[idx].iloc[:, cols].sum().sum())
    avg = lambda arr: (m26[:, None] * np.asarray(arr)).sum(axis=0) / m26.sum()
    sim0, simk = aishock.run(cfg, 0.0, trend_scale=mode[3]), aishock.run(cfg, float(mode[0]), trend_scale=mode[3])
    mrate = lambda sim, cols: 100 * (avg(sim["U"])[cols].sum() / (avg(sim["U"])[cols].sum() + avg(sim["E"])[cols].sum()) - P["u_init"][cols].sum() / (P["u_init"][cols].sum() + P["e_init"][cols].sum()))
    res["du_by_quintile"] = {int(j): dict(obs=float(rate(P["months"](2026), np.where(q == j)[0]) - rate(P["base"], np.where(q == j)[0])),
                                         model_no_shock=float(mrate(sim0, np.where(q == j)[0])), model_shock=float(mrate(simk, np.where(q == j)[0]))) for j in range(1, 6)}
    tick("backtest done")

    # 6. what a shock of a given size does to unemployment, and what a cross-occupation comparison recovers
    spill = []
    scenarios = [("posterior median", k_mid), ("upper bound (97.5%)", k_hi), ("illustrative 0.20", 0.20), ("illustrative 0.50", 0.50)]
    for label, kappa in scenarios:
        for net in ("omn", "kn"):
            c = make_cfg(P, x_main, net=net, a=demand_index(P, net)[0])
            base_run = aishock.run(c, 0.0, trend_scale=mode[3])
            for disp in (False, True):
                spill.append(dict(scenario=label, kappa=kappa, network=net, closure="displacement" if disp else "reallocation",
                                  **shock_outcomes(P, c, kappa, mode[3], x_main, q, base=base_run, displacement=disp)))
    pd.DataFrame(spill).to_csv(OUT / "spillover.csv", index=False)
    tick("spillover experiments done")
    (OUT / "analysis.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    out = main()
    print(json.dumps({k: out[k] for k in ("headline", "reduced_form", "pass_through", "backtest_wrmse", "backtest_corr", "backtest_by_quintile", "du_by_quintile")}, indent=2))
