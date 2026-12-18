"""Checks on the spillover experiment: does it depend on choices that the data do not pin down?

Usage:  python scripts/run_spillover_checks.py        (after scripts/run_analysis.py)

Reads results/analysis.json, results/spillover.csv, results/posterior_draws.csv and
results/calibration.json; writes results/spillover_checks.csv and results/spillover_checks.json.
Takes about a minute on two CPU cores.

Unless stated otherwise the shock is the upper bound of the posterior and the network is the
mobility network, as in the main experiment.

1. Closure: the share of the lost demand that reappears in other occupations, from none to all.
2. Model parameters: the published values, and slower and faster adjustment of employment to demand.
3. Exposure measure: the same loss of aggregate demand, distributed by another exposure score.
4. The data: the shock size estimated under displacement, and the fit of the two closures at the
   upper bound when each is given the demand index that matches aggregate unemployment.
5. The range of aggregate effects that the posterior for the shock size allows under each closure.
6. Destination: the lost demand reappears in particular occupations instead of in proportion to size.
   A known shock by destination, and the amount of demand that the data place at two destinations.

Steps 2 and 4 also hold the checks asked for in review: the two adjustment speeds varied separately with
the shock size re-estimated, a start with the observed number of vacancies, the rest point of each
network, and the parts of the difference in fit between the two closures.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_analysis as ra  # noqa: E402  (also puts the package on the path and switches JAX to 64-bit floats)

from occmob import aishock, inference  # noqa: E402

OUT = ra.OUT
CLOSURES = (("reallocation", 1.0), ("displacement", 0.0))
ADJUSTMENT = {"Slower adjustment": 0.30, "Faster adjustment": 0.95}   # both adjustment speeds set to this value
SPEED_GRID = (0.16, 0.50, 0.95)                                        # each adjustment speed separately
SIGMA_U, S_RW = 0.0015, 0.01                                           # as in occmob.aishock.fit_index
OTHER_EXPOSURES = {"Exposure: Eloundou et al., GPT-4 rating": "eloundou_gpt4", "Exposure: Eloundou et al., human rating": "eloundou_human"}


def main():
    clock = time.time()
    tick = lambda msg: print(f"[{time.time() - clock:6.0f} s] {msg}", flush=True)
    panel, expo, agg, A, theta = ra.load()
    P = ra.prepare(panel, expo, agg, A, theta)
    res = json.loads((OUT / "analysis.json").read_text())
    cal = json.loads((OUT / "calibration.json").read_text())
    stored = pd.read_csv(OUT / "spillover.csv", float_precision="round_trip")
    draws = pd.read_csv(OUT / "posterior_draws.csv", float_precision="round_trip")
    mode = np.array([res["headline"]["params_mode"][k] for k in inference.NAMES])
    lam = mode[3]
    k_lo, k_mid, k_hi = (float(np.quantile(draws.kappa.values, p)) for p in (0.025, 0.5, 0.975))
    main_rows = stored[(stored.scenario == "upper bound (97.5%)") & (stored.network == "omn")].set_index("closure")
    assert abs(k_hi - main_rows.kappa.iloc[0]) < 1e-12, "posterior draws and spillover.csv come from different runs"

    x_main = expo[ra.EXPOSURES["aei"]].values
    xbar = float(np.average(x_main, weights=P["e_init"]))
    q = ra.quintiles(x_main, P["e_init"])
    m26 = np.asarray(ra.year_mask(2026))
    avg = lambda arr: (m26[:, None] * np.asarray(arr)).sum(axis=0) / m26.sum()
    rmse = lambda u_fit: float(100 * np.sqrt(np.mean((np.asarray(u_fit) - P["u_obs"])[1:] ** 2)))
    a0, u0, _, _ = ra.demand_index(P)
    cfg = ra.make_cfg(P, x_main, a=a0)
    base = aishock.run(cfg, 0.0, trend_scale=lam)
    rows, info = [], {"kappa": {"q025": k_lo, "q50": k_mid, "q975": k_hi}}

    def add(check, variant, closure, kappa, out, **extra):
        rows.append(dict(check=check, variant=variant, closure=closure, kappa=kappa, **extra, **out))

    # 1. closure: share of the lost demand that reappears in other occupations
    for r in (0.0, 0.25, 0.5, 0.75, 1.0):
        add("closure", f"{r:.2f}", "partial" if 0 < r < 1 else ("reallocation" if r == 1 else "displacement"), k_hi,
            ra.shock_outcomes(P, cfg, k_hi, lam, x_main, q, base=base, replaced=r), replaced=r)
    gap = max(abs(rows[i][k] - main_rows.loc[c, k]) for i, c in ((0, "displacement"), (4, "reallocation"))
              for k in ("agg_du_pp", "did_u_slope_pp", "did_implied_kappa", "agg_dltu_pp"))
    assert gap < 1e-8, f"the end points do not reproduce the main experiment (largest gap {gap:.1e})"
    lost = avg(aishock.demand_path(cfg["a"], cfg["d_base"], lam * cfg["g"], cfg["x"], 0.0, cfg["ramp"])
               - aishock.demand_path(cfg["a"], cfg["d_base"], lam * cfg["g"], cfg["x"], k_hi, cfg["ramp"], replaced=0.0))
    lf = P["e_init"] + P["u_init"]
    info["least_exposed_three_fifths"] = dict(share_of_lost_demand=float(lost[q <= 3].sum() / lost.sum()), share_of_labour_force=float(lf[q <= 3].sum() / lf.sum()),
                                              share_of_employment=float(P["e_init"][q <= 3].sum() / P["e_init"].sum()),
                                              share_of_extra_unemployed=float(rows[0]["low_exposure_share_of_extra_unemployed"]))
    info["most_exposed_fifth_share_of_lost_demand"] = float(lost[q == 5].sum() / lost.sum())
    tick(f"closure done (end points reproduce the main experiment to {gap:.0e})")

    # 2. model parameters: published values, and slower and faster adjustment of employment to demand
    variants = [("Calibrated parameters (baseline)", theta), ("Published parameters", np.array(cal["theta_published"]))]
    variants += [(name, np.array([theta[0], theta[1], gam, gam])) for name, gam in ADJUSTMENT.items()]
    for name, th in variants:
        a_th, u_th, _, _ = ra.demand_index(P, theta=th)
        c = ra.make_cfg(P, x_main, a=a_th, theta=th)
        b = aishock.run(c, 0.0, trend_scale=lam)
        for clo, r in CLOSURES:
            add("parameters", name, clo, k_hi, ra.shock_outcomes(P, c, k_hi, lam, x_main, q, base=b, replaced=r),
                gamma_u=float(th[2]), gamma_v=float(th[3]), rmse_u_pp=rmse(u_th))
        tick(f"parameters: {name}")

    # the two adjustment speeds varied separately, with the demand index and the shock size estimated again each time
    obs = ra.make_obs(P)
    info["speeds"] = []
    for gu in SPEED_GRID:
        for gv in SPEED_GRID:
            th = np.array([theta[0], theta[1], gu, gv])
            a_th, u_th, _, _ = ra.demand_index(P, theta=th)
            c = ra.make_cfg(P, x_main, a=a_th, theta=th)
            m_th, C_th = inference.fit_map(c, obs, init=mode)
            b = aishock.run(c, 0.0, trend_scale=lam)
            out = {clo: ra.shock_outcomes(P, c, k_hi, lam, x_main, q, base=b, replaced=r) for clo, r in CLOSURES}
            for clo, r in CLOSURES:
                add("speeds", f"{gu:.2f}/{gv:.2f}", clo, k_hi, out[clo], gamma_u=gu, gamma_v=gv, rmse_u_pp=rmse(u_th))
            info["speeds"].append(dict(gamma_u=gu, gamma_v=gv, rmse_u_pp=rmse(u_th), kappa=float(m_th[0]), sd=float(np.sqrt(C_th[0, 0])),
                                       effect_displacement_pp=out["displacement"]["agg_du_pp"], effect_reallocation_pp=out["reallocation"]["agg_du_pp"],
                                       recovery_reallocation=out["reallocation"]["did_implied_kappa"] / k_hi))
    tick("adjustment speeds varied separately")

    # the rest point of each network, and a start with the observed number of vacancies. The second is not a
    # rest point: the demand index is fitted again, and every effect is measured against its own run without a shock.
    wq = lambda z, qs: [float(v) for v in np.interp(qs, np.cumsum(P["e_init"][np.argsort(z)]) / P["e_init"].sum(), np.sort(z))]
    info["rest_points"] = {net: dict(vacancy_rate=float(Rn["v"].sum() / (Rn["v"].sum() + P["e_init"].sum())), turnover_p10_p50_p90=wq(Rn["m"], [0.1, 0.5, 0.9]))
                           for net, Rn in (("omn", ra.initial_state(P)), ("kn", ra.initial_state(P, "kn")))}
    v_rest = np.asarray(cfg["v_init"])
    scale = P["v_obs"][0] / (1 - P["v_obs"][0]) * P["e_init"].sum() / v_rest.sum()
    cfg_v = dict(cfg, v_init=cfg["v_init"] * scale, d_base=cfg["d_base"] + (scale - 1.0) * cfg["v_init"])
    a_v, u_v, v_v, _ = aishock.fit_index(cfg_v, P["u_obs"])
    cfg_v = dict(cfg_v, a=jnp.asarray(a_v))
    b_v = aishock.run(cfg_v, 0.0, trend_scale=lam)
    for clo, r in CLOSURES:
        add("vacancies", "Start with the observed job openings rate", clo, k_hi, ra.shock_outcomes(P, cfg_v, k_hi, lam, x_main, q, base=b_v, replaced=r), rmse_u_pp=rmse(u_v))
    info["vacancy_start"] = dict(scale=float(scale), vacancy_rate=float(P["v_obs"][0]), rmse_u_pp=rmse(u_v), index_2026=float((m26 * a_v).sum() / m26.sum()),
                                 vacancy_rate_2026=float((m26 * v_v).sum() / m26.sum()))
    tick("rest points and vacancy start done")

    # 3. exposure measure: the same loss of aggregate demand, distributed by another score
    for name, key in OTHER_EXPOSURES.items():
        xv = expo[ra.EXPOSURES[key]].values
        kv = k_hi * xbar / float(np.average(xv, weights=P["e_init"]))
        cv, qv = ra.make_cfg(P, xv, a=a0), ra.quintiles(xv, P["e_init"])
        for clo, r in CLOSURES:
            add("exposure", name, clo, kv, ra.shock_outcomes(P, cv, kv, lam, xv, qv, base=base, replaced=r))
    # why the unemployment regression depends on the measure: how exposure lines up with turnover across occupations
    turnover, u_rate = ra.initial_state(P)["m"], P["u_init"] / lf
    wcorr = lambda a_, b_: float(np.cov(a_, b_, aweights=P["e_init"])[0, 1] / np.sqrt(np.cov(a_, aweights=P["e_init"]) * np.cov(b_, aweights=P["e_init"])))
    # ... and with the part of the rise in unemployment that displacement adds to reallocation, occupation by occupation
    Ub, Eb = avg(base["U"]), avg(base["E"])

    def du_by_occupation(c, kappa, r):
        out = aishock.run(c, kappa, trend_scale=lam, replaced=r)
        Us, Es = avg(out["U"]), avg(out["E"])
        return 100 * (Us / (Us + Es) - Ub / (Ub + Eb))

    info["exposure_measures"] = {}
    for key in ("aei", "eloundou_gpt4", "eloundou_human"):
        xv = expo[ra.EXPOSURES[key]].values
        xb = float(np.average(xv, weights=P["e_init"]))
        cv, kv = ra.make_cfg(P, xv, a=a0), k_hi * xbar / xb
        added = du_by_occupation(cv, kv, 0.0) - du_by_occupation(cv, kv, 1.0)
        info["exposure_measures"][key] = dict(mean=xb, kappa_same_demand_loss=kv, corr_with_turnover=wcorr(xv, turnover), corr_with_unemployment_rate=wcorr(xv, u_rate),
                                              employment_share_with_zero=float(P["e_init"][xv == 0].sum() / P["e_init"].sum()),
                                              added_rise_corr_with_unemployment_rate=wcorr(added, u_rate), added_rise_corr_with_turnover=wcorr(added, turnover),
                                              added_rise_corr_with_exposure=wcorr(added, xv))
    tick("exposure measures done")

    # 4. the data. (a) The shock size estimated under displacement instead of reallocation.
    cfg_d = dict(cfg, replaced=jnp.asarray(0.0))
    m_d, C_d = inference.fit_map(cfg_d, obs, init=mode)
    info["estimate_under_displacement"] = dict(kappa=float(m_d[0]), sd=float(np.sqrt(C_d[0, 0])), params=dict(zip(inference.NAMES, map(float, m_d))),
                                               log_post=float(inference.log_post(jnp.asarray(m_d), cfg_d, obs)),
                                               kappa_reallocation=float(mode[0]), log_post_reallocation=float(inference.log_post(jnp.asarray(mode), cfg, obs)))
    tick(f"estimate under displacement: kappa {m_d[0]:.4f} (sd {np.sqrt(C_d[0, 0]):.4f})")
    # (b) Two worlds with the shock at the upper bound. Each gets the demand index that makes the model
    # follow aggregate unemployment; the other parameters are re-fitted to the cross-section.
    fit, paths = {}, {}
    fit_term = lambda u_fit: float(0.5 * np.sum(((np.asarray(u_fit) - P["u_obs"])[1:] / SIGMA_U) ** 2))          # the two parts of the index fit, as log density
    walk_penalty = lambda a_: float(0.5 * np.sum((np.diff(np.log(np.asarray(a_)), prepend=0.0) / S_RW) ** 2))
    for clo, r in CLOSURES:
        a_c, u_c, _, _ = aishock.fit_index(cfg, P["u_obs"], kappa=k_hi, displacement=(r == 0.0))
        c = dict(ra.make_cfg(P, x_main, a=a_c), replaced=jnp.asarray(r))
        lp, phi = inference.profile_kappa(c, obs, k_hi, mode)
        lp_fixed, _ = inference.profile_kappa(dict(cfg, replaced=jnp.asarray(r)), obs, k_hi, mode)
        paths[clo] = (a_c, np.asarray(aishock.demand_path(jnp.asarray(a_c), cfg["d_base"], cfg["g"], cfg["x"], k_hi, cfg["ramp"], replaced=r)))
        fit[clo] = dict(log_post=lp, log_post_index_not_refitted=lp_fixed, rmse_u_pp=rmse(u_c), index_2026=float((m26 * a_c).sum() / m26.sum()),
                        unemployment_fit=fit_term(u_c), index_penalty=walk_penalty(a_c),
                        true_effect_pp=ra.shock_outcomes(P, c, k_hi, lam, x_main, q, replaced=r)["agg_du_pp"], params=dict(zip(inference.NAMES, map(float, phi))))
    # the exact counterpart: the reallocation world rewritten as displacement, without fitting anything again
    a_r = paths["reallocation"][0]
    shares = np.asarray(aishock.demand_path(jnp.ones(ra.T), cfg["d_base"], cfg["g"], cfg["x"], k_hi, cfg["ramp"], replaced=0.0))
    a_x = a_r * np.asarray(cfg["d_base"]).sum() / shares.sum(axis=1)
    one, two = aishock.run(cfg, k_hi, a=jnp.asarray(a_r)), aishock.run(cfg, k_hi, a=jnp.asarray(a_x), displacement=True)
    info["fit_at_upper_bound"] = dict(**fit, log_post_gap=fit["displacement"]["log_post"] - fit["reallocation"]["log_post"],
                                      log_post_gap_index_not_refitted=fit["displacement"]["log_post_index_not_refitted"] - fit["reallocation"]["log_post_index_not_refitted"],
                                      index_gap_2026_pct=100 * (fit["displacement"]["index_2026"] / fit["reallocation"]["index_2026"] - 1),
                                      rmse_u_pp_no_shock=rmse(u0),
                                      unemployment_fit_gap=fit["displacement"]["unemployment_fit"] - fit["reallocation"]["unemployment_fit"],
                                      index_penalty_gap=fit["displacement"]["index_penalty"] - fit["reallocation"]["index_penalty"],
                                      largest_gap_in_fitted_demand=float(np.max(np.abs(paths["displacement"][1] / paths["reallocation"][1] - 1.0))),
                                      exact_counterpart=dict(largest_gap_in_states=float(max(np.max(np.abs(np.asarray(one[k]) / np.asarray(two[k]) - 1.0)) for k in ("E", "U", "V"))),
                                                             index_penalty=walk_penalty(a_x), index_penalty_gap=walk_penalty(a_x) - fit["reallocation"]["index_penalty"],
                                                             index_2026_gap_pct=float(100 * ((m26 * a_x).sum() / (m26 * a_r).sum() - 1.0))))
    tick(f"fit at the upper bound: log posterior gap {info['fit_at_upper_bound']['log_post_gap']:.3f}")

    # 5. aggregate effects at the ends and the middle of the posterior for the shock size
    for label, kap in (("2.5%", k_lo), ("median", k_mid), ("97.5%", k_hi)):
        for clo, r in CLOSURES:
            add("posterior", label, clo, kap, ra.shock_outcomes(P, cfg, kap, lam, x_main, q, base=base, replaced=r))

    # 6. where the replaced demand goes. Destinations are intensities per unit of occupation size. The first three
    # are tilts (linear in exposure), for which the economy is a reallocation economy with another shock size.
    arrivals = (P["e_init"] * x_main) @ (A - np.diag(np.diag(A)))        # where workers who leave exposed occupations go
    destinations = {"In proportion to size": np.ones_like(x_main), "Tilted towards less exposed occupations": 1.0 - x_main / x_main.max(),
                    "In the exposed occupations themselves": x_main, "In occupations without exposure": (x_main == 0).astype(float),
                    "Where workers from exposed occupations move": arrivals / P["e_init"]}
    d0 = np.asarray(cfg["d_base"])
    Xt = np.column_stack([np.ones_like(x_main), x_main])

    def not_a_tilt(z):
        """Share of the variation of a destination across occupations that is not linear in exposure."""
        b = ra.wls(z, Xt, d0)[0]
        return float(np.average((z - Xt @ b) ** 2, weights=d0) / np.cov(z, aweights=d0, ddof=0))

    xbar_d = float(np.average(x_main, weights=d0))
    info["tilt"] = dict(mean_exposure_demand_weighted=xbar_d, max_exposure=float(x_main.max()),
                        largest_level_factor=float(1.0 + k_hi * xbar_d / (1.0 - xbar_d / x_main.max())))   # denominator of the tilt formula at rho = 1, r = 1
    info["destinations"] = {name: dict(not_a_tilt=not_a_tilt(z) if np.ptp(z) > 0 else 0.0, employment_share=float(P["e_init"][z > 0].sum() / P["e_init"].sum()))
                            for name, z in destinations.items()}
    # the shock size that the data see under a tilt changes a little over time (ramp and trends): its range
    Tt = np.asarray(aishock.demand_path(jnp.ones(ra.T), cfg["d_base"], lam * cfg["g"], cfg["x"], 0.0, cfg["ramp"]))
    rt = np.asarray(cfg["ramp"])
    xb_t = (Tt * x_main).sum(axis=1) / Tt.sum(axis=1)
    info["tilt"]["seen_over_time"] = {}
    for name in ("In proportion to size", "Tilted towards less exposed occupations"):
        zt = (Tt * destinations[name]).sum(axis=1) / Tt.sum(axis=1)
        b0 = 1.0 / zt
        b1 = np.where(name == "In proportion to size", 0.0, -b0 / x_main.max())
        seen = (k_hi * (1 - xb_t * b1) / (1 + k_hi * rt * xb_t * b0))[rt > 0]
        info["tilt"]["seen_over_time"][name] = dict(first=float(seen[0]), last=float(seen[-1]), relative_range=float(seen.max() / seen.min() - 1.0))
    # (a) a known shock at the upper bound, with all or half of the lost demand back at the destination and the rest lost
    for name, z in destinations.items():
        for share in (1.0, 0.5):
            add("destination", name, "displacement", k_hi, ra.shock_outcomes(P, cfg, k_hi, lam, x_main, q, base=base, displacement=True, destination=jnp.asarray(z), added=share * k_hi),
                replaced=share)
    tick("destinations: known shock done")

    # (b) the data: demand removed in proportion to exposure (kappa) and demand added at a destination (psi), estimated
    # together. The aggregate effect when nothing else is replaced comes from draws of the Laplace approximation.
    m26j = jnp.asarray(m26)

    def unemployment_rate(kappa, psi, z):
        out = aishock.run(cfg, kappa, displacement=True, trend_scale=lam, destination=z, added=psi)
        U, E = (m26j[:, None] * out["U"]).sum(), (m26j[:, None] * out["E"]).sum()
        return U / (U + E)

    rate_many = jax.jit(jax.vmap(unemployment_rate, in_axes=(0, 0, None)))
    lp_base = float(inference.log_post(jnp.asarray(mode), cfg, obs))
    for name in ("In occupations without exposure", "Where workers from exposed occupations move"):
        z = jnp.asarray(destinations[name])
        cz = dict(cfg, destination=z)
        m7, C7 = inference.fit_map(cz, obs, init=np.r_[mode, 0.0])
        sub = C7[np.ix_([0, 6], [0, 6])]
        d = np.random.default_rng(0).multivariate_normal(m7[[0, 6]], sub, size=500)
        u_none = float(unemployment_rate(0.0, 0.0, z))
        effect = 100 * (np.asarray(rate_many(jnp.asarray(d[:, 0]), jnp.asarray(d[:, 1]), z)) - u_none)
        info["destinations"][name].update(
            kappa=float(m7[0]), kappa_sd=float(np.sqrt(sub[0, 0])), psi=float(m7[6]), psi_sd=float(np.sqrt(sub[1, 1])), corr=float(sub[0, 1] / np.sqrt(sub[0, 0] * sub[1, 1])),
            net=float(m7[0] - m7[6]), net_sd=float(np.sqrt(sub[0, 0] + sub[1, 1] - 2 * sub[0, 1])), log_post_gain=float(inference.log_post(jnp.asarray(m7), cz, obs)) - lp_base,
            effect_at_mode_pp=float(100 * (unemployment_rate(m7[0], m7[6], z) - u_none)),
            effect_pp=dict(q025=float(np.quantile(effect, 0.025)), q50=float(np.quantile(effect, 0.5)), q975=float(np.quantile(effect, 0.975)), draws=len(effect)))
        tick(f"destination {name}: kappa {m7[0]:.3f} ({np.sqrt(sub[0, 0]):.3f}), psi {m7[6]:.3f} ({np.sqrt(sub[1, 1]):.3f})")

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "spillover_checks.csv", index=False)
    (OUT / "spillover_checks.json").write_text(json.dumps(info, indent=2))
    tick("done")
    return table, info


if __name__ == "__main__":
    table, info = main()
    cols = ["check", "variant", "closure", "replaced", "kappa", "agg_du_pp", "did_u_slope_pp", "did_implied_agg_pp", "did_implied_kappa", "low_exposure_share_of_extra_unemployed"]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(json.dumps(info, indent=2))
