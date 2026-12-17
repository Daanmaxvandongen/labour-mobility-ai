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
    obs = ra.make_obs(P)
    cfg_d = dict(cfg, replaced=jnp.asarray(0.0))
    m_d, C_d = inference.fit_map(cfg_d, obs, init=mode)
    info["estimate_under_displacement"] = dict(kappa=float(m_d[0]), sd=float(np.sqrt(C_d[0, 0])), params=dict(zip(inference.NAMES, map(float, m_d))),
                                               log_post=float(inference.log_post(jnp.asarray(m_d), cfg_d, obs)),
                                               kappa_reallocation=float(mode[0]), log_post_reallocation=float(inference.log_post(jnp.asarray(mode), cfg, obs)))
    tick(f"estimate under displacement: kappa {m_d[0]:.4f} (sd {np.sqrt(C_d[0, 0]):.4f})")
    # (b) Two worlds with the shock at the upper bound. Each gets the demand index that makes the model
    # follow aggregate unemployment; the other parameters are re-fitted to the cross-section.
    fit = {}
    for clo, r in CLOSURES:
        a_c, u_c, _, _ = aishock.fit_index(cfg, P["u_obs"], kappa=k_hi, displacement=(r == 0.0))
        c = dict(ra.make_cfg(P, x_main, a=a_c), replaced=jnp.asarray(r))
        lp, phi = inference.profile_kappa(c, obs, k_hi, mode)
        lp_fixed, _ = inference.profile_kappa(dict(cfg, replaced=jnp.asarray(r)), obs, k_hi, mode)
        fit[clo] = dict(log_post=lp, log_post_index_not_refitted=lp_fixed, rmse_u_pp=rmse(u_c), index_2026=float((m26 * a_c).sum() / m26.sum()),
                        true_effect_pp=ra.shock_outcomes(P, c, k_hi, lam, x_main, q, replaced=r)["agg_du_pp"], params=dict(zip(inference.NAMES, map(float, phi))))
    info["fit_at_upper_bound"] = dict(**fit, log_post_gap=fit["displacement"]["log_post"] - fit["reallocation"]["log_post"],
                                      log_post_gap_index_not_refitted=fit["displacement"]["log_post_index_not_refitted"] - fit["reallocation"]["log_post_index_not_refitted"],
                                      index_gap_2026_pct=100 * (fit["displacement"]["index_2026"] / fit["reallocation"]["index_2026"] - 1),
                                      rmse_u_pp_no_shock=rmse(u0))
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
