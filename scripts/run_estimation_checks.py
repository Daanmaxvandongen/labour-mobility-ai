"""Checks on the estimate of the shock size and on the numbers that describe it.

Usage:  python scripts/run_estimation_checks.py     (after run_analysis.py, run_spillover_checks.py and,
                                                     for the split-sample check, run_mechanism_checks.py)

Writes results/estimation_checks.json, results/estimation_checks.csv and results/estimation_simulation.csv.
About four minutes on two CPU cores, most of it the simulation in step 3.

1. Recovery ratios: one step at a time from the number in Section 5 to those in the spillover tables.
2. Placebo: the same comparison across occupations on 2015 to 2019, before the tools existed.
3. Simulated data at known shock sizes, re-estimated: bias and coverage of the reported intervals.
4. Sampler diagnostics.
5. Occupations with the same exposure: how the grouping into fifths depends on their order.
6. The shock in the units of an actual contrast: the most against the least exposed fifth.
7. The estimate without flagged cells: imputed exposure, small samples, split occupation codes.
8. Residuals of the observation model by sample size, broad occupation group and exposure.
9. The two vintages of the exposure measure.
10. The outcome without October, the month that is missing in 2025.
11. Outcome and pandemic covariate built on separate halves of the 2022 sample.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_analysis as ra  # noqa: E402  (also puts the package on the path and switches JAX to 64-bit floats)

from occmob import aishock, inference  # noqa: E402

OUT = ra.OUT
TRUTHS, N_SIM = (-0.10, 0.0, 0.10, 0.20), 50


def main():
    clock = time.time()
    tick = lambda msg: print(f"[{time.time() - clock:6.0f} s] {msg}", flush=True)
    rng = np.random.default_rng(7)
    panel, expo, agg, A, theta = ra.load()
    P = ra.prepare(panel, expo, agg, A, theta)
    res = json.loads((OUT / "analysis.json").read_text())
    draws = pd.read_csv(OUT / "posterior_draws.csv", float_precision="round_trip")
    spill = pd.read_csv(OUT / "spillover.csv", float_precision="round_trip")
    mode = np.array([res["headline"]["params_mode"][k] for k in inference.NAMES])
    k_hi = float(np.quantile(draws.kappa.values, 0.975))
    x = expo[ra.EXPOSURES["aei"]].values
    codes = P["codes"]
    q = ra.quintiles(x, P["e_init"])
    keep = np.asarray(P["keep"]) > 0
    mask = ra.year_mask(2026)
    m26 = np.asarray(mask)
    ramp26 = float((m26 * ra.ramp()).sum() / m26.sum())
    years26 = float((m26 * np.arange(ra.T)).sum() / m26.sum() / ra.STEPS_PER_YEAR)
    a0 = ra.demand_index(P)[0]
    cfg, obs = ra.make_cfg(P, x, a=a0), ra.make_obs(P)
    var = np.exp(mode[4]) / np.maximum(P["n"], 1.0) + np.exp(2 * mode[5])     # observation variance at the mode
    prec = 1.0 / var
    ones = lambda k: np.ones(k)
    info, rows = {}, []

    def estimate(label, cfg_, obs_, **extra):
        m, C = inference.fit_map(cfg_, obs_, init=mode)
        w = np.asarray(obs_["w"]) > 0
        rows.append(dict(check=label, kappa=float(m[0]), sd=float(np.sqrt(C[0, 0])), rho=float(m[2]), lam=float(m[3]), occupations=int(w.sum()),
                         employment_share=float(P["e_init"][w].sum() / P["e_init"].sum()), **extra))
        return m, C

    # 1. recovery ratios, one change at a time
    def slope(f, sample, weights):
        return float(ra.wls(f[sample], np.column_stack([ones(sample.sum()), x[sample]]), weights[sample])[0][1])

    cfg_nt = ra.make_cfg(P, x, trend=False, a=a0)
    change = lambda c, k, lam=1.0, **kw: np.asarray(aishock.log_change(c, k, mask, trend_scale=lam, **kw)) - np.asarray(aishock.log_change(c, 0.0, mask, trend_scale=lam))
    everyone = np.ones(len(x), bool)
    steps = [("Section 5: shock of 0.10, no trends, occupations in the likelihood, precision weights", change(cfg_nt, 0.10), 0.10, keep, prec),
             ("... for a very small shock (the local slope)", change(cfg_nt, 0.001), 0.001, keep, prec),
             ("... for the shock at the upper bound", change(cfg_nt, k_hi), k_hi, keep, prec),
             ("... with the estimated trends", change(cfg, k_hi, mode[3]), k_hi, keep, prec),
             ("... over all 464 occupations", change(cfg, k_hi, mode[3]), k_hi, everyone, prec),
             ("... with employment weights (Table 8, all demand replaced)", change(cfg, k_hi, mode[3]), k_hi, everyone, P["e_init"]),
             ("... with no demand replaced (Table 8)", change(cfg, k_hi, mode[3], displacement=True), k_hi, everyone, P["e_init"])]
    info["recovery_bridge"] = [dict(step=name, kappa=k, ratio=-slope(f, s, w) / (k * ramp26)) for name, f, k, s, w in steps]
    stored = spill[(spill.scenario == "upper bound (97.5%)") & (spill.network == "omn")].set_index("closure")
    assert abs(info["recovery_bridge"][0]["ratio"] - res["pass_through"]["ratio"][1]) < 1e-9
    for i, clo in ((5, "reallocation"), (6, "displacement")):
        assert abs(info["recovery_bridge"][i]["ratio"] - stored.loc[clo, "did_implied_kappa"] / k_hi) < 1e-6, clo
    tick("recovery ratios: " + ", ".join(f"{r['ratio']:.3f}" for r in info["recovery_bridge"]))

    # 2. placebo on 2015 to 2019, the four years before the pandemic, same months and same comparison
    wide = lambda col: panel.pivot(index="date", columns="model", values=col)[codes]
    emp, n_emp = P["emp"], wide("n_emp")
    months = P["months"]
    m19, m15 = months(2019), [pd.Timestamp(2015, d.month, 1) for d in months(2019)]
    y_pl = np.log(np.maximum(emp.loc[m19].mean().values, 100.0) / np.maximum(emp.loc[m15].mean().values, 100.0))
    n_pl = pd.concat([n_emp.loc[m15], n_emp.loc[m19]]).mean().values
    keep_pl = n_pl >= 10
    prec_pl = 1.0 / (np.exp(mode[4]) / np.maximum(n_pl, 1.0) + np.exp(2 * mode[5]))
    X1 = lambda s: np.column_stack([ones(s.sum()), x[s]])
    b_pl, se_pl = ra.wls(y_pl[keep_pl], X1(keep_pl), prec_pl[keep_pl])
    b_ple, se_ple = ra.wls(y_pl[keep_pl], X1(keep_pl), emp.loc[m15].mean().values[keep_pl])
    b_26, se_26 = ra.wls(P["y"][2026][keep], X1(keep), prec[keep])                    # the same regression on 2022 to 2026, no controls
    b_g, se_g = ra.wls((4.0 * P["g"])[keep], X1(keep), prec[keep])                    # four years of the shrunk pre-period trend
    info["placebo_2015_2019"] = dict(slope=float(b_pl[1]), se=float(se_pl[1]), slope_employment_weights=float(b_ple[1]), se_employment_weights=float(se_ple[1]),
                                     occupations=int(keep_pl.sum()), same_regression_2022_2026=dict(slope=float(b_26[1]), se=float(se_26[1])),
                                     trend_over_four_years=dict(slope=float(b_g[1]), se=float(se_g[1])),
                                     with_controls_2022_2026=dict(slope=res["reduced_form"]["precision_weights"]["beta"], se=res["reduced_form"]["precision_weights"]["se"]))
    tick(f"placebo slope {b_pl[1]:.3f} ({se_pl[1]:.3f}); same regression 2022 to 2026 {b_26[1]:.3f} ({se_26[1]:.3f})")

    # 4. sampler diagnostics (eight chains of 5,000 draws, stored step by step)
    chains = draws.values.reshape(-1, 8, draws.shape[1])
    info["sampler"] = inference.diagnostics(chains)

    # 5. occupations with the same exposure (mostly zero): reorder them at random and regroup
    U, E = P["unemp"], P["emp"]
    tot = lambda frame, idx: frame.loc[idx].sum().values
    u22, e22, u26, e26 = tot(U, P["base"]), tot(E, P["base"]), tot(U, months(2026)), tot(E, months(2026))
    sim = aishock.run(cfg, float(mode[0]), trend_scale=mode[3])
    avg = lambda arr: (m26[:, None] * np.asarray(arr)).sum(axis=0) / m26.sum()
    Us, Es = avg(sim["U"]), avg(sim["E"])

    def contrasts(groups, hi=5, lo=1):
        r = lambda u, e, j: 100 * u[groups == j].sum() / (u[groups == j].sum() + e[groups == j].sum())
        o = (r(u26, e26, hi) - r(u22, e22, hi)) - (r(u26, e26, lo) - r(u22, e22, lo))
        m = (r(Us, Es, hi) - r(P["u_init"], P["e_init"], hi)) - (r(Us, Es, lo) - r(P["u_init"], P["e_init"], lo))
        return o, m

    orders = [ra.quintiles(x + np.where(x == 0, 1e-12 * rng.random(len(x)), 0.0), P["e_init"]) for _ in range(200)]
    tie = np.array([contrasts(g) for g in orders])
    o0, mdl0 = contrasts(q)
    info["ties"] = dict(employment_share_with_zero_exposure=float(P["e_init"][x == 0].sum() / P["e_init"].sum()), baseline=dict(observed=o0, model=mdl0),
                        observed_contrast_range=[float(tie[:, 0].min()), float(tie[:, 0].max())], model_contrast_range=[float(tie[:, 1].min()), float(tie[:, 1].max())],
                        gap_range=[float((tie[:, 0] - tie[:, 1]).min()), float((tie[:, 0] - tie[:, 1]).max())], orders=len(tie))
    # the same for the experiment of Section 6: a shock at the upper bound with no demand replaced
    base_run, lost_run = aishock.run(cfg, 0.0, trend_scale=mode[3]), aishock.run(cfg, k_hi, displacement=True, trend_scale=mode[3])
    Ub, Eb, Ud, Ed = avg(base_run["U"]), avg(base_run["E"]), avg(lost_run["U"]), avg(lost_run["E"])

    def rise(s):
        return float(100 * (Ud[s].sum() / (Ud[s].sum() + Ed[s].sum()) - Ub[s].sum() / (Ub[s].sum() + Eb[s].sum())))

    stored_d = spill[(spill.scenario == "upper bound (97.5%)") & (spill.network == "omn") & (spill.closure == "displacement")].iloc[0]
    assert abs(rise(q == 1) - stored_d.du_q1) < 1e-6 and abs(rise(q == 5) - stored_d.du_q5) < 1e-6
    gz = ra.groups_with_zero_together(x, P["e_init"])
    first, second = np.array([rise(g == 1) for g in orders]), np.array([rise(g == 2) for g in orders])
    info["ties"]["no_demand_replaced"] = dict(
        least_exposed_fifth=rise(q == 1), second_fifth=rise(q == 2), most_exposed_fifth=rise(q == 5),
        least_exposed_fifth_range=[float(first.min()), float(first.max())], second_fifth_range=[float(second.min()), float(second.max())],
        occupations_without_exposure=rise(gz == 1), most_exposed_part_of_the_rest=rise(gz == 5),
        least_exposed_three_fifths_same_in_every_order=bool(all(((g <= 3) == (q <= 3)).all() for g in orders)))

    # 6. the shock as the gap in demand between the most and the least exposed fifth, per cent
    xq = np.array([np.average(x[q == j], weights=P["e_init"][q == j]) for j in range(1, 6)])
    gap = 100 * draws.kappa.values * (xq[4] - xq[0]) * ramp26
    gap_by = {}
    for key, col in ra.EXPOSURES.items():
        xv = expo[col].values
        qv = ra.quintiles(xv, P["e_init"])
        gap_by[key] = float(np.average(xv[qv == 5], weights=P["e_init"][qv == 5]) - np.average(xv[qv == 1], weights=P["e_init"][qv == 1]))
    info["contrast_scale"] = dict(exposure_gap=float(xq[4] - xq[0]), demand_gap_pct=ra.summarise(gap), demand_gap_pct_at_mode=float(100 * mode[0] * (xq[4] - xq[0]) * ramp26),
                                  exposure_gap_by_measure=gap_by)
    # the prior on the shock size is not bounded: target demand stays positive while kappa is below one over the largest exposure
    info["support"] = dict(kappa_draw_min=float(draws.kappa.min()), kappa_draw_max=float(draws.kappa.max()), kappa_limit=float(1.0 / x.max()),
                           smallest_demand_factor=float(1.0 - draws.kappa.max() * x.max()))

    # 7. the estimate without flagged cells (they stay in the network, they leave the likelihood)
    alloc = pd.read_csv(ra.ROOT / "data" / "processed" / "occ2018_to_model_shares.csv").dropna(subset=["model"])
    feeds = alloc.groupby("occ2018").model.nunique()
    split_codes = alloc[alloc.occ2018.isin(feeds[feeds > 1].index)]          # codes that feed more than one model occupation
    flags = {"Without occupations with imputed exposure": expo[ra.EXPOSURES["aei"] + "_imputed"].values.astype(bool),
             "Without cells of fewer than 20 sampled workers": P["n"] < 20,
             "Without occupations fed by a split 2018 code": np.isin(codes, split_codes.model.astype(int).unique())}
    estimate("Baseline", cfg, obs)
    for name, flag in flags.items():
        estimate(name, cfg, dict(obs, w=jnp.asarray((keep & ~flag).astype(float))), flagged=int((keep & flag).sum()))
    info["flags"] = dict(split_2018_codes=int(split_codes.occ2018.nunique()), occupations_fed_by_them=int(flags["Without occupations fed by a split 2018 code"].sum()),
                         imputed=int(flags["Without occupations with imputed exposure"].sum()))
    tick("flagged cells done")

    # 8. residuals of the observation model
    fit = np.asarray(aishock.log_change(cfg, float(mode[0]), mask, trend_scale=mode[3])) + mode[1] + mode[2] * P["covid"]
    z = ((P["y"][2026] - fit) / np.sqrt(var))[keep]
    broad = expo["classification"].values[keep]
    size = pd.qcut(P["n"][keep], 3, labels=["small", "medium", "large"]).astype(str)
    table = lambda g: {str(k): dict(mean=float(z[g == k].mean()), mean_square=float((z[g == k] ** 2).mean()), occupations=int((g == k).sum())) for k in pd.unique(g)}
    between = lambda g, v: sum((g == k).sum() * (v[g == k].mean() - v.mean()) ** 2 for k in pd.unique(g))
    stat = between(broad, z)
    perm = np.array([between(broad, rng.permutation(z)) for _ in range(2000)])
    Xr = np.column_stack([ones(keep.sum()), x[keep], (P["g"] * years26)[keep], P["covid"][keep]])
    dummies = pd.get_dummies(broad, drop_first=True).values.astype(float)
    b_fe, se_fe = ra.wls(P["y"][2026][keep], np.column_stack([Xr, dummies]), prec[keep])
    info["residuals"] = dict(overall_mean_square=float((z ** 2).mean()), by_sample_size=table(size), by_broad_group=table(broad), by_exposure_group=table(q[keep].astype(str)),
                             broad_group_effects=dict(between_group_sum_of_squares=float(stat), permutation_p_value=float((perm >= stat).mean()), groups=int(len(pd.unique(broad)))),
                             reduced_form_with_broad_group_effects=dict(slope=float(b_fe[1]), se=float(se_fe[1])),
                             reduced_form=dict(slope=res["reduced_form"]["precision_weights"]["beta"], se=res["reduced_form"]["precision_weights"]["se"]))

    # 9. the two vintages of the exposure measure
    x_mar = expo[ra.EXPOSURES["aei_mar"]].values
    rank = lambda v: pd.Series(v).rank().values
    wc = lambda a_, b_: float(np.cov(a_, b_, aweights=P["e_init"])[0, 1] / np.sqrt(np.cov(a_, aweights=P["e_init"]) * np.cov(b_, aweights=P["e_init"])))
    info["vintages"] = dict(correlation=wc(x_mar, x), rank_correlation=wc(rank(x_mar), rank(x)), mean_march=float(np.average(x_mar, weights=P["e_init"])),
                            mean_december=float(np.average(x, weights=P["e_init"])), zero_share_march=float(P["e_init"][x_mar == 0].sum() / P["e_init"].sum()))

    # 10. the outcome without October (there is no file for October 2025, so the 2025 outcome has ten months)
    no_oct = [d for d in months(2026) if d.month != 10]
    y_alt = np.log(np.maximum(emp.loc[no_oct].mean().values, 100.0) / np.maximum(emp.loc[[pd.Timestamp(2022, d.month, 1) for d in no_oct]].mean().values, 100.0))
    estimate("Outcome 2026 without October", cfg, dict(obs, y=jnp.asarray(y_alt)))
    info["months_in_outcome"] = {str(k): int(v) for k, v in P["n_months"].items()}

    # 11. outcome and pandemic covariate from separate halves of the 2022 sample
    half_file = OUT / "split_sample_2022.csv"
    if half_file.exists():
        half = pd.read_csv(half_file).set_index("model").loc[codes]
        ann = emp.groupby(emp.index.year).mean()
        share19 = (ann.loc[2019] / ann.loc[2019].sum()).values
        y_s = np.log(np.maximum(emp.loc[months(2026)].mean().values, 100.0) / np.maximum(half.emp_a.values, 100.0))
        c_s = np.log(np.maximum(half.emp_b.values, 100.0) / np.maximum(half.emp_b.values, 100.0).sum() / np.maximum(share19, 1e-7)) - 3.0 * P["g"]
        n_s = (n_emp.loc[P["base"]].mean().values / 2 + n_emp.loc[months(2026)].mean().values) / 2
        estimate("Outcome and covariate from separate halves of 2022", cfg, dict(obs, y=jnp.asarray(y_s), c=jnp.asarray(c_s), n=jnp.asarray(np.maximum(n_s, 1.0))))
    tick("re-estimates done")

    # 3. simulated data at known shock sizes, re-estimated with the full estimation step
    sims = []
    for kt in TRUTHS:
        f = np.asarray(aishock.log_change(cfg, kt, mask, trend_scale=mode[3])) + mode[1] + mode[2] * P["covid"]
        for r in range(N_SIM):
            y = f + rng.normal(0.0, np.sqrt(var))
            try:
                m, C = inference.fit_map(cfg, dict(obs, y=jnp.asarray(y)), init=mode, steps=50)
                ok = bool(np.all(np.isfinite(m)) and C[0, 0] > 0)
            except Exception:                                     # a failed fit is counted, not hidden
                m, C, ok = np.full(6, np.nan), np.full((6, 6), np.nan), False
            sims.append(dict(truth=kt, estimate=float(m[0]), sd=float(np.sqrt(C[0, 0])) if ok else np.nan, ok=ok))
        tick(f"simulation at {kt:+.2f} done")
    sims = pd.DataFrame(sims)
    sims["covered"] = (sims.estimate - sims.truth).abs() <= 1.96 * sims.sd
    info["simulation"] = {f"{kt:+.2f}": dict(mean_estimate=float(g.estimate.mean()), bias=float(g.estimate.mean() - kt), sd_of_estimates=float(g.estimate.std(ddof=1)),
                                             mean_reported_sd=float(g.sd.mean()), coverage=float(g.covered.mean()), failures=int((~g.ok).sum()), replications=int(len(g)))
                          for kt, g in sims.groupby("truth")}
    info["simulation"]["all"] = dict(coverage=float(sims.covered.mean()), failures=int((~sims.ok).sum()), replications=int(len(sims)),
                                     largest_absolute_bias=float(max(abs(v["bias"]) for v in info["simulation"].values())))
    sims.to_csv(OUT / "estimation_simulation.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "estimation_checks.csv", index=False)
    (OUT / "estimation_checks.json").write_text(json.dumps(info, indent=2))
    tick("done")
    return info, pd.DataFrame(rows)


if __name__ == "__main__":
    info, table = main()
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(json.dumps({k: v for k, v in info.items() if k != "residuals"}, indent=2))
    print(json.dumps(info["residuals"]["broad_group_effects"]), json.dumps(info["residuals"]["reduced_form_with_broad_group_effects"]))
