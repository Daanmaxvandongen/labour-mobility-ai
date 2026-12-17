"""Write the LaTeX tables and the numbers quoted in the paper from the files in results/.

Usage:  python scripts/make_tables.py      (writes paper/generated/*.tex)

Every estimate quoted in the paper is a macro defined in paper/generated/numbers.tex and every
table is read from this folder, so the text cannot drift from the results. The facts about
the construction of the data (Section 3 and Appendix A) come from the build of the panel.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES, GEN = ROOT / "results", ROOT / "paper" / "generated"

from occmob import model as om  # noqa: E402


def f(x, d=2):
    """Fixed-point number with a proper minus sign."""
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.replace("-", "")
    return s.replace("-", r"\ensuremath{-}")


def replication():
    """Largest gap between this package and the published results, relative to the largest published value."""
    orig = ROOT / "data" / "original"
    ref = np.load(ROOT / "tests" / "data" / "reference_2021.npz")
    A = np.genfromtxt(orig / "occupational_mobility_network.csv", delimiter=",")
    e0 = pd.read_csv(orig / "ipums_employment_2016.csv")["IPUMS_CPS_av_monthly_employment_whole_period"].values.astype(float)
    p_auto = pd.read_csv(orig / "ipums_variables.csv")["auto_prob_average"].values
    par = om.Params()
    u0, v0 = par.delta_u * e0, par.delta_v * e0
    d0 = e0 + u0
    auto = om.sigmoid_path(d0, om.restructured_demand(d0, p_auto), t_shock=100, shock_duration=30 * 52 / 6.75)
    cycle = om.cycle_path(d0, 80, 0.065, om.business_cycle_period(par.tau))
    runs = {"auto_omn": om.simulate(e0, u0, v0, auto, A, par, 600), "auto_kn": om.simulate(e0, u0, v0, auto, om.complete_network(len(e0)), par, 600),
            "cycle_omn": om.simulate(e0, u0, v0, cycle, A, par, 600)}
    rows, stats = [], {}
    labels = {"auto_omn": "Automation, mobility network", "auto_kn": "Automation, frictionless network", "cycle_omn": "Business cycle, mobility network"}
    for key, out in runs.items():
        gaps = []
        for var in ("E", "U", "V", "LTU"):
            name = f"{key}_{var}"
            if name in ref:
                gaps.append(float(np.max(np.abs(out[var][ref["steps"]] - ref[name])) / np.max(np.abs(ref[name]))))
            else:
                gaps.append(np.nan)
        rows.append((labels[key], gaps))
        U, E, L = out["U"].sum(axis=1), out["E"].sum(axis=1), out["LTU"].sum(axis=1)
        stats[key] = dict(u_before=100 * U[99] / (U[99] + E[99]), u_peak=100 * np.max(U / (U + E)), ltu_before=100 * L[99] / (U[99] + E[99]), ltu_peak=100 * np.max(L / (U + E)))
    sci = lambda g: "n.a." if np.isnan(g) else f"${g:.1e}".replace("e-", r"\times 10^{-").replace("{-0", "{-") + "}$"
    lines = [r"\begin{tabular}{lcccc}", r"\toprule", r" & Employment & Unemployment & Vacancies & Long-term unemp. \\", r"\midrule"]
    lines += [f"{lab} & " + " & ".join(sci(g) for g in gaps) + r" \\" for lab, gaps in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_replication.tex").write_text("\n".join(lines) + "\n")
    return stats, max(g for _, gaps in rows for g in gaps if not np.isnan(g))


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    cal = json.loads((RES / "calibration.json").read_text())
    res = json.loads((RES / "analysis.json").read_text())
    rob = pd.read_csv(RES / "robustness.csv")
    sp = pd.read_csv(RES / "spillover.csv")
    draws = pd.read_csv(RES / "posterior_draws.csv")
    ec = json.loads((RES / "estimation_checks.json").read_text())
    ect = pd.read_csv(RES / "estimation_checks.csv")
    mech = json.loads((RES / "mechanism.json").read_text())
    mu = pd.read_csv(RES / "mechanism_unemployment.csv")
    mf = pd.read_csv(RES / "mechanism_flows.csv")
    N = {}
    sci = lambda v: f"{v:.0e}".replace("e-", r" \times 10^{-").replace("{-0", "{-") + "}"
    both = lambda v, s_, d=2: f"{f(v, d)} ({f(s_, d)})"

    # exposure data
    expo = pd.read_csv(ROOT / "data" / "processed" / "exposure_by_model_occ.csv")
    w22 = expo.emp_2022.values
    N["zeroShare"] = f(100 * w22[expo.aei_2026_12.values == 0].sum() / w22.sum(), 0)
    N["coverShare"] = f(100 * w22[~expo.aei_2026_12_imputed.values].sum() / w22.sum(), 1)
    N["nImputed"] = str(int(expo.aei_2026_12_imputed.sum()))
    N["corrExposure"] = f(np.corrcoef(expo.eloundou_gpt4_beta, expo.aei_2026_12)[0, 1], 2)
    N["corrVintage"] = f(np.corrcoef(expo.aei_2026_03, expo.aei_2026_12)[0, 1], 2)
    N["xbarEloundou"] = f(np.average(expo.eloundou_gpt4_beta, weights=w22), 2)

    # replication
    stats, worst = replication()
    N["replWorst"] = f"{worst:.0e}".replace("e-", r" \times 10^{-").replace("{-0", "{-") + "}"
    N["replUBefore"], N["replUPeak"] = f(stats["auto_omn"]["u_before"]), f(stats["auto_omn"]["u_peak"])
    N["replLtuBefore"], N["replLtuPeak"] = f(stats["auto_omn"]["ltu_before"]), f(stats["auto_omn"]["ltu_peak"])
    N["replKnBefore"], N["replKnPeak"] = f(stats["auto_kn"]["u_before"]), f(stats["auto_kn"]["u_peak"])

    # calibration
    names = [r"$\delta_u$, spontaneous separation rate", r"$\delta_v$, spontaneous vacancy rate", r"$\gamma_u$, adjustment speed of separations", r"$\gamma_v$, adjustment speed of vacancies"]
    lines = [r"\begin{tabular}{lccc}", r"\toprule", r"Parameter & Published & Estimate & Std.\ dev. \\", r"\midrule"]
    for nm, pub, est, sd in zip(names, cal["theta_published"], cal["theta"], cal["theta_sd"]):
        d = 4 if est < 0.1 else 2
        lines.append(f"{nm} & {pub:.{3 if pub < 0.1 else 2}f} & {est:.{d}f} & {sd:.{d}f} \\\\")
    lines += [r"\midrule", f"RMSE unemployment rate (pp) & {cal['rmse_pp_published_theta']['u']:.2f} & {cal['rmse_pp']['u']:.2f} & \\\\",
              f"RMSE job openings rate (pp) & {cal['rmse_pp_published_theta']['v']:.2f} & {cal['rmse_pp']['v']:.2f} & \\\\", r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_calibration.tex").write_text("\n".join(lines) + "\n")
    for k, nm in zip(("deltaU", "deltaV", "gammaU", "gammaV"), range(4)):
        N[k] = f(cal["theta"][nm], 4 if nm < 2 else 2)
        N[k + "Sd"] = f(cal["theta_sd"][nm], 4 if nm < 2 else 2)
    N["calRmseU"], N["calRmseV"] = f(cal["rmse_pp"]["u"]), f(cal["rmse_pp"]["v"])
    N["calRmseUPub"], N["calRmseVPub"] = f(cal["rmse_pp_published_theta"]["u"]), f(cal["rmse_pp_published_theta"]["v"])
    N["calSteps"] = str(cal["n_steps"])

    # headline estimates
    h = res["headline"]
    q = lambda p: float(np.quantile(draws.kappa, p))
    lines = [r"\begin{tabular}{lcccc}", r"\toprule", r"Estimator & Mean & Std.\ dev. & 2.5\% & 97.5\% \\", r"\midrule",
             f"Laplace approximation at the mode & {f(h['laplace']['mean'], 3)} & {f(h['laplace']['sd'], 3)} & {f(h['laplace']['mean'] - 1.96 * h['laplace']['sd'], 3)} & {f(h['laplace']['mean'] + 1.96 * h['laplace']['sd'], 3)} \\\\",
             f"Variational inference, full-rank Gaussian & {f(h['vi']['mean'], 3)} & {f(h['vi']['sd'], 3)} & {f(h['vi']['mean'] - 1.96 * h['vi']['sd'], 3)} & {f(h['vi']['mean'] + 1.96 * h['vi']['sd'], 3)} \\\\",
             f"Random-walk Metropolis & {f(h['mcmc']['mean'], 3)} & {f(h['mcmc']['sd'], 3)} & {f(h['mcmc']['q025'], 3)} & {f(h['mcmc']['q975'], 3)} \\\\",
             r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_estimates.tex").write_text("\n".join(lines) + "\n")
    xbar, ramp = res["mean_exposure"], res["ramp_2026"]
    N.update(kappaMode=f(h["laplace"]["mean"], 3), kappaSd=f(h["laplace"]["sd"], 3), kappaVi=f(h["vi"]["mean"], 3), kappaViSd=f(h["vi"]["sd"], 3),
             kappaMcmc=f(h["mcmc"]["mean"], 3), kappaMcmcSd=f(h["mcmc"]["sd"], 3), kappaLo=f(h["mcmc"]["q025"], 2), kappaHi=f(h["mcmc"]["q975"], 2),
             kappaMed=f(h["mcmc"]["q50"], 2), probPos=f(100 * h["prob_kappa_positive"], 0), accRate=f(100 * h["mcmc_acceptance"], 0),
             rhatMax=f(max(h["mcmc_r_hat"].values()), 3), nDraws=f"{h['mcmc_draws']:,}",
             lamMode=f(h["params_mode"]["lam"], 2), lamSd=f(h["params_sd"]["lam"], 2), rhoMode=f(h["params_mode"]["rho"], 2), rhoSd=f(h["params_sd"]["rho"], 2),
             omegaMode=f(np.exp(h["params_mode"]["log_omega"]), 3), czeroMode=f(np.exp(h["params_mode"]["log_c0"]), 2),
             xbar=f(xbar, 3), rampOutcome=f(ramp, 2), yearsOutcome=f(res["years_2026"], 1),
             hoursMed=f(100 * h["mcmc"]["q50"] * xbar * ramp, 1), hoursHi=f(100 * h["mcmc"]["q975"] * xbar * ramp, 1), hoursLo=f(100 * h["mcmc"]["q025"] * xbar * ramp, 1),
             topQuintileX=f(res["exposure_by_quintile"]["5"], 2), topQuintileHi=f(100 * h["mcmc"]["q975"] * res["exposure_by_quintile"]["5"] * ramp, 1),
             nOcc=str(res["n_occupations"]), nLik=str(res["n_occupations_in_likelihood"]), shareLik=f(100 * res["employment_share_in_likelihood"], 1),
             aggRmseU=f(res["aggregate_rmse_pp"]["u"]), aggRmseV=f(res["aggregate_rmse_pp"]["v"]), outcomeSd=f(100 * res["outcome_sd"]["2026"], 1),
             outcomeSdFirst=f(100 * res["outcome_sd"]["2023"], 1))

    rp = res["rest_point"]
    N.update(restVac=f(100 * rp["vacancy_rate"], 1), restVacData=f(100 * rp["vacancy_rate_data"], 1), restU=f(100 * rp["unemployment_rate"], 1),
             restDrift=f"{rp['max_drift']:.0e}".replace("e-", r" \times 10^{-").replace("{-0", "{-") + "}",
             turnoverLo=f(rp["turnover_p10_p50_p90"][0], 2), turnoverMed=f(rp["turnover_p10_p50_p90"][1], 2), turnoverHi=f(rp["turnover_p10_p50_p90"][2], 2),
             aggRmseVLast=f(res["aggregate_rmse_pp"]["v_last_year"]))

    # reduced form and pass-through
    rf, pt = res["reduced_form"], res["pass_through"]
    N.update(rfBeta=f(rf["precision_weights"]["beta"], 3), rfSe=f(rf["precision_weights"]["se"], 3), rfBetaEmp=f(rf["employment_weights"]["beta"], 3),
             rfSeEmp=f(rf["employment_weights"]["se"], 3), naiveKappa=f(rf["naive_kappa"], 3), naiveKappaSe=f(rf["naive_kappa_se"], 3),
             passThrough=f(pt["ratio"][1], 2), passThroughLo=f(min(pt["ratio"]), 2), passThroughHi=f(max(pt["ratio"]), 2),
             passThroughPub=f(res["pass_through_published_theta"], 2), passThroughKn=f(res["pass_through_frictionless"], 2),
             passShort=f(100 * (1 - pt["ratio"][1]), 0), passShortPub=f(100 * (1 - res["pass_through_published_theta"]), 0))

    # robustness table. The last two columns give the shift on common scales: the demand that the shock
    # removes before any of it is replaced, in the aggregate and between the most and least exposed fifths.
    gaps = ec["contrast_scale"]["exposure_gap_by_measure"]
    measure = lambda v: "aei_mar" if "March" in v else "eloundou_gpt4" if "GPT-4" in v else "eloundou_human" if "human" in v else "aei"
    cell = lambda k, sd_, scale: f"{f(100 * k * scale * ramp, 1)} ({f(100 * sd_ * scale * ramp, 1)})"
    lines = [r"\begin{tabular}{lccccc}", r"\toprule", r" & & & & \multicolumn{2}{c}{Direct shift in demand (\%)} \\", r"\cmidrule(lr){5-6}",
             r"Specification & $\kappa$ & SD & $\bar{x}$ & Aggregate & Fifths, 5 less 1 \\", r"\midrule",
             r"\multicolumn{6}{l}{\textit{Panel A. Exposure, controls, network, outcome year and parameters}} \\"]
    for r in rob.itertuples():
        lines.append(f"{r.variant} & {f(r.kappa, 3)} & {f(r.sd, 3)} & {f(r.mean_exposure, 3)} & {cell(r.kappa, r.sd, r.mean_exposure)} & {cell(r.kappa, r.sd, gaps[measure(r.variant)])} \\\\")
    lab_e = {"Without occupations with imputed exposure": "No imputed exposure scores", "Without cells of fewer than 20 sampled workers": "No cells under 20 workers",
             "Without occupations fed by a split 2018 code": "No split 2018 codes", "Outcome 2026 without October": "Outcome without October",
             "Outcome and covariate from separate halves of 2022": "Outcome, covariate on separate samples"}
    cells = ect[ect.check != "Baseline"]
    assert set(cells.check) == set(lab_e), "a row of estimation_checks.csv has no label"
    lines += [r"\addlinespace", r"\multicolumn{6}{l}{\textit{Panel B. Cells and samples}} \\"]
    for r in cells.itertuples():
        size = "" if r.occupations == res["n_occupations_in_likelihood"] else f" [{r.occupations}; {f(100 * r.employment_share, 1)}\\%]"
        lines.append(f"{lab_e[r.check]}{size} & {f(r.kappa, 3)} & {f(r.sd, 3)} & {f(xbar, 3)} & {cell(r.kappa, r.sd, xbar)} & {cell(r.kappa, r.sd, gaps['aei'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_robustness.tex").write_text("\n".join(lines) + "\n")
    base_e = ect[ect.check == "Baseline"].iloc[0]
    assert abs(base_e.kappa - h["laplace"]["mean"]) < 1e-8, "the checks were not run on the current estimate"
    by = cells.set_index("check")
    for tag, key in (("Imp", "Without occupations with imputed exposure"), ("Small", "Without cells of fewer than 20 sampled workers"),
                     ("Split", "Without occupations fed by a split 2018 code"), ("NoOct", "Outcome 2026 without October"), ("Half", "Outcome and covariate from separate halves of 2022")):
        r = by.loc[key]
        N.update({f"fg{tag}K": f(r.kappa, 3), f"fg{tag}Sd": f(r.sd, 3), f"fg{tag}Occ": str(int(r.occupations)), f"fg{tag}Share": f(100 * r.employment_share, 1),
                  f"fg{tag}Dropped": "" if np.isnan(r.flagged) else str(int(r.flagged))})
    N.update(fgCellMin=f(cells.kappa.min(), 3), fgCellMax=f(cells.kappa.max(), 3), fgHalfRho=f(by.loc["Outcome and covariate from separate halves of 2022"].rho, 2),
             fgSplitCodes=str(ec["flags"]["split_2018_codes"]), fgSplitFed=str(ec["flags"]["occupations_fed_by_them"]))
    cs = ec["contrast_scale"]
    N.update(ctGap=f(cs["exposure_gap"], 2), ctMed=f(cs["demand_gap_pct"]["q50"], 1), ctLo=f(cs["demand_gap_pct"]["q025"], 1), ctHi=f(cs["demand_gap_pct"]["q975"], 1))
    kn = rob[rob.variant == "Frictionless network"].iloc[0]
    N["kappaKn"], N["kappaKnSd"] = f(kn.kappa, 3), f(kn.sd, 3)
    N["robMin"], N["robMax"] = f(rob.kappa.min(), 2), f(rob.kappa.max(), 2)
    N["robHiMax"] = f(rob.hi.max(), 2)
    pub = rob[rob.variant == "Published model parameters"].iloc[0]
    N["kappaPub"], N["kappaPubSd"] = f(pub.kappa, 3), f(pub.sd, 3)

    # backtest
    bw, bc = res["backtest_wrmse"], res["backtest_corr"]
    rows = [("Constant only", bw["constant"], None), ("Regression on pre-period trend and pandemic covariate", bw["controls_regression"], bc["controls_regression"]),
            ("Network model, no exposure shock", bw["model_no_shock"], bc["model_no_shock"]), ("Network model with exposure shock", bw["model_shock"], bc["model_shock"]),
            ("Regression with exposure added", bw["controls_and_exposure_regression"], None)]
    lines = [r"\begin{tabular}{lcc}", r"\toprule", r"Predictor & Weighted RMSE & Correlation \\", r"\midrule"]
    lines += [f"{lab} & {rm:.4f} & {'' if c is None else f(c, 2)} \\\\" for lab, rm, c in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_backtest.tex").write_text("\n".join(lines) + "\n")
    N.update(btConst=f(bw["constant"], 3), btControls=f(bw["controls_regression"], 3), btNoShock=f(bw["model_no_shock"], 3), btShock=f(bw["model_shock"], 3),
             btCorrNoShock=f(bc["model_no_shock"], 2), btCorrControls=f(bc["controls_regression"], 2))

    # exposure groups: employment and unemployment changes, observed and model
    bq, dq, xq = res["backtest_by_quintile"], res["du_by_quintile"], res["exposure_by_quintile"]
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{Employment ($100 \times \Delta \log$)} & \multicolumn{3}{c}{Unemployment rate (change, pp)} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}", r"Group & $\bar{x}$ & Data & Model & Data & Model, no shock & Model, shock \\", r"\midrule"]
    for j in map(str, range(1, 6)):
        lines.append(f"{j} & {f(xq[j], 3)} & {f(bq[j]['obs'], 1)} & {f(bq[j]['shock'], 1)} & {f(dq[j]['obs'], 2)} & {f(dq[j]['model_no_shock'], 2)} & {f(dq[j]['model_shock'], 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_groups.tex").write_text("\n".join(lines) + "\n")

    N.update(duObsTop=f(dq["5"]["obs"], 2), duObsBottom=f(dq["1"]["obs"], 2), duModelTop=f(dq["5"]["model_no_shock"], 2), duModelBottom=f(dq["1"]["model_no_shock"], 2))
    af = pd.read_csv(RES / "aggregate_fit_2022_2026.csv", parse_dates=["date"])
    in26 = (af.date.dt.year == 2026) & (af.date.dt.month <= 11)
    N["uRise"] = f(100 * (af.u_obs[in26].mean() - af.u_obs.iloc[0]), 1)
    N["uStart"], N["uEnd"] = f(100 * af.u_obs.iloc[0], 1), f(100 * af.u_obs[in26].mean(), 1)

    # spillover experiments
    def block(scen):
        out = []
        for net, nlab in (("omn", "Mobility network"), ("kn", "Frictionless")):
            for clo in ("reallocation", "displacement"):
                r = sp[(sp.scenario == scen) & (sp.network == net) & (sp.closure == clo)].iloc[0]
                out.append(f"{nlab}, {clo} & {f(r.agg_du_pp, 2)} & {f(r.did_u_slope_pp, 2)} & {f(r.did_implied_agg_pp, 2)} & {f(r.did_u_intercept_pp, 2)} & {f(r.agg_dltu_pp, 2)} & {f(r.did_implied_kappa, 2)} \\\\")
        return out
    head = [r"\begin{tabular}{lcccccc}", r"\toprule",
            r" & True & \multicolumn{3}{c}{Regression of $\Delta u_i$ on $x_i$} & Long-term & $\hat\kappa$ from \\", r"\cmidrule(lr){3-5}",
            r"Network and closure & $\Delta u$ & Slope & Slope $\times\, \bar{x}$ & Intercept & $\Delta u$ & employment \\", r"\midrule"]
    kap = {s: sp[sp.scenario == s].kappa.iloc[0] for s in sp.scenario.unique()}
    lines = head + [rf"\multicolumn{{7}}{{l}}{{\textit{{Panel A. Shock at the upper bound of the posterior, $\kappa = {kap['upper bound (97.5%)']:.2f}$}}}} \\"] + block("upper bound (97.5%)")
    lines += [r"\addlinespace", r"\multicolumn{7}{l}{\textit{Panel B. Larger illustrative shock, $\kappa = 0.50$}} \\"] + block("illustrative 0.50") + [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_spillover.tex").write_text("\n".join(lines) + "\n")
    pick = lambda scen, net, clo: sp[(sp.scenario == scen) & (sp.network == net) & (sp.closure == clo)].iloc[0]
    for tag, scen in (("Hi", "upper bound (97.5%)"), ("Ill", "illustrative 0.50")):
        r_re, r_di, k_di = pick(scen, "omn", "reallocation"), pick(scen, "omn", "displacement"), pick(scen, "kn", "displacement")
        N.update({f"sp{tag}Kappa": f(r_re.kappa, 2), f"sp{tag}Hours": f(r_di.hours_removed_pct, 1),
                  f"sp{tag}ReU": f(r_re.agg_du_pp, 2), f"sp{tag}DiU": f(r_di.agg_du_pp, 2), f"sp{tag}DiUKn": f(k_di.agg_du_pp, 2),
                  f"sp{tag}ReSlope": f(r_re.did_u_slope_pp, 2), f"sp{tag}DiSlope": f(r_di.did_u_slope_pp, 2),
                  f"sp{tag}ReDid": f(r_re.did_implied_agg_pp, 2), f"sp{tag}DiDid": f(r_di.did_implied_agg_pp, 2),
                  f"sp{tag}DiIntercept": f(r_di.did_u_intercept_pp, 2), f"sp{tag}ReIntercept": f(r_re.did_u_intercept_pp, 2),
                  f"sp{tag}DiLow": f(100 * r_di.low_exposure_share_of_extra_unemployed, 0), f"sp{tag}DiLtu": f(r_di.agg_dltu_pp, 2),
                  f"sp{tag}ReKappaHat": f(r_re.did_implied_kappa, 2), f"sp{tag}DiKappaHat": f(r_di.did_implied_kappa, 2),
                  f"sp{tag}DiE": f(r_di.agg_dloge_pct, 2), f"sp{tag}ReE": f(r_re.agg_dloge_pct, 2),
                  f"sp{tag}DiQone": f(r_di.du_q1, 2), f"sp{tag}DiQfive": f(r_di.du_q5, 2), f"sp{tag}ReQone": f(r_re.du_q1, 2), f"sp{tag}ReQfive": f(r_re.du_q5, 2)})

    # checks on the spillover experiment
    chk = pd.read_csv(RES / "spillover_checks.csv")
    ci = json.loads((RES / "spillover_checks.json").read_text())
    ratio = lambda r: r.did_implied_kappa / r.kappa
    share = lambda r: f(100 * r.low_exposure_share_of_extra_unemployed, 0) if r.closure != "reallocation" else "--"
    line = lambda lab, r: f"{lab} & {f(r.agg_du_pp, 2)} & {f(r.did_u_slope_pp, 2)} & {f(r.did_implied_agg_pp, 2)} & {f(ratio(r), 2)} & {share(r)} \\\\"
    clo = chk[chk.check == "closure"].sort_values("replaced")
    lab_a = {0.0: "None (displacement)", 0.25: "A quarter", 0.5: "Half", 0.75: "Three quarters", 1.0: "All (reallocation)"}
    other = chk[chk.check.isin(["parameters", "vacancies", "exposure"]) & ~chk.variant.str.contains("baseline")]
    other = other.sort_values("check", key=lambda c: c.map({"parameters": 0, "vacancies": 1, "exposure": 2}), kind="stable")
    lab_b = {"Published parameters": r"Published parameters ($\gamma = 0.16$)", "Slower adjustment": r"Slower adjustment ($\gamma = 0.30$)",
             "Faster adjustment": r"Faster adjustment ($\gamma = 0.95$)", "Start with the observed job openings rate": "Start from observed job openings",
             "Exposure: Eloundou et al., GPT-4 rating": "Exposure rated by GPT-4",
             "Exposure: Eloundou et al., human rating": "Exposure rated by humans"}
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & True & \multicolumn{2}{c}{Regression of $\Delta u_i$ on $x_i$} & $\hat\kappa / \kappa$ from & Least exposed \\", r"\cmidrule(lr){3-4}",
             r" & $\Delta u$ & Slope & Slope $\times\, \bar{x}$ & employment & share (\%) \\", r"\midrule",
             r"\multicolumn{6}{l}{\textit{Panel A. Share of the lost demand that reappears in other occupations}} \\"]
    lines += [line(lab_a[r.replaced], r) for r in clo.itertuples()]
    for panel, closure in (("B. Displacement", "displacement"), ("C. Reallocation", "reallocation")):
        lines += [r"\addlinespace", rf"\multicolumn{{6}}{{l}}{{\textit{{Panel {panel} with other parameters, initial vacancies and exposure measures}}}} \\"]
        lines += [line(lab_b.get(r.variant, r.variant), r) for r in other[other.closure == closure].itertuples()]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_spillover_checks.tex").write_text("\n".join(lines) + "\n")

    part = clo[(clo.replaced > 0) & (clo.replaced < 1)].set_index("replaced")
    N.update({"ckQuarterU": f(part.agg_du_pp[0.25], 2), "ckHalfU": f(part.agg_du_pp[0.5], 2), "ckThreeQU": f(part.agg_du_pp[0.75], 2),
              "ckSlopeMin": f(clo.did_u_slope_pp.min(), 2), "ckSlopeMax": f(clo.did_u_slope_pp.max(), 2),
              "ckPassMin": f((clo.did_implied_kappa / clo.kappa).min(), 2), "ckPassMax": f((clo.did_implied_kappa / clo.kappa).max(), 2)})
    par = chk[chk.check == "parameters"]
    par_d, par_r = par[par.closure == "displacement"], par[par.closure == "reallocation"]
    span = lambda v, d: f(v.min(), d) if f(v.min(), d) == f(v.max(), d) else f"between {f(v.min(), d)} and {f(v.max(), d)}"   # one number if all rows agree
    N.update({"ckParDiU": span(par_d.agg_du_pp, 2), "ckParReU": span(par_r.agg_du_pp, 2), "ckParLow": span(100 * par_d.low_exposure_share_of_extra_unemployed, 0),
              "ckParPassMin": f((par.did_implied_kappa / par.kappa).min(), 2), "ckParPassMax": f((par.did_implied_kappa / par.kappa).max(), 2)})
    ex = chk[chk.check == "exposure"]
    for tag, key in (("Gpt", "GPT-4"), ("Hum", "human")):
        e_r = ex[ex.variant.str.contains(key) & (ex.closure == "reallocation")].iloc[0]
        e_d = ex[ex.variant.str.contains(key) & (ex.closure == "displacement")].iloc[0]
        N.update({f"ckEl{tag}DiU": f(e_d.agg_du_pp, 2), f"ckEl{tag}ReU": f(e_r.agg_du_pp, 2), f"ckEl{tag}SlopeRe": f(e_r.did_u_slope_pp, 2), f"ckEl{tag}SlopeDi": f(e_d.did_u_slope_pp, 2),
                  f"ckEl{tag}DidDi": f(e_d.did_implied_agg_pp, 2), f"ckEl{tag}DidAbs": f(abs(e_d.did_implied_agg_pp), 2), f"ckEl{tag}Kappa": f(e_d.kappa, 3)})
    N.update({"ckElPassMin": f((ex.did_implied_kappa / ex.kappa).min(), 2), "ckElPassMax": f((ex.did_implied_kappa / ex.kappa).max(), 2),
              "ckElDiU": span(ex[ex.closure == "displacement"].agg_du_pp, 2)})
    em = ci["exposure_measures"]
    N.update({"ckAddedCorr": f(em["aei"]["added_rise_corr_with_unemployment_rate"], 2), "ckAddedExpAei": f(em["aei"]["added_rise_corr_with_exposure"], 2),
              "ckAddedExpGpt": f(em["eloundou_gpt4"]["added_rise_corr_with_exposure"], 2), "ckAddedExpHum": f(em["eloundou_human"]["added_rise_corr_with_exposure"], 2)})
    low, est, fit = ci["least_exposed_three_fifths"], ci["estimate_under_displacement"], ci["fit_at_upper_bound"]
    post = chk[chk.check == "posterior"].set_index(["variant", "closure"])
    N.update({"ckLowDemand": f(100 * low["share_of_lost_demand"], 0), "ckLowLf": f(100 * low["share_of_labour_force"], 0), "ckTopDemand": f(100 * ci["most_exposed_fifth_share_of_lost_demand"], 0),
              "ckKappaDi": f(est["kappa"], 3), "ckKappaDiSd": f(est["sd"], 3), "ckLpGapMode": f(abs(est["log_post"] - est["log_post_reallocation"]), 4),
              "ckLpGap": f(abs(fit["log_post_gap"]), 3), "ckLpGapFixed": f(abs(fit["log_post_gap_index_not_refitted"]), 2),
              "ckRmseBoth": span(pd.Series([fit["reallocation"]["rmse_u_pp"], fit["displacement"]["rmse_u_pp"]]), 3),
              "ckFitReU": f(fit["reallocation"]["true_effect_pp"], 2), "ckFitDiU": f(fit["displacement"]["true_effect_pp"], 2), "ckIndexGap": f(fit["index_gap_2026_pct"], 1),
              "ckPostDiLo": f(post.agg_du_pp[("2.5%", "displacement")], 2), "ckPostDiMid": f(post.agg_du_pp[("median", "displacement")], 2),
              "ckPostReLo": f(post.agg_du_pp[("2.5%", "reallocation")], 2), "ckPostReMid": f(post.agg_du_pp[("median", "reallocation")], 2)})

    # where the replaced demand goes
    dst = chk[chk.check == "destination"]
    names = list(dict.fromkeys(dst.variant))
    lab_d = {"Tilted towards less exposed occupations": "Tilted towards the less exposed", "In the exposed occupations themselves": "The exposed occupations themselves",
             "In occupations without exposure": "Occupations without exposure", "Where workers from exposed occupations move": "Occupations that exposed workers move to"}
    pick_d = lambda v, share: dst[(dst.variant == v) & (dst.replaced == share)].iloc[0]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             rf"\multicolumn{{5}}{{l}}{{\textit{{Panel A. A known shock ($\kappa = {kap['upper bound (97.5%)']:.2f}$), by destination}}}} \\", r"\addlinespace",
             r" & \multicolumn{2}{c}{All of it comes back} & \multicolumn{2}{c}{Half of it comes back} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Where the lost demand reappears & True $\Delta u$ & $\hat\kappa / \kappa$ & True $\Delta u$ & $\hat\kappa / \kappa$ \\", r"\midrule"]
    for v in names:
        full, half = pick_d(v, 1.0), pick_d(v, 0.5)
        lines.append(f"{lab_d.get(v, v)} & {f(full.agg_du_pp, 2)} & {f(ratio(full), 2)} & {f(half.agg_du_pp, 2)} & {f(ratio(half), 2)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_destination_sim.tex").write_text("\n".join(lines) + "\n")
    dd = ci["destinations"]
    est_names = [v for v in names if "psi" in dd[v]]
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"\multicolumn{7}{l}{\textit{Panel B. Estimates on the data for 2022 to 2026, by assumed destination}} \\", r"\addlinespace",
             r" & & & & \multicolumn{3}{c}{Implied $\Delta u$} \\", r"\cmidrule(lr){5-7}",
             r"Assumed destination & $\hat\kappa$ & $\hat\psi$ & $\hat\kappa - \hat\psi$ & 2.5\% & Median & 97.5\% \\", r"\midrule"]
    for v in est_names:
        e = dd[v]
        lines.append(f"{lab_d.get(v, v)} & {f(e['kappa'], 2)} & {f(e['psi'], 2)} & {f(e['net'], 2)} & "
                     f"{f(e['effect_pp']['q025'], 2)} & {f(e['effect_pp']['q50'], 2)} & {f(e['effect_pp']['q975'], 2)} \\\\")
        lines.append(f" & ({f(e['kappa_sd'], 2)}) & ({f(e['psi_sd'], 2)}) & ({f(e['net_sd'], 2)}) & & & \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_destination_data.tex").write_text("\n".join(lines) + "\n")

    full_rows, half_rows = dst[dst.replaced == 1.0], dst[dst.replaced == 0.5]
    zero_d, arr_d = dd["In occupations without exposure"], dd["Where workers from exposed occupations move"]
    polar_width = post.agg_du_pp[("97.5%", "displacement")] - post.agg_du_pp[("2.5%", "displacement")]
    widths = [e["effect_pp"]["q975"] - e["effect_pp"]["q025"] for e in (zero_d, arr_d)]
    # statements made in the text of Section 6.3; if a new run breaks one of them the text has to change
    assert min(widths) > polar_width, "an interval under a known destination is no longer wider than the polar range"
    assert zero_d["effect_pp"]["q50"] * arr_d["effect_pp"]["q50"] < 0, "the two destinations no longer give opposite signs"
    assert all(e["effect_pp"]["q025"] < 0 < e["effect_pp"]["q975"] for e in (zero_d, arr_d)), "an interval no longer contains zero"
    N.update({"dsFullMin": f(full_rows.agg_du_pp.min(), 2), "dsFullMax": f(full_rows.agg_du_pp.max(), 2), "dsHalfMin": f(half_rows.agg_du_pp.min(), 2), "dsHalfMax": f(half_rows.agg_du_pp.max(), 2),
              "dsPassMin": f((full_rows.did_implied_kappa / full_rows.kappa).min(), 2), "dsPassMax": f((full_rows.did_implied_kappa / full_rows.kappa).max(), 2),
              "dsNotTiltZero": f(100 * zero_d["not_a_tilt"], 0), "dsNotTiltArr": f(100 * arr_d["not_a_tilt"], 0),
              "dsZeroNet": f(zero_d["net"], 2), "dsZeroNetSd": f(zero_d["net_sd"], 2), "dsZeroMed": f(zero_d["effect_pp"]["q50"], 2), "dsZeroLo": f(zero_d["effect_pp"]["q025"], 2), "dsZeroHi": f(zero_d["effect_pp"]["q975"], 2),
              "dsArrNet": f(arr_d["net"], 2), "dsArrNetSd": f(arr_d["net_sd"], 2), "dsArrMed": f(arr_d["effect_pp"]["q50"], 2), "dsArrLo": f(arr_d["effect_pp"]["q025"], 2), "dsArrHi": f(arr_d["effect_pp"]["q975"], 2),
              "dsZMax": f(max(abs(e["psi"] / e["psi_sd"]) for e in (zero_d, arr_d)), 1), "destDraws": f"{zero_d['effect_pp']['draws']:d}",
              "tiltFactor": f(np.ceil(100 * ci["tilt"]["largest_level_factor"]) / 100, 2)})   # rounded up: the text says "at most"

    # further checks on the experiment: adjustment speeds, rest points, the start with observed vacancies, parts of the fit
    sk = pd.DataFrame(ci["speeds"])
    lines = [r"\begin{tabular}{cccccccc}", r"\toprule",
             r" & & RMSE of & & & \multicolumn{2}{c}{True $\Delta u$, upper bound} & $\hat\kappa/\kappa$, all \\", r"\cmidrule(lr){6-7}",
             r"$\gamma_u$ & $\gamma_v$ & $u$ (pp) & $\hat\kappa$ & SD & None replaced & All replaced & replaced \\", r"\midrule"]
    lines += [f"{f(r.gamma_u)} & {f(r.gamma_v)} & {f(r.rmse_u_pp, 3)} & {f(r.kappa, 3)} & {f(r.sd, 3)} & {f(r.effect_displacement_pp)} & {f(r.effect_reallocation_pp)} & {f(r.recovery_reallocation)} \\\\"
              for r in sk.itertuples()]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_speeds.tex").write_text("\n".join(lines) + "\n")
    rpn, vs, fit = ci["rest_points"], ci["vacancy_start"], ci["fit_at_upper_bound"]
    vac = chk[chk.check == "vacancies"].set_index("closure")
    N.update(skKappaMin=f(sk.kappa.min(), 3), skKappaMax=f(sk.kappa.max(), 3), skSdMin=f(sk.sd.min(), 3), skSdMax=f(sk.sd.max(), 3),
             skDiMin=f(sk.effect_displacement_pp.min()), skDiMax=f(sk.effect_displacement_pp.max()), skReMin=f(sk.effect_reallocation_pp.min()), skReMax=f(sk.effect_reallocation_pp.max()),
             skPassMin=f(sk.recovery_reallocation.min()), skPassMax=f(sk.recovery_reallocation.max()), skRmseMin=f(sk.rmse_u_pp.min(), 3), skRmseMax=f(sk.rmse_u_pp.max(), 3),
             skSlowPass=f(sk[sk.gamma_v == sk.gamma_v.min()].recovery_reallocation.max()), skSlowRmse=f(sk[sk.gamma_v == sk.gamma_v.min()].rmse_u_pp.min(), 3),
             skCombos=str(len(sk)),
             rpVacOmn=f(100 * rpn["omn"]["vacancy_rate"], 1), rpVacKn=f(100 * rpn["kn"]["vacancy_rate"], 1),
             rpTurnKnLo=f(rpn["kn"]["turnover_p10_p50_p90"][0]), rpTurnKnMed=f(rpn["kn"]["turnover_p10_p50_p90"][1]), rpTurnKnHi=f(rpn["kn"]["turnover_p10_p50_p90"][2]),
             vcScale=f(vs["scale"]), vcRate=f(100 * vs["vacancy_rate"], 1), vcRateEnd=f(100 * vs["vacancy_rate_2026"], 1), vcRmse=f(vs["rmse_u_pp"], 3),
             vcDiU=f(vac.agg_du_pp["displacement"]), vcReU=f(vac.agg_du_pp["reallocation"]), vcLow=f(100 * vac.low_exposure_share_of_extra_unemployed["displacement"], 0),
             vcPassRe=f(vac.did_implied_kappa["reallocation"] / vac.kappa["reallocation"]), vcPassDi=f(vac.did_implied_kappa["displacement"] / vac.kappa["displacement"]),
             vcLtu=f(vac.agg_dltu_pp["displacement"]), vcQone=f(vac.du_q1["displacement"]), vcQfive=f(vac.du_q5["displacement"]),
             fpUnemp=f(abs(fit["unemployment_fit_gap"]), 3), fpPenalty=f(abs(fit["index_penalty_gap"]), 3), fpDemand=f(100 * fit["largest_gap_in_fitted_demand"], 2),
             fpExactStates=sci(fit["exact_counterpart"]["largest_gap_in_states"]), fpExactPenalty=f(abs(fit["exact_counterpart"]["index_penalty_gap"]), 3),
             fpExactIndex=f(fit["exact_counterpart"]["index_2026_gap_pct"], 1),
             tiltDrift=f(100 * max(v["relative_range"] for v in ci["tilt"]["seen_over_time"].values()), 1),
             tiltDriftSize=f(100 * ci["tilt"]["seen_over_time"]["In proportion to size"]["relative_range"], 1))
    assert fit["exact_counterpart"]["largest_gap_in_states"] < 1e-9, "the transformed demand path no longer gives the same economy"

    # from the regression of Section 5 to the regressions of Section 6, one change at a time
    br = ec["recovery_bridge"]
    n_lik, n_all = str(res["n_occupations_in_likelihood"]), str(res["n_occupations"])
    desc = [("Shock of 0.10, as in the text", "No", n_lik, "Precision", "All"), ("A very small shock", "No", n_lik, "Precision", "All"),
            ("A shock at the upper bound", "No", n_lik, "Precision", "All"), ("With the estimated trends", "Yes", n_lik, "Precision", "All"),
            ("All occupations", "Yes", n_all, "Precision", "All"), ("Employment weights", "Yes", n_all, "Employment", "All"), ("No demand replaced", "Yes", n_all, "Employment", "None")]
    assert len(br) == len(desc) and "Section 5" in br[0]["step"] and "no demand replaced" in br[-1]["step"], "the steps of the bridge have changed"
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule", r"Step & $\kappa$ & Trends & Occupations & Weights & Replaced & $\hat\kappa/\kappa$ \\", r"\midrule"]
    lines += [f"{d[0]} & {f(b['kappa'], 3 if b['kappa'] < 0.01 else 2)} & {d[1]} & {d[2]} & {d[3]} & {d[4]} & {f(b['ratio'], 2)} \\\\" for d, b in zip(desc, br)]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_bridge.tex").write_text("\n".join(lines) + "\n")
    N.update({k: f(br[i]["ratio"], 2) for i, k in enumerate(("brTen", "brLocal", "brHi", "brTrend", "brAll", "brEmp", "brLost"))})
    assert N["brTen"] == N["passThrough"] and N["brEmp"] == N["ckPassMin"] and N["brLost"] == N["ckPassMax"], "the bridge no longer joins the numbers in the text"

    # placebo, simulated data, sampler, residuals, vintages, support of the prior, tied occupations
    pl, smp, sim, rs, vt, su, ti = ec["placebo_2015_2019"], ec["sampler"], ec["simulation"], ec["residuals"], ec["vintages"], ec["support"], ec["ties"]
    N.update(plSlope=f(pl["slope"], 3), plSe=f(pl["se"], 3), plSlopeEmp=f(pl["slope_employment_weights"], 3), plSeEmp=f(pl["se_employment_weights"], 3), plOcc=str(pl["occupations"]),
             plNow=f(pl["same_regression_2022_2026"]["slope"], 3), plNowSe=f(pl["same_regression_2022_2026"]["se"], 3),
             plTrend=f(pl["trend_over_four_years"]["slope"], 3), plTrendSe=f(pl["trend_over_four_years"]["se"], 3))
    greek = {"kappa": r"$\kappa$", "alpha": r"$\alpha$", "rho": r"$\rho$", "lam": r"$\lambda$", "log_c0": r"$\log c_0$", "log_omega": r"$\log \omega$"}
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule", r" & & \multicolumn{2}{c}{Effective sample size} & \multicolumn{3}{c}{Monte Carlo standard error} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
             r"Parameter & $\widehat{R}$ & Bulk & Tail & Mean & 2.5\% & 97.5\% \\", r"\midrule"]
    lines += [f"{greek[k]} & {f(v['r_hat'], 3)} & {v['ess_bulk']:,.0f} & {v['ess_tail']:,.0f} & {f(v['mcse_mean'], 4)} & {f(v['mcse_q025'], 4)} & {f(v['mcse_q975'], 4)} \\\\" for k, v in smp.items()]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_sampler.tex").write_text("\n".join(lines) + "\n")
    N.update(smRhatMax=f(max(v["r_hat"] for v in smp.values()), 3), smEssKappa=f"{smp['kappa']['ess_bulk']:,.0f}", smEssTailKappa=f"{smp['kappa']['ess_tail']:,.0f}",
             smEssMin=f"{min(v['ess_bulk'] for v in smp.values()):,.0f}", smEssTailMin=f"{min(v['ess_tail'] for v in smp.values()):,.0f}",
             smMcseMean=f(smp["kappa"]["mcse_mean"], 4), smMcseEnds=f(max(smp["kappa"]["mcse_q025"], smp["kappa"]["mcse_q975"]), 3))
    assert min(smp, key=lambda k: smp[k]["ess_tail"]) == "log_omega", "the text says that the variance parameter mixes worst"
    lines = [r"\begin{tabular}{cccccc}", r"\toprule", r"True $\kappa$ & Mean estimate & Bias & SD of estimates & Mean reported SD & Coverage (\%) \\", r"\midrule"]
    each = {k: v for k, v in sim.items() if k != "all"}
    lines += [f"{f(float(k))} & {f(v['mean_estimate'], 3)} & {f(v['bias'], 3)} & {f(v['sd_of_estimates'], 3)} & {f(v['mean_reported_sd'], 3)} & {f(100 * v['coverage'], 0)} \\\\" for k, v in each.items()]
    lines += [r"\midrule", f"All & & & & & {f(100 * sim['all']['coverage'], 0)} \\\\", r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_simulation.tex").write_text("\n".join(lines) + "\n")
    cov = sim["all"]["coverage"]
    reps = {v["replications"] for v in each.values()}
    assert len(reps) == 1 and sim["all"]["failures"] == 0, "the text says that every cell has the same number of replications and that no fit failed"
    N.update(siCover=f(100 * cov, 0), siCoverMin=f(100 * min(v["coverage"] for v in each.values()), 0), siCoverMax=f(100 * max(v["coverage"] for v in each.values()), 0),
             siCoverSe=f(100 * np.sqrt(cov * (1 - cov) / sim["all"]["replications"]), 0), siBiasMax=f(sim["all"]["largest_absolute_bias"], 3),
             siBiasSe=f(max(v["sd_of_estimates"] for v in each.values()) / np.sqrt(reps.pop()), 3), siReps=str(sim["all"]["replications"]), siRepsEach=str(each["+0.00"]["replications"]),
             rsGroupP=f(rs["broad_group_effects"]["permutation_p_value"]), rsGroups=str(rs["broad_group_effects"]["groups"]),
             rsFeSlope=f(rs["reduced_form_with_broad_group_effects"]["slope"], 3), rsFeSe=f(rs["reduced_form_with_broad_group_effects"]["se"], 3),
             rsFeKappa=f(-rs["reduced_form_with_broad_group_effects"]["slope"] / ramp, 3), rsFeKappaSe=f(rs["reduced_form_with_broad_group_effects"]["se"] / ramp, 3),
             rsMsSmall=f(rs["by_sample_size"]["small"]["mean_square"]), rsMsMedium=f(rs["by_sample_size"]["medium"]["mean_square"]), rsMsLarge=f(rs["by_sample_size"]["large"]["mean_square"]),
             rsMsExpMin=f(min(v["mean_square"] for v in rs["by_exposure_group"].values())), rsMsExpMax=f(max(v["mean_square"] for v in rs["by_exposure_group"].values())),
             vtCorr=f(vt["correlation"]), vtRank=f(vt["rank_correlation"]), vtMeanMar=f(vt["mean_march"], 3), vtZeroMar=f(100 * vt["zero_share_march"], 0),
             suMin=f(su["kappa_draw_min"]), suMax=f(su["kappa_draw_max"]), suLimit=f(su["kappa_limit"]), suFactor=f(su["smallest_demand_factor"]),
             tiOrders=str(ti["orders"]), tiObsLo=f(ti["observed_contrast_range"][0]), tiObsHi=f(ti["observed_contrast_range"][1]), tiGapLo=f(ti["gap_range"][0]), tiGapHi=f(ti["gap_range"][1]),
             tiModelLo=f(ti["model_contrast_range"][0]), tiModelHi=f(ti["model_contrast_range"][1]))
    nd = ti["no_demand_replaced"]
    assert nd["least_exposed_three_fifths_same_in_every_order"], "the least exposed three-fifths depend on the order of tied occupations"
    N.update(tiDiFirstLo=f(nd["least_exposed_fifth_range"][0]), tiDiFirstHi=f(nd["least_exposed_fifth_range"][1]), tiDiSecondLo=f(nd["second_fifth_range"][0]), tiDiSecondHi=f(nd["second_fifth_range"][1]),
             tiDiZero=f(nd["occupations_without_exposure"]), tiDiTop=f(nd["most_exposed_part_of_the_rest"]))

    # does the model describe how unemployment spreads: unemployment by exposure group, with uncertainty
    un, uz = mech["unemployment"], mech["unemployment_zero_exposure_together"]
    fz = mu[mu.grouping == "fifths"].set_index("group")
    rng_ = lambda lo, hi, d=2: f"{f(lo, d)} to {f(hi, d)}"
    lines = [r"\begin{tabular}{lccccc}", r"\toprule", r" & \multicolumn{2}{c}{Data} & \multicolumn{2}{c}{Model} & Data less model \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Group & Change & 95\% interval & No shock & Fitted shock & (fitted shock) \\", r"\midrule"]
    for j in range(1, 6):
        r = fz.loc[j]
        lines.append(f"{j} & {both(r.observed, r.observed_sd)} & {rng_(r.observed_q025, r.observed_q975)} & {f(r.model_no_shock)} & {both(r.model_fitted, r.model_fitted_sd)} & {both(r.gap_fitted, r.gap_fitted_sd)} \\\\")
    oc, mfit, mnone, gf, gn = un["observed_contrast"], un["model_contrast_fitted"], un["model_contrast_no_shock"], un["gap_fitted"], un["gap_no_shock"]
    lines += [r"\midrule", f"5 less 1 & {both(oc['point'], oc['sd'])} & {rng_(oc['q025'], oc['q975'])} & {f(mnone['point'])} & {both(mfit['point'], mfit['sd'])} & {both(gf['point'], gf['sd'])} \\\\",
              f"Top less no exposure & {both(uz['observed_contrast']['point'], uz['observed_contrast']['sd'])} & {rng_(uz['observed_contrast']['q025'], uz['observed_contrast']['q975'])} & "
              f"{f(uz['model_contrast_no_shock'])} & {f(uz['model_contrast_fitted'])} & {f(uz['observed_contrast']['point'] - uz['model_contrast_fitted'])} \\\\", r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_mechanism_u.tex").write_text("\n".join(lines) + "\n")
    wald = un["profile_statistic"]["value"]
    assert un["profile_statistic"]["degrees_of_freedom"] == 4
    N.update(muObs=f(oc["point"]), muObsSd=f(oc["sd"]), muObsLo=f(oc["q025"]), muObsHi=f(oc["q975"]), muFit=f(mfit["point"]), muFitSd=f(mfit["sd"]), muNone=f(mnone["point"]),
             muGap=f(gf["point"]), muGapSd=f(gf["sd"]), muGapLo=f(gf["q025"]), muGapHi=f(gf["q975"]), muGapPos=f(100 * gf["share_of_replicates_above_zero"], 0),
             muGapNone=f(gn["point"]), muGapNoneSd=f(gn["sd"]), muGapNoneLo=f(gn["q025"]), muGapNoneHi=f(gn["q975"]), muGapNonePos=f(100 * gn["share_of_replicates_above_zero"], 0),
             muShift=f(un["shock_moves_contrast_by"]), muProfile=f(wald, 1), muProfileP=f(np.exp(-wald / 2) * (1 + wald / 2)),   # upper tail of a chi-squared with four degrees of freedom
             muHhFirst=f"{mech['households']['2022']:,}", muHhLast=f"{mech['households']['2026']:,}", muBoot=f"{mech['replicates']:,}", muModelBoot=str(mech["model_replicates"]),
             muZeroObs=f(uz["observed_contrast"]["point"]), muZeroObsSd=f(uz["observed_contrast"]["sd"]), muZeroFit=f(uz["model_contrast_fitted"]),
             muObsSdMin=f(fz.observed_sd.min()), muObsSdMax=f(fz.observed_sd.max()), muPanelGap=sci(mech["panel_reproduced_to"]))
    assert gf["q025"] < 0 < gf["q975"] and oc["q025"] < 0 < oc["q975"], "the text says that these intervals contain zero"
    words = ["none", "one", "two", "three", "four", "all five"]
    N["muGapExcl"] = words[int(((fz.gap_fitted_q025 > 0) | (fz.gap_fitted_q975 < 0)).sum())]

    # job finding of the unemployed by exposure group of the last occupation, from interviews a month apart
    jf, lk = mech["job_finding"], mech["linked"]
    al = mf[mf.spell == "all"].set_index("group")
    lev, chg, mdl = jf["level_2022"], jf["change"], jf["change"]["model"]
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Rate in 2022 (\%)} & \multicolumn{5}{c}{Change, 2022 to 2026 (pp)} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-8}",
             r" & & & & \multicolumn{2}{c}{Model, estimate} & \multicolumn{2}{c}{Model, upper bound} \\", r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"Group & Data & Model & Data & No shock & Shock & Replaced & Lost \\", r"\midrule"]
    for j in range(5):
        lines.append(f"{j + 1} & {both(lev['data'][j], lev['data_sd'][j], 1)} & {f(lev['model'][j], 1)} & {both(chg['data'][j], chg['data_sd'][j], 1)} & {f(mdl['no_shock'][j], 1)} & {f(mdl['fitted'][j], 1)} & "
                     f"{f(mdl['upper_bound_reallocation'][j], 1)} & {f(mdl['upper_bound_displacement'][j], 1)} \\\\")
    lc, cc, mc = lev["data_contrast"], chg["data_contrast"], chg["model_contrast"]
    no = al.loc["no previous occupation"]
    lines += [r"\midrule", f"5 less 1 & {both(lc['point'], lc['sd'], 1)} & {f(lev['model_contrast'], 1)} & {both(cc['point'], cc['sd'], 1)} & {f(mc['no_shock'], 1)} & {f(mc['fitted'], 1)} & "
              f"{f(mc['upper_bound_reallocation'], 1)} & {f(mc['upper_bound_displacement'], 1)} \\\\",
              f"No occupation & {both(no.job_finding_2022, no.job_finding_2022_sd, 1)} & & {both(no.change, no.change_sd, 1)} & & & & \\\\",
              f"All unemployed & {f(jf['all_groups']['job_finding_2022'], 1)} & {f(jf['all_groups']['model_2022'], 1)} & {f(jf['all_groups']['job_finding_2026'] - jf['all_groups']['job_finding_2022'], 1)} & & & & \\\\",
              r"\bottomrule", r"\end{tabular}"]
    (GEN / "tab_mechanism_f.tex").write_text("\n".join(lines) + "\n")
    five = al.loc[[str(j) for j in range(1, 6)]]
    err = np.abs(np.array(lev["model"]) - np.array(lev["data"]))
    spell = lambda name: mf[(mf.spell == name) & mf.group.isin([str(j) for j in range(1, 6)])]
    N.update(jfFirst=f"{lk['2022']['unemployed_due_another_interview']:,}", jfFirstMatched=f"{lk['2022']['matched']:,}", jfLast=f"{lk['2026']['unemployed_due_another_interview']:,}",
             jfLastMatched=f"{lk['2026']['matched']:,}", jfMatchMin=f(min(five.match_rate_2022.min(), five.match_rate_2026.min()), 0), jfMatchMax=f(max(five.match_rate_2022.max(), five.match_rate_2026.max()), 0),
             jfAllFirst=f(jf["all_groups"]["job_finding_2022"], 1), jfAllLast=f(jf["all_groups"]["job_finding_2026"], 1), jfAllModel=f(jf["all_groups"]["model_2022"], 1),
             jfAllFall=f(jf["all_groups"]["job_finding_2022"] - jf["all_groups"]["job_finding_2026"], 1),
             jfDataMin=f(min(lev["data"]), 1), jfDataMax=f(max(lev["data"]), 1), jfModelMin=f(min(lev["model"]), 1), jfModelMax=f(max(lev["model"]), 1), jfErrMax=f(err.max(), 1),
             jfErrGroup=str(int(err.argmax()) + 1), jfLevel=f(lc["point"], 1), jfLevelSd=f(lc["sd"], 1), jfLevelLo=f(lc["q025"], 1), jfLevelHi=f(lc["q975"], 1), jfLevelModel=f(lev["model_contrast"], 1),
             jfRank=f(lev["rank_correlation"], 1), jfChMin=f(min(chg["data"]), 1), jfChMax=f(max(chg["data"]), 1), jfChSdMin=f(min(chg["data_sd"]), 1), jfChSdMax=f(max(chg["data_sd"]), 1),
             jfNoneMin=f(min(mdl["no_shock"]), 1), jfNoneMax=f(max(mdl["no_shock"]), 1), jfDiMin=f(min(mdl["upper_bound_displacement"]), 1), jfDiMax=f(max(mdl["upper_bound_displacement"]), 1),
             jfReMin=f(min(mdl["upper_bound_reallocation"]), 1), jfReMax=f(max(mdl["upper_bound_reallocation"]), 1),
             jfCh=f(cc["point"], 1), jfChSd=f(cc["sd"], 1), jfChLo=f(cc["q025"], 1), jfChHi=f(cc["q975"], 1), jfChNone=f(mc["no_shock"], 1), jfChFit=f(mc["fitted"], 1),
             jfChRe=f(mc["upper_bound_reallocation"], 1), jfChDi=f(mc["upper_bound_displacement"], 1),
             jfExitFirstMin=f(min(jf["exit_2022"]), 0), jfExitFirstMax=f(max(jf["exit_2022"]), 0), jfExitLastMin=f(min(jf["exit_2026"]), 0), jfExitLastMax=f(max(jf["exit_2026"]), 0),
             jfShortMin=f(spell("short").change.min(), 1), jfShortMax=f(spell("short").change.max(), 1), jfLongMin=f(spell("long").change.min(), 1), jfLongMax=f(spell("long").change.max(), 1),
             jfLongSdMin=f(spell("long").change_sd.min(), 1), jfLongSdMax=f(spell("long").change_sd.max(), 1), jfMonth=f(jf["month_in_steps"]))
    mag = lambda v: (f(min(abs(z) for z in v), 1), f(max(abs(z) for z in v), 1))        # the smallest and the largest fall, as positive numbers
    assert max(chg["data"]) < 0 and max(mdl["no_shock"]) < 0 and max(mdl["upper_bound_displacement"]) < 0 and spell("short").change.max() < 0, "a rate no longer fell"
    for tag, v in (("Ch", chg["data"]), ("None", mdl["no_shock"]), ("Di", mdl["upper_bound_displacement"]), ("Short", spell("short").change.values)):
        N[f"jf{tag}Small"], N[f"jf{tag}Large"] = mag(v)
    N.update(jfLevelAbs=f(-lc["point"], 1), jfLevelNear=f(-lc["q975"], 1), jfLevelFar=f(-lc["q025"], 1), jfLevelModelAbs=f(-lev["model_contrast"], 1),
             kappaHiThree=f(h["mcmc"]["q975"], 3))
    assert lev["model_contrast"] < 0 and int(np.argmax(lev["model"])) == 3, "the text describes the model's job-finding rates by group"
    assert N["dsZeroMed"] == N["ckFitDiU"], "two numbers no longer agree to two digits: remove the footnote on that coincidence in Section 6"
    # statements made in the text of Section 7; if a new run breaks one of them the text has to change
    assert all(d < m for d, m in zip(chg["data"], mdl["no_shock"])), "job finding no longer fell by more than the model without a shock says, in every group"
    assert all(d > m for d, m in zip(chg["data"], mdl["upper_bound_displacement"])), "job finding no longer fell by less than under the upper bound with no demand replaced"
    N.update(jfBelowNone=words[sum(d + 1.96 * s_ < m for d, s_, m in zip(chg["data"], chg["data_sd"], mdl["no_shock"]))],
             jfAboveDi=words[sum(d - 1.96 * s_ > m for d, s_, m in zip(chg["data"], chg["data_sd"], mdl["upper_bound_displacement"]))])
    assert cc["q025"] < 0 < cc["q975"], "the change in job finding now has a gradient in exposure"
    assert all(cc["q025"] < v < cc["q975"] for v in mc.values()), "a model contrast is no longer inside the interval of the data"
    assert lc["q975"] < 0, "job finding in 2022 is no longer lower in the most exposed fifth"

    (GEN / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(N.items())))
    print(f"wrote {len(N)} numbers and {len(list(GEN.glob('tab_*.tex')))} tables to {GEN}")


if __name__ == "__main__":
    main()
