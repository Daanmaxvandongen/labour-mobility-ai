"""Does the model describe how unemployment spreads across occupations?

Usage:  python scripts/run_mechanism_checks.py --cps-dir data/raw/cps      (after scripts/run_analysis.py)

Reads the monthly public-use files of the Current Population Survey for January to November of 2022
and 2026 (the files that scripts/build_panel.py downloads), data/processed, results/analysis.json and
results/posterior_draws.csv. Writes results/mechanism_unemployment.csv, results/mechanism_flows.csv,
results/split_sample_2022.csv and results/mechanism.json. Takes about six minutes on two CPU cores.

1. Unemployment by exposure group, 2022 to 2026, with uncertainty. Households are resampled with all
   their members and months, which keeps the dependence between repeated interviews. For part of the
   replicates the model is restarted from the resampled 2022 state and run with a draw from the
   posterior, so that the gap between data and model carries the uncertainty of both.
2. Job finding. Unemployed respondents are followed to the next month's interview. The share who are
   then employed is compared, by exposure group of the last occupation, with the rate that the model
   implies. The model has no exit from the labour force, so exits are reported separately.
3. Two random halves of the 2022 households, for a check on noise shared by the outcome and the
   pandemic covariate (used by scripts/run_estimation_checks.py).

Sampling uncertainty is from resampling households. The survey also clusters households in space,
which this ignores, so the standard errors are somewhat too small.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_analysis as ra  # noqa: E402  (also puts the package on the path and switches JAX to 64-bit floats)
from build_panel import read_cps_month  # noqa: E402

from occmob import aishock, inference  # noqa: E402

OUT = ra.OUT
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov"]
YEARS = (2022, 2026)
MONTH_IN_STEPS = (365.25 / 12) / ra.STEP_DAYS    # the gap between two interviews as a share of a model step
N_BOOT, N_MODEL = 1000, 150                      # bootstrap replicates; those for which the model is restarted
LONG_SPELL = 27                                  # weeks, as for long-term unemployment in the model


def read_year(cps_dir: Path, year: int) -> pd.DataFrame:
    frames = []
    for m, name in enumerate(MONTHS, start=1):
        d = read_cps_month(cps_dir / f"{name}{year % 100:02d}pub.dat.gz", ids=True)
        d = d[d.PWCMPWGT > 0]
        frames.append(d[["hhid", "PULINENO", "HRMIS", "PESEX", "PRTAGE", "PEMLR", "PRUNEDUR", "OCC", "PWCMPWGT"]].assign(month=m))
    d = pd.concat(frames, ignore_index=True)
    d["w"] = d.PWCMPWGT / 1e4
    d["hh"] = pd.factorize(d.hhid)[0]
    d["emp"], d["une"] = d.PEMLR.isin([1, 2]), d.PEMLR.isin([3, 4])
    return d.drop(columns=["hhid", "PWCMPWGT"])


def share_matrix(alloc, code_list, labels, n_groups):
    """Rows: Census 2018 occupation codes; columns: share of the code that goes to each group (labels 0..n_groups-1)."""
    M = np.zeros((len(code_list), n_groups))
    pos = {c: i for i, c in enumerate(code_list)}
    for c, g, s in zip(alloc.occ2018, alloc.model.map(labels), alloc.share):
        if c in pos and g == g:
            M[pos[c], int(g)] += s
    return M


def link_next_month(d):
    """Unemployed respondents who are due another interview, with their labour force status a month later."""
    cur = d[d.une & d.HRMIS.isin([1, 2, 3, 5, 6, 7]) & (d.month < len(MONTHS))].copy()
    nxt = d[["hh", "PULINENO", "month", "HRMIS", "PESEX", "PRTAGE", "PEMLR"]].copy()
    nxt["month"], nxt["HRMIS"] = nxt.month - 1, nxt.HRMIS - 1
    nxt = nxt.drop_duplicates(["hh", "PULINENO", "month", "HRMIS"])
    m = cur.merge(nxt, on=["hh", "PULINENO", "month", "HRMIS"], how="left", suffixes=("", "_next"))
    m["matched"] = (m.PESEX == m.PESEX_next) & (m.PRTAGE_next - m.PRTAGE).between(-1, 2)
    m["to_e"] = m.matched & m.PEMLR_next.isin([1, 2])
    m["to_n"] = m.matched & m.PEMLR_next.isin([5, 6, 7])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cps-dir", default=str(ra.ROOT / "data" / "raw" / "cps"))
    cps_dir = Path(ap.parse_args().cps_dir)
    clock = time.time()
    tick = lambda msg: print(f"[{time.time() - clock:6.0f} s] {msg}", flush=True)
    rng = np.random.default_rng(2026)
    panel, expo, agg, A, theta = ra.load()
    P = ra.prepare(panel, expo, agg, A, theta)
    res = json.loads((OUT / "analysis.json").read_text())
    draws = pd.read_csv(OUT / "posterior_draws.csv", float_precision="round_trip")
    mode = np.array([res["headline"]["params_mode"][k] for k in inference.NAMES])
    k_hi = float(np.quantile(draws.kappa.values, 0.975))
    x = expo[ra.EXPOSURES["aei"]].values
    codes, n = P["codes"], len(x)
    q = ra.quintiles(x, P["e_init"])
    q_zero = ra.groups_with_zero_together(x, P["e_init"])    # all occupations without exposure in group 1, the rest in four parts
    alloc = pd.read_csv(ra.ROOT / "data" / "processed" / "occ2018_to_model_shares.csv").dropna(subset=["model"])
    alloc["model"] = alloc.model.astype(int)
    code_list = np.sort(alloc.occ2018.unique())
    S = share_matrix(alloc, code_list, {c: i for i, c in enumerate(codes)}, n)            # codes x model occupations
    G = share_matrix(alloc, code_list, dict(zip(codes, q - 1)), 5)                        # codes x exposure groups
    Gz = share_matrix(alloc, code_list, dict(zip(codes, q_zero - 1)), 5)
    m26 = np.asarray(ra.year_mask(2026))
    avg = lambda arr: (m26[:, None] * np.asarray(arr)).sum(axis=0) / m26.sum()
    info = {"replicates": N_BOOT, "model_replicates": N_MODEL}

    data = {}
    for year in YEARS:
        d = read_year(cps_dir, year)
        d["code"] = np.searchsorted(code_list, d.OCC.values).clip(0, len(code_list) - 1)
        d["coded"] = (d.OCC > 0) & (code_list[d.code.values] == d.OCC.values)
        data[year] = d
        tick(f"{year}: {len(d):,} person-months in {d.hh.max() + 1:,} households")
    info["households"] = {str(y): int(data[y].hh.max() + 1) for y in YEARS}

    def by_code(d, col, weights):
        k = d.coded.values & d[col].values
        return np.bincount(d.code.values[k], weights=weights[k], minlength=len(code_list))

    def stocks(year, mult=None):
        """Weighted employment and unemployment, and employed sample counts, by occupation code, summed over months."""
        d = data[year]
        w = d.w.values if mult is None else d.w.values * mult[d.hh.values]
        ones = np.ones(len(d)) if mult is None else mult[d.hh.values].astype(float)
        return by_code(d, "emp", w), by_code(d, "une", w), by_code(d, "emp", ones)

    def rates(E, U, M):
        return 100 * (U @ M) / (U @ M + E @ M)

    # 1. unemployment by exposure group. First: the survey files reproduce the panel that the paper uses.
    E22, U22, N22 = stocks(2022)
    E26, U26, _ = stocks(2026)
    emp_panel = P["emp"].loc[P["base"]].mean().values
    gap = float(np.max(np.abs((E22 @ S) / len(MONTHS) - emp_panel) / np.maximum(emp_panel, 1.0)))
    assert gap < 1e-4, f"the survey files do not reproduce the occupation panel (largest relative gap {gap:.1e})"
    obs = rates(E26, U26, G) - rates(E22, U22, G)
    stored = np.array([res["du_by_quintile"][str(j)]["obs"] for j in range(1, 6)])
    assert np.max(np.abs(obs - stored)) < 1e-3, "the group changes differ from those in analysis.json"
    info["panel_reproduced_to"] = gap
    lf_share = (E22 @ G + U22 @ G) / (E22 @ G + U22 @ G).sum()
    tick(f"survey files reproduce the panel (gap {gap:.0e}); observed changes by group {np.round(obs, 3)}")

    a0 = ra.demand_index(P)[0]

    def model_changes(Pb, kappa, lam, groups):
        """Change in the unemployment rate by group in the model, start to the 2026 outcome months, with and without the shock."""
        cfg = ra.make_cfg(Pb, x, a=a0)
        out = []
        for k in (0.0, kappa):
            sim = aishock.run(cfg, k, trend_scale=lam)
            Us, Es = avg(sim["U"]), avg(sim["E"])
            out.append(np.array([100 * (Us[groups == j].sum() / (Us[groups == j].sum() + Es[groups == j].sum())
                                        - Pb["u_init"][groups == j].sum() / (Pb["u_init"][groups == j].sum() + Pb["e_init"][groups == j].sum())) for j in range(1, 6)]))
        return out

    m_none, m_fit = model_changes(P, mode[0], mode[3], q)
    assert np.max(np.abs(m_fit - np.array([res["du_by_quintile"][str(j)]["model_shock"] for j in range(1, 6)]))) < 1e-6
    boot_obs, boot_obs_z, boot_none, boot_fit = [], [], [], []
    H = {y: int(data[y].hh.max() + 1) for y in YEARS}
    pick = rng.integers(0, len(draws), N_MODEL)
    for b in range(N_BOOT):
        c22, c26 = (rng.multinomial(H[y], np.full(H[y], 1.0 / H[y])) for y in YEARS)
        e22, u22, n22 = stocks(2022, c22)
        e26, u26, _ = stocks(2026, c26)
        boot_obs.append(rates(e26, u26, G) - rates(e22, u22, G))
        boot_obs_z.append(rates(e26, u26, Gz) - rates(e22, u22, Gz))
        if b < N_MODEL:                              # restart the model from the resampled 2022 state, with a posterior draw
            e_init, u_init = ra.initial_stocks((e22 @ S) / len(MONTHS), (u22 @ S) / len(MONTHS), (n22 @ S) / len(MONTHS), P["u_obs"][0])
            Pb = dict(P, e_init=e_init, u_init=u_init, _rest={}, _index={})
            none_b, fit_b = model_changes(Pb, draws.kappa.values[pick[b]], draws.lam.values[pick[b]], q)
            boot_none.append(none_b); boot_fit.append(fit_b)
            if b % 25 == 0:
                tick(f"model replicate {b} of {N_MODEL}")
    boot_obs, boot_obs_z, boot_none, boot_fit = (np.array(z) for z in (boot_obs, boot_obs_z, boot_none, boot_fit))
    span = lambda z: dict(sd=float(np.std(z, ddof=1)), q025=float(np.quantile(z, 0.025)), q975=float(np.quantile(z, 0.975)))
    contrast = lambda z: z[..., 4] - z[..., 0]
    centred = lambda z, wts: z - (z * wts).sum(axis=-1, keepdims=True)                   # deviations from the labour-force-weighted mean
    gap_fit, gap_none = boot_obs[:N_MODEL] - boot_fit, boot_obs[:N_MODEL] - boot_none
    dev = centred(gap_fit, lf_share)[:, :4]                                               # the fifth deviation follows from the others
    point_dev = centred(obs - m_fit, lf_share)[:4]
    wald = float(point_dev @ np.linalg.solve(np.cov(dev.T), point_dev))
    info["unemployment"] = dict(
        observed_contrast=dict(point=float(contrast(obs)), **span(contrast(boot_obs))),
        model_contrast_fitted=dict(point=float(contrast(m_fit)), **span(contrast(boot_fit))),
        model_contrast_no_shock=dict(point=float(contrast(m_none)), **span(contrast(boot_none))),
        gap_fitted=dict(point=float(contrast(obs) - contrast(m_fit)), **span(contrast(gap_fit)), share_of_replicates_above_zero=float((contrast(gap_fit) > 0).mean())),
        gap_no_shock=dict(point=float(contrast(obs) - contrast(m_none)), **span(contrast(gap_none)), share_of_replicates_above_zero=float((contrast(gap_none) > 0).mean())),
        shock_moves_contrast_by=float(contrast(m_fit) - contrast(m_none)),
        profile_statistic=dict(value=wald, degrees_of_freedom=4, note="squared distance of the four free deviations from the mean, in units of their bootstrap covariance"),
        labour_force_share=lf_share.tolist())
    rows = []
    for j in range(5):
        rows.append(dict(group=j + 1, grouping="fifths", observed=obs[j], observed_sd=np.std(boot_obs[:, j], ddof=1), observed_q025=np.quantile(boot_obs[:, j], 0.025),
                         observed_q975=np.quantile(boot_obs[:, j], 0.975), model_no_shock=m_none[j], model_fitted=m_fit[j], model_fitted_sd=np.std(boot_fit[:, j], ddof=1),
                         gap_fitted=obs[j] - m_fit[j], gap_fitted_sd=np.std(gap_fit[:, j], ddof=1), gap_fitted_q025=np.quantile(gap_fit[:, j], 0.025), gap_fitted_q975=np.quantile(gap_fit[:, j], 0.975)))
    # all occupations without exposure in one group
    obs_z = rates(E26, U26, Gz) - rates(E22, U22, Gz)
    mz_none, mz_fit = model_changes(P, mode[0], mode[3], q_zero)
    for j in range(5):
        rows.append(dict(group=j + 1, grouping="zero exposure together", observed=obs_z[j], observed_sd=np.std(boot_obs_z[:, j], ddof=1), observed_q025=np.quantile(boot_obs_z[:, j], 0.025),
                         observed_q975=np.quantile(boot_obs_z[:, j], 0.975), model_no_shock=mz_none[j], model_fitted=mz_fit[j]))
    info["unemployment_zero_exposure_together"] = dict(
        employment_shares=[float(P["e_init"][q_zero == j].sum() / P["e_init"].sum()) for j in range(1, 6)],
        observed_contrast=dict(point=float(contrast(obs_z)), **span(contrast(boot_obs_z))), model_contrast_fitted=float(contrast(mz_fit)), model_contrast_no_shock=float(contrast(mz_none)))
    pd.DataFrame(rows).to_csv(OUT / "mechanism_unemployment.csv", index=False)
    tick(f"unemployment: observed contrast {contrast(obs):.3f} (sd {np.std(contrast(boot_obs), ddof=1):.3f}), model {contrast(m_fit):.3f}, gap sd {np.std(contrast(gap_fit), ddof=1):.3f}")

    # 2. job finding by exposure group of the last occupation, from interviews one month apart
    links = {y: link_next_month(data[y]) for y in YEARS}
    cols = {}
    for y in YEARS:
        L = links[y]
        share = np.where(L.coded.values[:, None], G[L.code.values], 0.0)                 # person x group
        none = (~L.coded.values).astype(float)                                           # no previous occupation on file
        long = (L.PRUNEDUR.values >= LONG_SPELL)
        for name, part in (("all", np.ones(len(L), bool)), ("short", ~long), ("long", long)):
            for j in range(6):
                g = (share[:, j] if j < 5 else none) * part * L.w.values
                for what, flag in (("eligible", np.ones(len(L), bool)), ("matched", L.matched.values), ("to_e", L.to_e.values), ("to_n", L.to_n.values)):
                    cols[(y, name, j + 1, what)] = np.bincount(L.hh.values, weights=g * flag, minlength=H[y])
        info.setdefault("linked", {})[str(y)] = dict(unemployed_due_another_interview=int(len(L)), matched=int(L.matched.sum()), with_previous_occupation=int(L.coded.sum()))

    def flow_rates(mult=None):
        out = {}
        for (y, name, j, what), v in cols.items():
            out[(y, name, j, what)] = v.sum() if mult is None else v @ mult[y]
        return out

    def summarise(tot, y, name, j):
        m = tot[(y, name, j, "matched")]
        return dict(job_finding=100 * tot[(y, name, j, "to_e")] / m, exit=100 * tot[(y, name, j, "to_n")] / m, match_rate=100 * m / tot[(y, name, j, "eligible")])

    point = flow_rates()
    boots = [flow_rates({y: rng.multinomial(H[y], np.full(H[y], 1.0 / H[y])) for y in YEARS}) for _ in range(N_BOOT)]
    # the model: outflow from unemployment within a step, converted to the gap between two interviews
    cfg = ra.make_cfg(P, x, a=a0)
    R = ra.initial_state(P)

    def model_job_finding(U, V, groups):
        f = 1.0 - (1.0 - np.asarray(aishock.job_finding_rate(jnp.asarray(U), jnp.asarray(V), cfg["A"]))) ** MONTH_IN_STEPS
        U = np.asarray(U)
        return np.array([100 * (U[..., groups == j] * f[..., groups == j]).sum(axis=-1) / U[..., groups == j].sum(axis=-1) for j in range(1, 6)])

    start = model_job_finding(P["u_init"], R["v"], q)
    scenarios = {"no_shock": (0.0, {}), "fitted": (float(mode[0]), {}), "upper_bound_reallocation": (k_hi, {}), "upper_bound_displacement": (k_hi, dict(displacement=True))}
    model_change = {}
    for name, (kap, kw) in scenarios.items():
        sim = aishock.run(cfg, kap, trend_scale=mode[3], **kw)
        path = model_job_finding(sim["U"], sim["V"], q)                                   # groups x steps
        model_change[name] = (path * m26).sum(axis=1) / m26.sum() - start
    frows = []
    for name in ("all", "short", "long"):
        for j in range(1, 7):
            r = {y: summarise(point, y, name, j) for y in YEARS}
            bs = {y: [summarise(t, y, name, j) for t in boots] for y in YEARS}
            row = dict(spell=name, group=j if j < 6 else "no previous occupation")
            for y in YEARS:
                row.update({f"job_finding_{y}": r[y]["job_finding"], f"job_finding_{y}_sd": float(np.std([t["job_finding"] for t in bs[y]], ddof=1)),
                            f"exit_{y}": r[y]["exit"], f"match_rate_{y}": r[y]["match_rate"]})
            ch = np.array([t26["job_finding"] - t22["job_finding"] for t22, t26 in zip(bs[2022], bs[2026])])
            row.update(change=r[2026]["job_finding"] - r[2022]["job_finding"], change_sd=float(np.std(ch, ddof=1)), change_q025=float(np.quantile(ch, 0.025)), change_q975=float(np.quantile(ch, 0.975)))
            if name == "all" and j < 6:
                row.update(model_2022=start[j - 1], **{f"model_change_{k}": v[j - 1] for k, v in model_change.items()})
            frows.append(row)
    flows = pd.DataFrame(frows)
    flows.to_csv(OUT / "mechanism_flows.csv", index=False)
    lev = {y: np.array([[summarise(t, y, "all", j)["job_finding"] for j in range(1, 6)] for t in boots]) for y in YEARS}
    lev_point = {y: np.array([summarise(point, y, "all", j)["job_finding"] for j in range(1, 6)]) for y in YEARS}
    ch_point, ch_boot = lev_point[2026] - lev_point[2022], lev[2026] - lev[2022]
    rank = lambda z: np.argsort(np.argsort(z))
    info["job_finding"] = dict(
        month_in_steps=MONTH_IN_STEPS,
        level_2022=dict(data=lev_point[2022].tolist(), data_sd=np.std(lev[2022], axis=0, ddof=1).tolist(), model=start.tolist(),
                        data_contrast=dict(point=float(contrast(lev_point[2022])), **span(contrast(lev[2022]))), model_contrast=float(contrast(start)),
                        rank_correlation=float(np.corrcoef(rank(lev_point[2022]), rank(start))[0, 1])),
        change=dict(data=ch_point.tolist(), data_sd=np.std(ch_boot, axis=0, ddof=1).tolist(), data_contrast=dict(point=float(contrast(ch_point)), **span(contrast(ch_boot))),
                    model={k: v.tolist() for k, v in model_change.items()}, model_contrast={k: float(contrast(v)) for k, v in model_change.items()}),
        exit_2022=[summarise(point, 2022, "all", j)["exit"] for j in range(1, 6)], exit_2026=[summarise(point, 2026, "all", j)["exit"] for j in range(1, 6)],
        all_groups=dict(job_finding_2022=float(100 * sum(point[(2022, "all", j, "to_e")] for j in range(1, 7)) / sum(point[(2022, "all", j, "matched")] for j in range(1, 7))),
                        job_finding_2026=float(100 * sum(point[(2026, "all", j, "to_e")] for j in range(1, 7)) / sum(point[(2026, "all", j, "matched")] for j in range(1, 7))),
                        model_2022=float(100 * (P["u_init"] * (1 - (1 - np.asarray(aishock.job_finding_rate(jnp.asarray(P["u_init"]), jnp.asarray(R["v"]), cfg["A"]))) ** MONTH_IN_STEPS)).sum() / P["u_init"].sum())))
    tick(f"job finding 2022 by group, data {np.round(lev_point[2022], 1)}, model {np.round(start, 1)}; change in data {np.round(ch_point, 1)}")

    # 3. two random halves of the 2022 households: employment by model occupation, monthly mean, scaled to the full sample
    half = rng.permutation(H[2022]) % 2
    split = pd.DataFrame({"model": codes})
    for name, keep in (("emp_a", half == 0), ("emp_b", half == 1)):
        split[name] = 2 * (stocks(2022, keep.astype(float))[0] @ S) / len(MONTHS)
    split.to_csv(OUT / "split_sample_2022.csv", index=False)
    (OUT / "mechanism.json").write_text(json.dumps(info, indent=2))
    tick("done")
    return info


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
