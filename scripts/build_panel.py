"""Build the occupation panel, the exposure table and the aggregate series from public sources.

Usage:  python scripts/build_panel.py [--cache DIR]

Downloads about 1.4 GB of CPS basic monthly microdata (January 2015 onwards) from the
Census Bureau, plus crosswalks and exposure scores, and writes

    data/processed/panel_model_occ_month.csv.gz   employment and unemployment, 464 occupations by month
    data/processed/exposure_by_model_occ.csv      AI exposure scores by occupation
    data/processed/national_totals.csv            national totals by month
    data/processed/aggregate_monthly.csv          unemployment rate and job openings rate by month

The processed files are committed, so this script is only needed to rebuild them.

Status: this file consolidates the steps that were run one by one to build the committed
files. The aggregate series (the last output) has been checked to reproduce the committed
file exactly. The download and harmonisation steps have not yet been re-run end to end
from this file.

One input cannot be scripted and must be placed in the cache by hand: the JOLTS job
openings rate (FRED series JTSJOR, saved as fred/JTSJOR.csv in the cache folder).
"""
from __future__ import annotations

import argparse
import calendar
import gzip
import io
import re
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "occmob-build/0.1 (academic research; https://github.com/Daanmaxvandongen/labour-mobility-ai)"}
CPS = "https://www2.census.gov/programs-surveys/cps/datasets/{y}/basic/"
CENSUS_OCC = "https://www2.census.gov/programs-surveys/demo/guidance/industry-occupation/"
HF = "https://huggingface.co/datasets/Anthropic/EconomicIndex/resolve/main/"
# column positions (1-based, inclusive) in the CPS basic monthly record layout, stable 2015 to 2026
POS = {"HRHHID": (1, 15), "HRMONTH": (16, 17), "HRYEAR4": (18, 21), "HRMIS": (63, 64), "HRHHID2": (71, 75),
       "GESTFIPS": (93, 94), "PRTAGE": (122, 123), "PESEX": (129, 130), "PEEDUCA": (137, 138), "PULINENO": (147, 148),
       "PRPERTYP": (161, 162), "PEMLR": (180, 181), "PRUNEDUR": (407, 409), "PWCMPWGT": (846, 855), "OCC": (860, 863)}
NUM = [k for k in POS if k != "HRHHID" and k != "HRHHID2"]


def get(url, timeout=180):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def fetch(url, out: Path):
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(get(url))
        tmp.rename(out)
        time.sleep(0.3)
    return out


def read_cps_month(path: Path, ids: bool = False) -> pd.DataFrame:
    """Parse one fixed-width monthly file (gzip, or a zip mislabelled as .gz) into a person table.

    With ``ids`` the table also carries ``hhid``, the two parts of the household identifier, which
    together with the line number follows a person from one month to the next.
    """
    raw = path.read_bytes()
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            data = zf.read([n for n in zf.namelist() if n.lower().endswith(".dat")][0])
    else:
        data = gzip.decompress(raw)
    width = data.index(b"\n") + 1
    n = len(data) // width
    arr = np.frombuffer(data[: n * width], dtype=np.uint8).reshape(n, width)
    cols = {}
    for k in NUM:
        a, b = POS[k]
        s = np.ascontiguousarray(arr[:, a - 1:b]).view(f"S{b - a + 1}").ravel().astype("U")
        cols[k] = pd.to_numeric(pd.Series(s).str.strip(), errors="coerce").fillna(-9).astype(np.int64).values
    d = pd.DataFrame(cols)
    if ids:
        both = np.concatenate([arr[:, POS[k][0] - 1:POS[k][1]] for k in ("HRHHID", "HRHHID2")], axis=1)
        d["hhid"] = np.ascontiguousarray(both).view(f"S{both.shape[1]}").ravel()
    return d[(d.PRPERTYP == 2) & (d.PEMLR >= 1)]


def aggregate_month(d: pd.DataFrame, year: int, month: int):
    w = d.PWCMPWGT / 1e4
    emp, une = d.PEMLR.isin([1, 2]) & (w > 0), d.PEMLR.isin([3, 4]) & (w > 0)
    young = d.PRTAGE.between(22, 25)
    tot = dict(year=year, month=month, n=int((w > 0).sum()), emp=w[emp].sum(), unemp=w[une].sum(), ltu=w[une & (d.PRUNEDUR >= 27)].sum())
    k = d[(d.OCC > 0) & (emp | une)]
    wk = w[k.index]
    g = pd.DataFrame({
        "emp": wk.where(emp[k.index], 0).groupby(k.OCC).sum(), "unemp": wk.where(une[k.index], 0).groupby(k.OCC).sum(),
        "ltu": wk.where(une[k.index] & (k.PRUNEDUR >= 27), 0).groupby(k.OCC).sum(),
        "emp_22_25": wk.where(emp[k.index] & young[k.index], 0).groupby(k.OCC).sum(),
        "unemp_22_25": wk.where(une[k.index] & young[k.index], 0).groupby(k.OCC).sum(),
        "n_emp": emp[k.index].groupby(k.OCC).sum(), "n_unemp": une[k.index].groupby(k.OCC).sum()}).reset_index().rename(columns={"OCC": "occ"})
    g.insert(0, "ym", year * 100 + month)
    return g, tot


def build_aggregates(totals, orig: Path, jolts_csv: Path):
    """Monthly unemployment rate (seasonally adjusted) and job openings rate, December 2000 onwards.

    The published seasonally adjusted unemployment rate in the archive of del Rio-Chanona
    et al. ends in September 2018. Later months use the rate computed from the CPS files,
    divided by calendar-month factors estimated on the months that both sources cover.
    """
    bls = pd.read_csv(orig / "Total_unemployment_BLS1950-2018.csv").melt("Year", var_name="mon", value_name="u").dropna()
    bls.index = pd.to_datetime(bls.Year.astype(str) + "-" + bls.mon, format="%Y-%b")
    bls = bls.u.sort_index()
    cps = totals.set_index(pd.to_datetime(dict(year=totals.year, month=totals.month, day=1)))
    nsa = 100 * cps.unemp / (cps.emp + cps.unemp)
    both = pd.concat([bls, nsa], axis=1, keys=["sa", "nsa"]).dropna()
    factor = (both.nsa / both.sa).groupby(both.index.month).mean()
    factor = factor / factor.mean()
    sa = nsa / nsa.index.month.map(factor).values
    u = pd.concat([bls[bls.index >= "2000-12-01"], sa[sa.index > bls.index.max()]])
    u = u.reindex(pd.date_range("2000-12-01", sa.index.max(), freq="MS")).interpolate()   # fills the missing October 2025
    jolts = pd.read_csv(jolts_csv, parse_dates=["observation_date"]).set_index("observation_date").JTSJOR
    return pd.DataFrame({"urate_sa": u, "job_openings_rate": jolts.reindex(u.index).ffill()}).rename_axis("date")


def is_code(s):
    return isinstance(s, str) and re.fullmatch(r"\d{4}", s.strip()) is not None


def census_crosswalks(cache: Path):
    """Pairs of Census 2010 and 2018 occupation codes, the 2018 code list, and the 2010-to-model map."""
    book = fetch(CENSUS_OCC + "2018-occupation-code-list-and-crosswalk.xlsx", cache / "crosswalks" / "census_2018.xlsx")
    cw = pd.read_excel(book, sheet_name="2010 to 2018 Crosswalk ", header=None, dtype=str).iloc[4:]
    cw = cw.apply(lambda c: c.str.strip())
    pairs, cur = set(), None
    for a, b in zip(cw[1], cw[4]):
        if is_code(a) and is_code(b):
            pairs.add((a, b)); cur = None
        elif is_code(a):
            cur = a
        elif is_code(b) and cur is not None:
            pairs.add((cur, b))
    ch = pd.read_excel(book, sheet_name="Occ Code Changes", header=None, dtype=str).iloc[3:].apply(lambda c: c.str.strip())
    group, cur = [], None
    for a, b in zip(ch[0], ch[2]):
        if is_code(a) and is_code(b):
            cur, group = a, [b]; pairs.add((a, b))
        elif is_code(b) and cur:
            group.append(b); pairs.add((cur, b))
        elif is_code(a):                      # merged code: shares the previous group's 2018 codes
            pairs.update((a, g) for g in group)
    P = pd.DataFrame(sorted(pairs), columns=["occ2010", "occ2018"]).astype(int)
    P = P[(P.occ2010 < 9800) & (P.occ2018 < 9800)]
    cl = pd.read_excel(book, sheet_name="2018 Census Occ Code List", header=None, dtype=str).apply(lambda c: c.str.strip())
    c18 = cl[cl[2].map(is_code)][[2, 1, 3]].drop_duplicates(2).set_axis(["occ2018", "title", "soc2018"], axis=1)
    # detailed 2010 codes -> the ACS public-use groups that the model's 464 occupations are built on
    pums = pd.read_excel(fetch(CENSUS_OCC + "2013-acs-1-year-and-2014-sipp-pums-occupation-code-list2.xlsx", cache / "crosswalks" / "acs_pums_2013.xlsx"), header=None, dtype=str).iloc[15:]
    rows, cur = [], None
    for a, c in zip(pums[0], pums[2]):
        if is_code(a):
            cur = int(a); rows.append((cur, cur))
        elif isinstance(c, str) and cur is not None and (m := re.match(r"\s*(\d{4})\s*-\s*(.+)", c)):
            rows.append((int(m.group(1)), cur))
    to_group = pd.DataFrame(rows, columns=["occ2010", "group"]).drop_duplicates("occ2010", keep="last").set_index("occ2010").group
    return P, c18, to_group


def allocate_2018_to_model(P, to_model, emp_2010, emp_2018):
    """Shares of each Census 2018 code going to each model occupation (iterative proportional fitting)."""
    P = P.copy()
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for a, b in zip(P.occ2010, P.occ2018):
        parent[find(("a", a))] = find(("b", b))
    P["comp"] = [find(("a", a)) for a in P.occ2010]
    P["r"] = P.occ2010.map(emp_2010).fillna(0.0)
    P["k"] = P.occ2018.map(emp_2018).fillna(0.0)
    rt = P.drop_duplicates("occ2010").groupby("comp").r.sum()
    kt = P.drop_duplicates("occ2018").groupby("comp").k.sum()
    P["k"] = P.k * P.comp.map(rt / kt.replace(0, np.nan)).fillna(0)
    P["f"] = np.sqrt(np.maximum(P.r, 1e-9) * np.maximum(P.k, 1e-9))
    for _ in range(500):
        P["f"] *= (P.r / P.groupby("occ2010").f.transform("sum").replace(0, np.nan)).fillna(0)
        P["f"] *= (P.k / P.groupby("occ2018").f.transform("sum").replace(0, np.nan)).fillna(0)
    tot = P.groupby("occ2018").f.transform("sum")
    P["share"] = np.where(tot > 0, P.f / tot.replace(0, np.nan), 1.0 / P.groupby("occ2018").occ2010.transform("count"))
    P["model"] = P.occ2010.map(to_model)
    return P.groupby(["occ2018", "model"], dropna=False).share.sum().reset_index()


def soc_matcher(c18):
    """Function mapping a SOC 2018 six-digit code to a Census 2018 occupation code."""
    pats = []
    for code, soc in zip(c18.occ2018.astype(int), c18.soc2018):
        if isinstance(soc, str) and re.fullmatch(r"\d\d-[\dX]{4}", soc):
            nz = min(len(soc) - len(soc.rstrip("0")), 3)
            core = soc[: len(soc) - nz] if nz else soc
            pats.append((soc.count("X") + nz, code, re.compile(core.replace("X", r"\d") + r"\d" * nz)))

    def match(soc6):
        hits = [(nw, code) for nw, code, rx in pats if rx.fullmatch(soc6)]
        return min(hits)[1] if hits else np.nan

    return match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "data" / "raw"))
    cache = Path(ap.parse_args().cache)
    proc = ROOT / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    model = pd.read_csv(ROOT / "data" / "original" / "ipums_variables.csv")
    model_codes = model.acs_occ_code.values

    # 1. CPS microdata -> occupation by month cells on the codes used in each month
    mon = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
    cells, totals = [], []
    for y in range(2015, 2027):
        listing = re.findall(r'href="([a-z]{3}\d\dpub\.dat\.gz)"', get(CPS.format(y=y)).decode("latin-1"))
        for f in sorted(set(listing), key=lambda s: mon[s[:3]]):
            g, tot = aggregate_month(read_cps_month(fetch(CPS.format(y=y) + f, cache / "cps" / f)), y, mon[f[:3]])
            cells.append(g); totals.append(tot)
    cell = pd.concat(cells, ignore_index=True)
    totals = pd.DataFrame(totals)
    totals.to_csv(proc / "national_totals.csv", index=False)
    build_aggregates(totals, ROOT / "data" / "original", cache / "fred" / "JTSJOR.csv").to_csv(proc / "aggregate_monthly.csv")

    # 2. occupation codes: Census 2010 (to 2019) and Census 2018 (from 2020) -> 464 model occupations
    P, c18, to_group = census_crosswalks(cache)
    to_model = to_group.where(to_group.isin(model_codes))
    emp_2010 = cell[cell.ym // 100 == 2019].groupby("occ").emp.sum() / 12
    emp_2018 = cell[cell.ym.isin([202001, 202002])].groupby("occ").emp.sum() / 2
    S18 = allocate_2018_to_model(P, to_model, emp_2010, emp_2018)
    S18.dropna(subset=["model"]).to_csv(proc / "occ2018_to_model_shares.csv", index=False)
    meas = ["emp", "unemp", "ltu", "emp_22_25", "unemp_22_25", "n_emp", "n_unemp"]
    old = cell[cell.ym <= 201912].assign(model=lambda d: d.occ.map(to_model), share=1.0)
    new = cell[cell.ym >= 202001].merge(S18, left_on="occ", right_on="occ2018", how="left")
    both = pd.concat([old, new], ignore_index=True).dropna(subset=["model"])
    both[meas] = both[meas].mul(both.share, axis=0)
    idx = pd.MultiIndex.from_product([sorted(cell.ym.unique()), model_codes], names=["ym", "model"])
    panel = both.groupby(["ym", "model"])[meas].sum().reindex(idx, fill_value=0.0).reset_index()
    panel.round(1).to_csv(proc / "panel_model_occ_month.csv.gz", index=False)

    # 3. exposure: Eloundou et al. (O*NET-SOC 2019) and Anthropic Economic Index (SOC 2018) -> model occupations
    match = soc_matcher(c18)
    el = pd.read_csv(fetch("https://raw.githubusercontent.com/openai/GPTs-are-GPTs/main/data/occ_level.csv", cache / "exposure" / "eloundou.csv"))
    o2s = pd.read_csv(fetch("https://www.onetcenter.org/taxonomy/2019/soc/2019_to_SOC_Crosswalk.csv?fmt=csv", cache / "crosswalks" / "onet2019_soc2018.csv"))
    el = el.merge(o2s.rename(columns={"O*NET-SOC 2019 Code": "onet", "2018 SOC Code": "soc6"})[["onet", "soc6"]], left_on="O*NET-SOC Code", right_on="onet")
    el6 = el.groupby("soc6")[["dv_rating_beta", "human_rating_beta"]].mean().reset_index()
    el6["occ2018"] = el6.soc6.map(match)
    x18 = el6.groupby("occ2018")[["dv_rating_beta", "human_rating_beta"]].mean().set_axis(["eloundou_gpt4_beta", "eloundou_human_beta"], axis=1)
    for tag in ("2026_03", "2026_12"):
        je = pd.read_csv(fetch(HF + urllib.parse.quote(f"labor_market_impacts/{tag}/job_exposure.csv"), cache / "exposure" / f"aei_{tag}.csv"))
        x18[f"aei_{tag}"] = je.assign(occ2018=je.occ_code.map(match)).groupby("occ2018").observed_exposure.mean()
    W = S18.dropna(subset=["model"]).assign(w=lambda d: d.occ2018.map(cell[cell.ym // 100 == 2022].groupby("occ").emp.sum() / 12).fillna(0) * d.share)
    W = W.merge(x18, left_on="occ2018", right_index=True, how="left")
    cols = list(x18.columns)

    def wmean(g, c):
        ok = g[c].notna() & (g.w > 0)
        return np.average(g.loc[ok, c], weights=g.loc[ok, "w"]) if ok.any() else g[c].mean()

    xm = pd.DataFrame({c: W.groupby("model").apply(lambda g: wmean(g, c)) for c in cols})
    xm = model.set_index("acs_occ_code")[["label", "classification"]].join(xm)
    yr = panel.assign(year=panel.ym // 100)
    xm["emp_2019"] = yr[yr.year == 2019].groupby("model").emp.mean()
    xm["emp_2022"] = yr[yr.year == 2022].groupby("model").emp.mean()
    for c in cols:                              # occupations without a score take their major group's mean
        xm[c + "_imputed"] = xm[c].isna()
        grp = xm.groupby("classification").apply(lambda g: np.average(g[c].dropna(), weights=g.loc[g[c].notna(), "emp_2022"]) if g[c].notna().any() else np.nan)
        xm[c] = xm[c].fillna(xm.classification.map(grp))
    xm.rename_axis("model").to_csv(proc / "exposure_by_model_occ.csv")
    print("panel:", panel.shape, "| exposure:", xm.shape)


if __name__ == "__main__":
    main()
