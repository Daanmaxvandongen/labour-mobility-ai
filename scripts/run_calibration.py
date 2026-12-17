"""Calibrate the model to aggregate unemployment and job openings, 2001 to 2019.

Usage:  python scripts/run_calibration.py

Estimates the four structural parameters and the aggregate demand index by
Levenberg-Marquardt with Jacobians taken through the simulator, then repeats the fit with the published parameters held
fixed for comparison. Writes results/calibration.json and results/calibration_fit.csv.
Takes a few minutes on two CPU cores.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jax
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from occmob.calibrate import STEPS_PER_YEAR, fit_aggregate, to_model_grid  # noqa: E402
from occmob.jaxmodel import Theta  # noqa: E402

START, END = "2001-01-01", "2019-12-01"


def load():
    orig = ROOT / "data" / "original"
    agg = pd.read_csv(ROOT / "data" / "processed" / "aggregate_monthly.csv", parse_dates=["date"]).set_index("date")
    A = np.genfromtxt(orig / "occupational_mobility_network.csv", delimiter=",")
    e0 = pd.read_csv(orig / "ipums_employment_2016.csv")["IPUMS_CPS_av_monthly_employment_whole_period"].values / 1e6
    win = agg.loc[START:END]
    n_steps = int(round(len(win) / 12 * STEPS_PER_YEAR))
    mid = (win.index + pd.Timedelta(days=14)).values
    start = str(win.index[0].date() + pd.Timedelta(days=14))
    u_obs = to_model_grid(mid, win.urate_sa.values / 100, start, n_steps)
    v_obs = to_model_grid(mid, win.job_openings_rate.values / 100, start, n_steps)
    return u_obs, v_obs, e0, A, n_steps


def rmse_pp(a, b):
    return float(100 * np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main(iters=40):
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    u_obs, v_obs, e0, A, n_steps = load()
    names = ("delta_u", "delta_v", "gamma_u", "gamma_v")
    year = 2001 + 1 / 24 + np.arange(n_steps) / STEPS_PER_YEAR

    fit = fit_aggregate(u_obs, v_obs, e0, A, iters=iters)
    res = {
        "window": [START, END], "n_steps": n_steps, "names": names,
        "theta": [float(x) for x in fit["theta"]], "theta_sd": [float(x) for x in fit["theta_sd"]],
        "theta_corr": np.asarray(fit["theta_corr"]).round(4).tolist(), "theta_published": [float(x) for x in Theta()],
        "loss": float(fit["loss"][-1]), "iterations": int(len(fit["loss"]) - 1),
        "rmse_pp": {"u": rmse_pp(fit["u_fit"], u_obs), "v": rmse_pp(fit["v_fit"], v_obs)},
    }
    (out / "calibration.json").write_text(json.dumps(res, indent=2))
    frame = pd.DataFrame({"year": year, "u_obs": u_obs, "v_obs": v_obs, "u_fit": fit["u_fit"], "v_fit": fit["v_fit"], "a": fit["a"]})
    frame.to_csv(out / "calibration_fit.csv", index=False)
    pd.DataFrame({"loss": fit["loss"]}).to_csv(out / "calibration_loss.csv", index=False)

    # comparison: the published parameters, with only the demand index estimated
    ref = fit_aggregate(u_obs, v_obs, e0, A, iters=iters, fix_theta=True)
    res["loss_published_theta"] = float(ref["loss"][-1])
    res["rmse_pp_published_theta"] = {"u": rmse_pp(ref["u_fit"], u_obs), "v": rmse_pp(ref["v_fit"], v_obs)}
    (out / "calibration.json").write_text(json.dumps(res, indent=2))
    frame.assign(u_fit_published=ref["u_fit"], v_fit_published=ref["v_fit"]).to_csv(out / "calibration_fit.csv", index=False)
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
