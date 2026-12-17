"""Draw the paper's figures from the files in results/.

Usage:  python scripts/make_figures.py      (writes paper/figures/*.png)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BLUE, ORANGE, GREY, BLACK, PALE = "#1F5FA8", "#B85C14", "#6B6B6B", "#111111", "#C9D6E8"
WIDTH = 7.2          # inches: full text width


def style():
    """Typography and frame: 9 pt titles and axis labels, 8 pt legends and notes, 7 pt ticks."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titleweight": "regular", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def letter(ax, s, dx=-0.16):
    ax.text(dx, 1.03, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom", ha="left")


def fig_calibration():
    d = pd.read_csv(RES / "calibration_fit.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    panels = (("u_obs", "u_fit", "Unemployment rate (%)", "a", "The model tracks unemployment ..."),
              ("v_obs", "v_fit", "Job openings rate (%)", "b", "... and job openings, 2001 to 2019"))
    for ax, (obs, fit, name, s, title) in zip(axes, panels):
        ax.plot(d.year, 100 * d[obs], color=BLACK, lw=1.0, label="Data")
        ax.plot(d.year, 100 * d[fit], color=BLUE, lw=1.5, ls=(0, (4, 1.5)), label="Calibrated model")
        ax.set_xlabel("Year"); ax.set_ylabel(name); ax.set_title(title)
        ax.set_xticks(range(2001, 2020, 3)); ax.margins(x=0.02, y=0.07)
        letter(ax, s)
    axes[1].legend(loc="upper left", handlelength=2.6, bbox_to_anchor=(0.06, 1.0))
    fig.tight_layout(w_pad=2.2)
    return fig


def fig_estimate():
    res = json.loads((RES / "analysis.json").read_text())
    draws = pd.read_csv(RES / "posterior_draws.csv").kappa.values
    rob = pd.read_csv(RES / "robustness.csv")
    h = res["headline"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3), gridspec_kw=dict(width_ratios=[1, 0.95]))
    ax = axes[0]
    ax.hist(draws, bins=45, density=True, color=PALE, edgecolor="white", linewidth=0.3, label="Metropolis draws")
    xs = np.linspace(draws.min() - 0.02, draws.max() + 0.02, 400)
    normal = lambda m, s: np.exp(-0.5 * ((xs - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    ax.plot(xs, normal(h["vi"]["mean"], h["vi"]["sd"]), color=BLUE, lw=1.6, label="Variational")
    ax.plot(xs, normal(h["laplace"]["mean"], h["laplace"]["sd"]), color=ORANGE, lw=1.4, ls=(0, (4, 1.5)), label="Laplace")
    peak = normal(h["vi"]["mean"], h["vi"]["sd"]).max()
    ax.plot([0, 0], [0, peak], color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("Shock size $\\kappa$"); ax.set_ylabel("Posterior density")
    ax.set_title("Three estimators, one posterior"); ax.margins(x=0.0, y=0.0); ax.set_ylim(0, peak * 1.5)
    ax.legend(loc="upper left", handlelength=2.4)
    letter(ax, "a")
    ax = axes[1]
    yy = np.arange(len(rob))[::-1]
    ax.errorbar(rob.kappa, yy, xerr=[rob.kappa - rob.lo, rob.hi - rob.kappa], fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.1, capsize=2.2, ms=4)
    ax.axvline(0, color=GREY, lw=0.8, ls=":")
    ax.set_yticks(yy); ax.set_yticklabels(rob.variant); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("$\\kappa$: mode and 95% interval"); ax.set_title("No specification excludes zero"); ax.margins(y=0.06)
    letter(ax, "b", dx=-1.02)
    fig.tight_layout(w_pad=1.2)
    return fig


def fig_spillover():
    sp = pd.read_csv(RES / "spillover.csv")
    hi = sp[(sp.scenario == "upper bound (97.5%)") & (sp.network == "omn")].set_index("closure")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0))
    ax = axes[0]
    series = (("displacement", ORANGE, "s", (0, (4, 1.5)), "Demand is lost"), ("reallocation", BLUE, "o", "-", "Demand moves elsewhere"))
    for clo, col, mk, ls, name in series:
        ax.plot(range(1, 6), [hi.loc[clo, f"du_q{j}"] for j in range(1, 6)], color=col, marker=mk, ms=5, lw=1.5, ls=ls, label=name)
    ax.axhline(0, color=GREY, lw=0.8, ls=":")
    ax.set_xticks(range(1, 6)); ax.set_xlabel("Exposure group (1 = least exposed)"); ax.set_ylabel("Change in unemployment rate (pp)")
    ax.set_title("Lost demand hits every group"); ax.margins(x=0.08, y=0.12)
    ax.legend(loc="center right", handlelength=2.6, bbox_to_anchor=(1.0, 0.42))
    letter(ax, "a")
    ax = axes[1]
    order = ("reallocation", "displacement")
    xx = np.arange(2)
    true = [hi.loc[c, "agg_du_pp"] for c in order]
    implied = [hi.loc[c, "did_implied_agg_pp"] for c in order]
    ax.bar(xx - 0.19, true, width=0.36, color=BLUE, label="True change\nin the model")
    ax.bar(xx + 0.19, implied, width=0.36, color="#D9D9D9", edgecolor=GREY, hatch="///", linewidth=0.6, label="Implied by\nthe regression")
    ax.text(xx[1] - 0.19, true[1], f"{true[1]:.1f}", ha="center", va="bottom", fontsize=8)
    ax.text(xx[1] + 0.19, implied[1], f"{implied[1]:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels(["Demand moves\nelsewhere", "Demand\nis lost"], fontsize=9)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Aggregate unemployment rate (pp)"); ax.set_title("The regression misses the aggregate")
    low = min(0.0, min(implied + true))
    if low < 0:
        ax.axhline(0, color=BLACK, lw=0.7)
    ax.margins(x=0.12); ax.set_ylim(low * 1.15, max(true) * 1.15)
    ax.legend(loc="upper left", handlelength=1.6, labelspacing=0.9)
    letter(ax, "b")
    fig.tight_layout(w_pad=2.2)
    return fig


FIGURES = {"fig1_calibration.png": fig_calibration, "fig2_estimate.png": fig_estimate, "fig3_spillover.png": fig_spillover}


def main():
    style()
    out = ROOT / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for name, make in FIGURES.items():
        fig = make()
        fig.savefig(out / name)
        plt.close(fig)
        print("wrote", out / name)


if __name__ == "__main__":
    main()
