"""Replication tests.

The reference values in ``tests/data/reference_2021.npz`` are samples (every 25th
step, all 464 occupations) of the numerical results published by
del Rio-Chanona et al. (2021) with their paper (Zenodo record 4453162, CC BY 4.0).
The model must reproduce them to floating-point precision.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from occmob import model as om

ROOT = Path(__file__).resolve().parents[1]
ORIG = ROOT / "data" / "original"
REF = np.load(Path(__file__).parent / "data" / "reference_2021.npz")
STEPS = REF["steps"]
RTOL = 1e-10


@pytest.fixture(scope="module")
def inputs():
    A = np.genfromtxt(ORIG / "occupational_mobility_network.csv", delimiter=",")
    emp = pd.read_csv(ORIG / "ipums_employment_2016.csv")["IPUMS_CPS_av_monthly_employment_whole_period"].values
    p_auto = pd.read_csv(ORIG / "ipums_variables.csv")["auto_prob_average"].values
    par = om.Params()
    e0 = emp.astype(float)
    return dict(A=A, e0=e0, u0=par.delta_u * e0, v0=par.delta_v * e0, p_auto=p_auto, par=par)


def automation_path(inp):
    d0 = inp["e0"] + inp["u0"]
    d_f = om.restructured_demand(d0, inp["p_auto"])
    return om.sigmoid_path(d0, d_f, t_shock=100, shock_duration=30 * 52 / 6.75)


@pytest.mark.parametrize("net", ["omn", "kn"])
def test_automation_shock_matches_published_results(inputs, net):
    A = inputs["A"] if net == "omn" else om.complete_network(len(inputs["e0"]))
    out = om.simulate(inputs["e0"], inputs["u0"], inputs["v0"], automation_path(inputs), A, inputs["par"], n_steps=600)
    for key in ("E", "U", "V", "LTU"):
        np.testing.assert_allclose(out[key][STEPS], REF[f"auto_{net}_{key}"], rtol=RTOL, atol=1e-6)


def test_beveridge_cycle_matches_published_results(inputs):
    d0 = inputs["e0"] + inputs["u0"]
    period = om.business_cycle_period(inputs["par"].tau)
    assert period == 103
    out = om.simulate(inputs["e0"], inputs["u0"], inputs["v0"], om.cycle_path(d0, 80, 0.065, period), inputs["A"], inputs["par"], n_steps=600)
    for key in ("E", "U", "V"):
        np.testing.assert_allclose(out[key][STEPS], REF[f"cycle_omn_{key}"], rtol=RTOL, atol=1e-6)


def test_network_is_row_stochastic(inputs):
    np.testing.assert_allclose(inputs["A"].sum(axis=1), 1.0, atol=1e-9)
    assert inputs["A"].shape == (464, 464)


def test_jax_version_matches_reference_and_gradients(inputs):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from occmob import jaxmodel as oj

    path = automation_path(inputs)
    D = np.stack([path(t) for t in range(300)])
    ref = om.simulate(inputs["e0"], inputs["u0"], inputs["v0"], path, inputs["A"], inputs["par"], n_steps=300)
    out = oj.simulate(inputs["e0"], inputs["u0"], inputs["v0"], D, inputs["A"], oj.Theta(), tau=3)
    for key in ("E", "U", "V", "LTU"):
        np.testing.assert_allclose(np.asarray(out[key]), ref[key], rtol=1e-9, atol=1e-6)

    def loss(vec):
        o = oj.simulate(inputs["e0"], inputs["u0"], inputs["v0"], D, inputs["A"], oj.Theta(*vec), tau=3)
        return jnp.mean(o["U"][100:].sum(1) / (o["U"][100:].sum(1) + o["E"][100:].sum(1)))

    vec0 = jnp.array(list(oj.Theta()))
    grad = np.asarray(jax.grad(loss)(vec0))
    for i in range(4):
        h = 1e-6 * float(vec0[i])
        fd = (float(loss(vec0.at[i].add(h))) - float(loss(vec0.at[i].add(-h)))) / (2 * h)
        assert abs(grad[i] - fd) <= 1e-5 * max(1.0, abs(fd))
