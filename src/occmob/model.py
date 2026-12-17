"""Reference (NumPy) implementation of the occupational mobility labour-market model.

The model is the deterministic approximation in del Rio-Chanona, Mealy,
Beguerisse-Diaz, Lafond and Farmer (2021), "Occupational mobility and
automation: a data-driven network model", J. R. Soc. Interface 18: 20200898.
The equations were re-implemented from the paper and checked against the
numerical results the authors published with it (see tests/test_replication.py).

State, per occupation i:  e_i employed, u_i unemployed, v_i vacancies.
One time step is about 6.75 weeks in the original calibration.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FLOOR = 1e-15  # the original code floors all stocks at this value


@dataclass(frozen=True)
class Params:
    """Model parameters (defaults are the published calibration)."""

    delta_u: float = 0.016 + 1e-8   # spontaneous separation rate
    delta_v: float = 0.012 + 1e-8   # spontaneous vacancy opening rate
    gamma_u: float = 10 * (0.016 + 1e-8)  # speed of separations towards target demand
    gamma_v: float = 10 * (0.016 + 1e-8)  # speed of vacancy opening towards target demand
    tau: int = 3                    # steps after which a spell counts as long-term


def step(e, u, v, d_target, A, p: Params):
    """Advance the labour market by one time step.

    Returns the new (e, u, v) and the flows (separations, exits from unemployment).
    """
    gap = e + v - d_target
    g_u = np.minimum(e, p.gamma_u * np.maximum(0.0, gap))
    g_v = np.minimum(e, p.gamma_v * np.maximum(0.0, -gap))
    separated = p.delta_u * e + (1.0 - p.delta_u) * g_u
    opened = p.delta_v * e + (1.0 - p.delta_v) * g_v

    # search: the unemployed of i apply to j with probability proportional to v_j A_ij
    Av = A * v[None, :]
    Q = Av / Av.sum(axis=1, keepdims=True)
    s = u[:, None] * Q                      # applications from i to j
    s_j = s.sum(axis=0)
    theta = v / s_j                         # tightness of occupation j
    p_match = theta * (1.0 - np.exp(-1.0 / theta))
    F = s * p_match[None, :]                # flows of workers from i to j
    hired = F.sum(axis=0)
    exported = F.sum(axis=1)

    u_new = np.maximum(FLOOR, u + separated - exported)
    e_new = np.maximum(FLOOR, e + hired - separated)
    v_new = np.maximum(FLOOR, v + opened - hired)
    return e_new, u_new, v_new, separated, exported


def simulate(e0, u0, v0, target_demand, A, p: Params = Params(), n_steps: int = 600):
    """Run the model for ``n_steps`` and return a dict of (n_steps, n_occ) arrays.

    ``target_demand`` is a callable ``t -> array`` or an array of shape (n_steps, n_occ).
    Long-term unemployment counts workers whose spell has lasted ``p.tau`` steps or more.
    """
    e, u, v = (np.array(x, dtype=float) for x in (e0, u0, v0))
    n = e.size
    E = np.zeros((n_steps, n)); U = np.zeros((n_steps, n)); V = np.zeros((n_steps, n))
    D = np.zeros((n_steps, n)); LTU = np.zeros((n_steps, n))
    E[0], U[0], V[0] = e, u, v
    D[0] = e + u
    spells = np.zeros((p.tau, n))           # unemployed with spell length 0 .. tau-1
    long_term = np.zeros(n)                 # unemployed with spell length >= tau
    get_d = target_demand if callable(target_demand) else (lambda t: target_demand[t])
    for t in range(1, n_steps):
        d_t = np.asarray(get_d(t), dtype=float)
        u_prev = u
        e, u, v, separated, exported = step(e, u, v, d_t, A, p)
        stay = 1.0 - exported / u_prev      # share of the unemployed not hired this step
        long_term = (long_term + spells[-1]) * stay
        spells[1:] = spells[:-1] * stay[None, :]
        spells[0] = separated
        E[t], U[t], V[t], D[t], LTU[t] = e, u, v, d_t, long_term
    return {"E": E, "U": U, "V": V, "D": D, "LTU": LTU}


# ---------------------------------------------------------------- demand paths

def restructured_demand(d0, automated_share, demand_scale: float = 1.0):
    """Demand after automation removes ``automated_share`` of each occupation's hours.

    Total labour demand is held constant: hours per worker fall for everyone.
    """
    d0 = np.asarray(d0, dtype=float)
    hours = d0 * (1.0 - np.asarray(automated_share, dtype=float))
    return demand_scale * hours * d0.sum() / hours.sum()


def sigmoid_path(d0, d_final, t_shock: int, shock_duration: float, level: float = 0.9999):
    """Target demand moving from ``d0`` to ``d_final`` along a sigmoid that starts at ``t_shock``."""
    half = shock_duration / 2.0
    k = -np.log(1.0 / level - 1.0) / half

    def d(t):
        if t < t_shock:
            return d0
        return d0 + (d_final - d0) / (1.0 + np.exp(-k * (t - (half + t_shock))))

    return d


def cycle_path(d0, t_shock: int, amplitude: float, period: float):
    """Sinusoidal business cycle in aggregate demand, as used for the Beveridge curve."""

    def d(t):
        if t < t_shock:
            return d0
        return d0 * (1.0 - amplitude * np.sin((2.0 * np.pi / period) * (t + t_shock)))

    return d


def business_cycle_period(tau: int, start_year: int = 2008, finish_year: int = 2018) -> int:
    """Number of steps of one business cycle under the original time-step convention."""
    dt_weeks = 27.0 / (tau + 1)
    return int((finish_year - start_year) * (52.0 / dt_weeks) / 0.75) + 1


def complete_network(n: int):
    """Benchmark network in which every occupation is equally reachable."""
    return np.ones((n, n)) / n
