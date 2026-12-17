"""Differentiable (JAX) implementation of the occupational mobility model.

Same equations as :mod:`occmob.model`, written with ``jax.lax.scan`` so that the
whole simulation can be differentiated with respect to its parameters and to the
target-demand path. Use 64-bit floats to reproduce the reference results:

    import jax; jax.config.update("jax_enable_x64", True)
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

FLOOR = 1e-15


class Theta(NamedTuple):
    """Continuous model parameters (defaults are the published calibration)."""

    delta_u: float = 0.016 + 1e-8
    delta_v: float = 0.012 + 1e-8
    gamma_u: float = 10 * (0.016 + 1e-8)
    gamma_v: float = 10 * (0.016 + 1e-8)


def step(e, u, v, d_target, A, theta: Theta):
    """One time step. Returns new (e, u, v) and the flows (separated, exported)."""
    gap = e + v - d_target
    g_u = jnp.minimum(e, theta.gamma_u * jnp.maximum(0.0, gap))
    g_v = jnp.minimum(e, theta.gamma_v * jnp.maximum(0.0, -gap))
    separated = theta.delta_u * e + (1.0 - theta.delta_u) * g_u
    opened = theta.delta_v * e + (1.0 - theta.delta_v) * g_v

    # Search and matching. The reference implementation builds the n-by-n matrix of
    # application flows; here the same sums are written as three matrix-vector products,
    # which gives identical results and keeps reverse-mode differentiation cheap.
    reach = A @ v                              # vacancies within reach, by origin occupation
    w = u / reach                              # applications per reachable vacancy, by origin
    applications = A.T @ w                     # applications per vacancy, by destination
    tight = 1.0 / applications
    p_match = tight * (1.0 - jnp.exp(-1.0 / tight))
    hired = v * applications * p_match         # sum over origins of the flow F_ij
    exported = w * (A @ (v * p_match))         # sum over destinations of the flow F_ij

    u_new = jnp.maximum(FLOOR, u + separated - exported)
    e_new = jnp.maximum(FLOOR, e + hired - separated)
    v_new = jnp.maximum(FLOOR, v + opened - hired)
    return e_new, u_new, v_new, separated, exported


def simulate(e0, u0, v0, demand, A, theta: Theta = Theta(), tau: int = 3):
    """Simulate the model along a target-demand path.

    Parameters
    ----------
    e0, u0, v0 : arrays of shape (n,)
        Initial employment, unemployment and vacancies.
    demand : array of shape (T, n)
        Target demand at each step. Row 0 is not used (it is the initial period).
    A : array of shape (n, n)
        Row-stochastic occupational mobility network.
    theta : Theta
        Continuous parameters. Gradients flow through all of them.
    tau : int
        Spell length (in steps) from which unemployment counts as long-term.

    Returns
    -------
    dict of arrays of shape (T, n): ``E``, ``U``, ``V``, ``LTU``.
    """
    e0, u0, v0 = (jnp.asarray(x) for x in (e0, u0, v0))
    n = e0.shape[0]
    spells0 = jnp.zeros((tau, n), dtype=e0.dtype)
    long0 = jnp.zeros(n, dtype=e0.dtype)

    def body(carry, d_t):
        e, u, v, spells, long_term = carry
        e2, u2, v2, separated, exported = step(e, u, v, d_t, A, theta)
        stay = 1.0 - exported / u
        long2 = (long_term + spells[-1]) * stay
        spells2 = jnp.concatenate([separated[None, :], spells[:-1] * stay[None, :]], axis=0)
        return (e2, u2, v2, spells2, long2), (e2, u2, v2, long2)

    _, (E, U, V, LTU) = lax.scan(body, (e0, u0, v0, spells0, long0), jnp.asarray(demand)[1:])
    first = lambda x0, X: jnp.concatenate([x0[None, :], X], axis=0)
    return {"E": first(e0, E), "U": first(u0, U), "V": first(v0, V), "LTU": first(long0, LTU)}


def demand_from_exposure(d0, exposure, kappa, logistic_time):
    """Target-demand path for an exposure-proportional shock.

    ``exposure`` is an occupation-level score in [0, 1]; ``kappa`` scales it into the
    share of each occupation's hours that is removed once the shock is complete;
    ``logistic_time`` is an array of shape (T,) in [0, 1] giving how far the shock
    has progressed at each step. Total demand is held constant, as in the original
    automation experiment.
    """
    d0 = jnp.asarray(d0)
    hours = d0 * (1.0 - kappa * jnp.asarray(exposure))
    d_final = hours * d0.sum() / hours.sum()
    return d0[None, :] + jnp.asarray(logistic_time)[:, None] * (d_final - d0)[None, :]


simulate_jit = jax.jit(simulate, static_argnames=("tau",))
