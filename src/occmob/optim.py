"""A small Levenberg-Marquardt solver for least-squares problems with autodiff Jacobians."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def levenberg_marquardt(residual, x0, iters=40, lam=1e-2, tol=1e-8, verbose=False):
    """Minimise 0.5 * sum(residual(x)**2).

    ``residual`` maps a parameter vector to a residual vector and must be traceable by
    JAX. The Jacobian comes from forward-mode differentiation, which suits problems
    with fewer parameters than residuals. Returns the solution, the loss history and
    the Jacobian at the solution (useful for a Gauss-Newton Laplace approximation).
    """
    res = jax.jit(residual)
    jac = jax.jit(jax.jacfwd(residual))
    x = jnp.asarray(x0)
    r = res(x)
    f = 0.5 * float(r @ r)
    hist = [f]
    J = jac(x)
    for it in range(iters):
        g = J.T @ r
        H = J.T @ J
        d = jnp.diag(H) + 1e-12
        accepted = False
        while lam < 1e10:
            step = jnp.linalg.solve(H + lam * jnp.diag(d), -g)
            r_new = res(x + step)
            f_new = 0.5 * float(r_new @ r_new)
            if np.isfinite(f_new) and f_new < f:
                accepted = True
                break
            lam *= 4.0
        if not accepted:
            break
        gain = f - f_new
        x, r, f = x + step, r_new, f_new
        lam = max(lam / 3.0, 1e-9)
        hist.append(f)
        J = jac(x)
        if verbose:
            print(f"  iter {it + 1:3d}  loss {f:12.4f}  lambda {lam:.1e}", flush=True)
        if gain < tol * (1.0 + f):
            break
    return x, np.array(hist), J
