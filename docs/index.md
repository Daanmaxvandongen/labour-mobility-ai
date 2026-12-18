# occmob

`occmob` is a Python package for the occupational mobility model of the labour market of del Rio-Chanona, Mealy,
Beguerisse-Díaz, Lafond and Farmer (2021), with a differentiable version, calibration and inference tools, and an
application to AI exposure in the United States from 2022 to 2026.

It accompanies the working paper *When Workers Move: What Occupational AI Exposure Can Tell Us About Aggregate Unemployment*.

## What you can do with it

- Run the published model and reproduce its automation and business-cycle results exactly.
- Differentiate a simulation with respect to its parameters, the demand path or the size of a shock.
- Calibrate the model to aggregate unemployment and job openings with a latent demand index.
- Start the model from an observed cross-section of employment and unemployment that is a rest point.
- Feed in a demand shock proportional to an exposure score, with demand either reallocated or lost.
- Estimate the size of such a shock from occupation data with a Laplace approximation, variational inference or
  a Metropolis sampler.

## Where to start

| If you want to | Go to |
|---|---|
| See the model run in ten minutes | [Tutorial](tutorial.ipynb) |
| Read the equations as implemented | [The model](model.md) |
| Reproduce the paper | [Reproducing the paper](reproduce.md) |
| Look up a function | [Function reference](reference.md) |

## Install

```bash
pip install -e ".[jax]"
```

The NumPy reference model needs only NumPy and pandas. Everything that uses gradients needs JAX and Optax.

## Tests

```bash
pytest -q
```

The test suite checks the model against the numerical results published with the 2021 paper, checks gradients against
finite differences, and tests the calibration, rest-point and inference code on small synthetic economies. It runs on
every commit.
