# Changelog

## 0.1.0 (2026-12-17)

First version.

- `occmob.model`: NumPy implementation of the occupational mobility model of del Rio-Chanona et al. (2021),
  reproducing the published automation and business-cycle results to floating-point precision.
- `occmob.jaxmodel`: the same model in JAX, differentiable with respect to parameters and demand paths.
- `occmob.calibrate`: calibration to aggregate unemployment and job openings by Levenberg-Marquardt through the simulator,
  with a latent demand index and a Laplace approximation for parameter uncertainty.
- `occmob.aishock`: rest point of the model at an observed cross-section (occupation-specific turnover),
  exposure-proportional demand shocks with reallocation and displacement closures.
- `occmob.optim`: Levenberg-Marquardt with forward-mode Jacobians.
- `occmob.inference`: posterior for the shock size by Laplace approximation, full-rank Gaussian variational inference
  and parallel random-walk Metropolis chains with a convergence statistic.
- Data: harmonised panel of employment and unemployment for 464 occupations from the Current Population Survey,
  January 2015 to November 2026, and AI exposure scores mapped to the same occupations.
- Paper: "When workers move: occupational mobility and what exposure comparisons miss about AI" (working paper draft).
- Checks on the spillover experiment (`scripts/run_spillover_checks.py`): partial replacement of the lost demand
  (`replaced` in `occmob.aishock`), other parameters and exposure measures, the fit of the two closures on the data
  (`occmob.inference.profile_kappa`), and demand that reappears in particular occupations (`destination` and `added`
  in `occmob.aishock`, estimated as a seventh parameter by `occmob.inference`).
- Tests, continuous integration, documentation site.
