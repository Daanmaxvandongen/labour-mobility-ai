# The model

The model is the occupational mobility model of del Rio-Chanona, Mealy, Beguerisse-Díaz, Lafond and Farmer (2021),
in its deterministic approximation. This page states the equations as implemented in `occmob.model` (NumPy) and
`occmob.jaxmodel` (JAX). Both give the same numbers to floating-point precision.

## State

Each occupation \(i\) has employed workers \(e_i\), unemployed workers \(u_i\) (counted by the occupation of their last job)
and open vacancies \(v_i\). One time step is 6.75 weeks.

## One step

**Demand gap.** Realised labour demand is \(e_i + v_i\). Target demand \(d_i^\dagger(t)\) is given from outside the model.

\[
\text{gap}_i = e_i + v_i - d_i^\dagger
\]

**Separations and vacancy openings.** Both have a spontaneous part and a part that closes the gap.

\[
\begin{aligned}
g^u_i &= \min\{e_i,\ \gamma_u \max(0, \text{gap}_i)\}, &\quad \text{separated}_i &= \delta_u e_i + (1-\delta_u)\, g^u_i \\
g^v_i &= \min\{e_i,\ \gamma_v \max(0, -\text{gap}_i)\}, &\quad \text{opened}_i &= \delta_v e_i + (1-\delta_v)\, g^v_i
\end{aligned}
\]

**Search.** Each unemployed worker sends one application per step. A worker from occupation \(i\) applies to occupation \(j\)
with probability proportional to the mobility network weight \(A_{ij}\) times the vacancies in \(j\).

\[
q_{ij} = \frac{v_j A_{ij}}{\sum_k v_k A_{ik}}, \qquad s_{ij} = u_i\, q_{ij}, \qquad s_j = \sum_i s_{ij}
\]

**Matching.** A vacancy picks one of its applicants at random. With tightness \(\theta_j = v_j / s_j\), an application succeeds with probability

\[
p_j = \theta_j \left(1 - e^{-1/\theta_j}\right), \qquad F_{ij} = s_{ij}\, p_j .
\]

**Update.**

\[
\begin{aligned}
u_i &\leftarrow u_i + \text{separated}_i - \sum_j F_{ij} \\
e_i &\leftarrow e_i + \sum_j F_{ji} - \text{separated}_i \\
v_i &\leftarrow v_i + \text{opened}_i - \sum_j F_{ji}
\end{aligned}
\]

Long-term unemployment is tracked by spell length: workers who have been unemployed for more than \(\tau = 3\) steps
(27 weeks) count as long-term unemployed.

## Parameters

| Symbol | Meaning | Published value |
|---|---|---|
| \(\delta_u\) | spontaneous separation rate per step | 0.016 |
| \(\delta_v\) | spontaneous vacancy opening rate per step | 0.012 |
| \(\gamma_u\) | speed at which excess employment is shed | 0.16 |
| \(\gamma_v\) | speed at which missing employment is advertised | 0.16 |
| \(A\) | occupational mobility network, 464 x 464 | Mealy et al. (2018) |

## What this package adds

**A rest point at the data.** In the published model all occupations share the same spontaneous rates, so their
unemployment rates converge. `occmob.aishock.rest_point` finds a turnover multiplier \(m_i\) on both spontaneous
rates, vacancies \(v_i\) and target demand \(d_i^\dagger\) for every occupation such that observed employment and
unemployment do not move: hires into each occupation equal exits from unemployment out of it, separations equal those
exits, and vacancy openings equal hires.

**Exposure shock.** Target demand for occupation \(i\) is

\[
d_i^\dagger(t) = a(t)\; \frac{d_i^\dagger(0)\, e^{\lambda g_i t}\, \bigl(1 - \kappa\, x_i\, r(t)\bigr)}{\text{normalisation}}
\]

where \(a(t)\) is an aggregate demand index, \(g_i\) a pre-period trend, \(\lambda\) the share of the trend that persists,
\(x_i\) an AI exposure score, \(r(t)\) a ramp from zero to one, and \(\kappa\) the share of a fully exposed occupation's
labour demand that is removed once the ramp is complete. Under the *reallocation* closure the normalisation keeps total
demand unchanged, so demand moves to less exposed occupations. Under the *displacement* closure the removed demand is not
replaced. The argument `replaced` of `occmob.aishock.run` sets anything in between: the share of the removed demand that
reappears in other occupations. The closure and the demand index enter only as a product, so displacement with index
\(a(t)\) is the same simulation as reallocation with a correspondingly lower index. The closure is an assumption about
what demand would have been without the shock, and data on occupations cannot test it. The arguments `destination`
and `added` put demand back in particular occupations instead of in proportion to size; if a configuration passed to
`occmob.inference` carries `destination`, the amount is estimated as a seventh parameter.

**Gradients.** `occmob.jaxmodel.simulate` is written with `jax.lax.scan`, and the search and matching block uses three
matrix-vector products instead of the matrix of bilateral flows. The whole simulation can be differentiated
with respect to the parameters, the demand path and the shock size, at about the cost of one simulation. Calibration
(`occmob.calibrate`) and inference (`occmob.inference`) use these gradients.
