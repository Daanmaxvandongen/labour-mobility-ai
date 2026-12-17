# Reproducing the paper

Everything in the paper comes from five scripts. The data they need are in the repository.

```bash
git clone https://github.com/Daanmaxvandongen/labour-mobility-ai.git
cd labour-mobility-ai
pip install -e ".[jax,paper,dev]"
make all
```

`make all` runs, in order:

| Step | Command | What it does | Time on two CPU cores |
|---|---|---|---|
| 1 | `pytest` | Checks the model against the published results of del Rio-Chanona et al. (2021) and tests the new code on small synthetic economies | about 20 seconds |
| 2 | `python scripts/run_calibration.py` | Calibrates the model to unemployment and job openings, 2001 to 2019 | about 30 seconds |
| 3 | `python scripts/run_analysis.py` | Finds the 2022 rest point, fits the demand index, estimates the shock size three ways, runs the robustness variants, the backtest and the spillover experiments | about 4 minutes |
| 3b | `python scripts/run_spillover_checks.py` | Repeats the spillover experiment with partial replacement of the lost demand, other model parameters, other exposure measures and other destinations for the replaced demand, and compares the fit of the closures on the 2022 to 2026 data | about 1 minute |
| 4 | `python scripts/make_figures.py` and `python scripts/make_tables.py` | Draws the figures and writes the LaTeX tables and the numbers quoted in the text | seconds |
| 5 | `latexmk -pdf` in `paper/` | Compiles the paper | seconds |

Results land in `results/` (JSON and CSV). The paper reads its tables and every estimate quoted in the text from files
generated in step 4, so the PDF cannot drift from the results.

## Rebuilding the data

The processed files in `data/processed/` were built by `scripts/build_panel.py` from public sources: 142 monthly
Current Population Survey files from the US Census Bureau, the Census occupation crosswalks, the exposure scores of
Eloundou et al. and the Anthropic Economic Index. The script downloads about 1.4 GB. It consolidates steps that were
run one by one: its last step (the aggregate series) is verified against the committed file, the download and
harmonisation steps have not yet been re-run end to end from that file. You do not need to run it to reproduce the paper.

## Environment

`requirements-lock.txt` lists the exact package versions used for the results in the paper.
The tests run on every commit through GitHub Actions (`.github/workflows/tests.yml`).

## Determinism

The calibration and the mode-finding steps are deterministic. Variational inference and the Metropolis sampler use fixed
seeds. Small differences across machines (last digits) can come from linear-algebra libraries.
