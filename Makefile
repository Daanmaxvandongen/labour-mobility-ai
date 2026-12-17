.PHONY: all test calibrate analysis mechanism figures paper docs clean

# folder with the monthly survey files, as scripts/build_panel.py downloads them (only `make mechanism` needs it)
CPS_DIR ?= data/raw/cps

all: test calibrate analysis figures paper

test:
	pytest -q

calibrate:
	python scripts/run_calibration.py

analysis:
	python scripts/run_analysis.py
	python scripts/run_spillover_checks.py
	python scripts/run_estimation_checks.py

# Unemployment and job finding by exposure group from the survey files. Not part of `make all`: it needs
# the raw monthly files of 2022 and 2026 (about 0.2 GB). Its results are in results/mechanism*.
mechanism:
	python scripts/run_mechanism_checks.py --cps-dir $(CPS_DIR)

figures:
	python scripts/make_figures.py
	python scripts/make_tables.py

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error when_workers_move.tex

docs:
	mkdocs build --strict

clean:
	cd paper && latexmk -C when_workers_move.tex
