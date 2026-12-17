.PHONY: all test calibrate analysis figures paper docs clean

all: test calibrate analysis figures paper

test:
	pytest -q

calibrate:
	python scripts/run_calibration.py

analysis:
	python scripts/run_analysis.py
	python scripts/run_spillover_checks.py

figures:
	python scripts/make_figures.py
	python scripts/make_tables.py

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error when_workers_move.tex

docs:
	mkdocs build --strict

clean:
	cd paper && latexmk -C when_workers_move.tex
