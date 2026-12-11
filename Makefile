PYTHON ?= python3
SEED   ?= 0

.PHONY: all install test gradcheck baseline symmetry seeds sweeps linear report clean help

help:
	@echo "Targets:"
	@echo "  install    install Python dependencies"
	@echo "  test       run shape, gradient-check, and symmetry tests"
	@echo "  gradcheck  experiment 01: finite-difference check (error vs epsilon)"
	@echo "  baseline   experiment 02: network vs logistic regression on XOR"
	@echo "  symmetry   experiment 03: identical vs random initialization"
	@echo "  seeds      experiment 04: many seeds, random and identical init (~4 min)"
	@echo "  sweeps     experiment 05: init scale, width, learning rate"
	@echo "  linear     experiment 06: linearized symmetry breaking vs escape times"
	@echo "  all        run every experiment and regenerate results/"
	@echo "  report     build report/main.pdf"
	@echo "  clean      remove generated results and caches"

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	PYTHONPATH=. $(PYTHON) -m pytest tests -q

results/figures results/tables:
	mkdir -p $@

gradcheck: | results/figures
	PYTHONPATH=. $(PYTHON) experiments/01_gradient_check.py --seed $(SEED)

baseline: | results/figures
	PYTHONPATH=. $(PYTHON) experiments/02_baseline.py --seed $(SEED)

symmetry: | results/figures
	PYTHONPATH=. $(PYTHON) experiments/03_symmetry.py --seed $(SEED)

seeds: | results/figures results/tables
	PYTHONPATH=. $(PYTHON) experiments/04_seed_sweep.py

sweeps: | results/figures results/tables
	PYTHONPATH=. $(PYTHON) experiments/05_param_sweeps.py

linear: | results/figures
	PYTHONPATH=. $(PYTHON) experiments/06_linearization.py --seed $(SEED)

all: test gradcheck baseline symmetry seeds sweeps linear

report:
	cd report && latexmk -pdf -interaction=nonstopmode main.tex

clean:
	rm -rf results/figures/* results/tables/*
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache