# Convenience targets for the focal-loss replica repository.
PYTHON ?= python3

.PHONY: help install test validate figures theory finite quick clean

help:
	@echo "make install   install the package (editable) and dev requirements"
	@echo "make test      run the pytest suite"
	@echo "make validate  data / geometry / bootstrap integrity checks"
	@echo "make figures   rebuild all manuscript figures from data/reference"
	@echo "make theory    recompute the RS grid and compare with the reference"
	@echo "make finite    full finite-dimensional main-curve rerun (slow)"
	@echo "make quick     quick finite-dimensional smoke test"
	@echo "make clean     remove caches and generated figures"

install:
	$(PYTHON) -m pip install -e .
	$(PYTHON) -m pip install -r requirements-dev.txt

test:
	PYTHONPATH=src MPLCONFIGDIR=/tmp/focal-replica-mpl $(PYTHON) -m pytest

validate:
	PYTHONPATH=src MPLCONFIGDIR=/tmp/focal-replica-mpl $(PYTHON) scripts/validate.py

figures:
	PYTHONPATH=src MPLCONFIGDIR=/tmp/focal-replica-mpl $(PYTHON) scripts/make_figures.py

theory:
	PYTHONPATH=src MPLCONFIGDIR=/tmp/focal-replica-mpl $(PYTHON) scripts/build_theory.py

finite:
	PYTHONPATH=src MPLCONFIGDIR=/tmp/focal-replica-mpl $(PYTHON) scripts/run_finite.py --workers 8

quick:
	PYTHONPATH=src MPLCONFIGDIR=/tmp/focal-replica-mpl $(PYTHON) scripts/run_finite.py --quick

clean:
	rm -rf .pytest_cache .matplotlib **/__pycache__ src/**/__pycache__ tests/__pycache__
	rm -f figures/*.pdf figures/*.png
