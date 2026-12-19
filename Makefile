.PHONY: help test analyze figures compile-check lint clean

PYTHON ?= python3

help:
	@echo "SafeT2I-GRPO Makefile Targets"
	@echo "  make test          Run unit test suite (zero-GPU)"
	@echo "  make analyze       Analyze saved prediction artifacts & thesis tables"
	@echo "  make figures       Regenerate crisp SVG diagrams & benchmark plots"
	@echo "  make compile-check Byte-compile all Python modules"
	@echo "  make lint          Run ruff (if installed)"
	@echo "  make clean         Remove Python caches"

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

analyze:
	PYTHONPATH=src $(PYTHON) scripts/analyze_predictions.py

figures:
	PYTHONPATH=src $(PYTHON) scripts/generate_figures.py

compile-check:
	$(PYTHON) -m compileall -q src scripts tests

lint:
	ruff check src scripts tests

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".ruff_cache" -exec rm -rf {} +
