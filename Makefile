PY ?= python

.PHONY: install data run evaluate test all clean

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) scripts/download_data.py

run:
	$(PY) scripts/run_experiment.py

evaluate:
	$(PY) scripts/evaluate.py

test:
	$(PY) -m pytest

all: data run evaluate

clean:
	rm -rf results/predictions results/logs .pytest_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
