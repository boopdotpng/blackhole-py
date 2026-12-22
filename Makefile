PYTHON ?= /home/boop/tenstorrent/.venv/bin/python
LAKE ?= $(HOME)/.elan/bin/lake

.PHONY: fw fw-clean lean test test-card viz viz-cli inkling-golden inkling-gen clean

fw:
	$(MAKE) -C fw

fw-clean:
	$(MAKE) -C fw clean

lean:
	$(LAKE) -d lean build

test:
	PYTHONPATH=. DEV=CPU $(PYTHON) -m unittest discover -s tests -v

test-card: fw
	PYTHONPATH=. DEV=TT $(PYTHON) -m unittest discover -s tests -v

viz:
	PYTHONPATH=. $(PYTHON) -m tinybh.viz.serve

viz-cli:
	PYTHONPATH=. $(PYTHON) -m tinybh.viz.cli --list

inkling-golden: fw
	PYTHONPATH=.:/home/boop/tenstorrent/.venv/lib/python3.14/site-packages DEV=TT /usr/bin/python3 models/inkling/test_golden.py

inkling-gen: fw
	PYTHONPATH=.:/home/boop/tenstorrent/.venv/lib/python3.14/site-packages DEV=TT /usr/bin/python3 models/inkling/generate.py

clean: fw-clean
	find . -name __pycache__ -type d -exec rm -rf {} +
