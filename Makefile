# Reproduce from the repository root: make test tiny study facebook documents
# PDFs require latexmk and TeX Live with Beamer, TikZ, Libertine and Source Sans Pro.
# Input graph: Stanford SNAP, https://snap.stanford.edu/data/ego-Facebook.html
PYTHON ?= python3
BUILD := build
RESULTS := results
export OPENBLAS_NUM_THREADS := 1

.PHONY: study tiny facebook test figures documents
study:
	$(PYTHON) -m underdog study --out $(RESULTS)
tiny:
	$(PYTHON) -m underdog tiny --out $(RESULTS)
# Use the reference scorer if the optional Numba accelerator is unavailable.
facebook: SCORING = $(shell $(PYTHON) -c "from importlib.util import find_spec; print('--compiled' if find_spec('numba') else '')")
facebook:
	$(PYTHON) -m underdog run --facebook data/facebook_combined.txt.gz $(SCORING) --pool 4039 --k 8 --train 6 --test 48 --pair-width 8 --out $(RESULTS)
test:
	$(PYTHON) -m unittest discover -s tests -v
figures:
	mkdir -p $(BUILD)
	MPLCONFIGDIR=$(abspath $(BUILD))/mplconfig $(PYTHON) writeup/figures.py $(RESULTS) $(BUILD)
documents: figures
	mkdir -p output/pdf
	cd $(BUILD) && latexmk -pdf -interaction=nonstopmode -halt-on-error ../writeup/report.tex ../writeup/slides.tex
	cp $(BUILD)/report.pdf $(BUILD)/slides.pdf output/pdf/
