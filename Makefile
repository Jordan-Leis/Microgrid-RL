.PHONY: all_figures plots validate tidy

all_figures:
	python -m scripts.run_all

plots:
	python -m scripts.plot.make_all --tidy results/tidy/master.parquet

validate:
	python -m scripts.validate.run_all

tidy:
	python -m scripts.eval.build_tidy
