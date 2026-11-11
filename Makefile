.PHONY: data features train all test

data:
	python -m mti.generate data/raw

features:
	python jobs/build_features.py data/raw data/features

train:
	python -m mti.train data/features data/raw/labels.parquet results

all: data features train

test:
	python -m pytest tests -q
