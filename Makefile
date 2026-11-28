.PHONY: install data train test lint serve docker clean

install:
	python -m pip install -r requirements.txt

data:
	python data/generate_synthetic_data.py --out data/raw --n-per-class 400

train:
	python -m src.training.train --config configs/default.yaml

test:
	python -m pytest

lint:
	python -m ruff check src tests

serve:
	python -m uvicorn src.api.app:app --reload --port 8000

docker:
	docker build -t ballpen-defect-api .

clean:
	rm -rf artifacts mlruns data/raw data/live_sample
