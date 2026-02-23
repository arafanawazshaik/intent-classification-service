.PHONY: help setup run run-prod test generate-data train-lstm train-distilbert evaluate docker-up docker-down docker-init profile clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

setup:  ## Install dependencies
	pip install -r requirements.txt
	python -m spacy download en_core_web_sm

run:  ## Run dev server
	set FLASK_ENV=development && python wsgi.py

run-prod:  ## Run with Gunicorn
	gunicorn -c configs/gunicorn_config.py wsgi:app

test:  ## Run tests
	pytest tests/ -v

generate-data:  ## Generate training data
	python training/generate_sample_data.py

train-lstm:  ## Train LSTM model
	python training/train_lstm.py

train-distilbert:  ## Fine-tune DistilBERT
	python training/train_distilbert.py

evaluate:  ## Evaluate model
	python training/evaluate.py --model lstm

docker-up:  ## Start all services
	docker-compose up --build -d

docker-down:  ## Stop all services
	docker-compose down

docker-init:  ## Initialize databases
	python scripts/init_postgres.py
	python scripts/seed_config.py

profile:  ## Profile service performance
	python scripts/profile_service.py

clean:  ## Clean generated files
	del /s /q __pycache__ 2>nul
	del /s /q *.pyc 2>nul
	del /q data\train.jsonl 2>nul
	del /q data\test.jsonl 2>nul
```

**Save it.**

---

## File 31: `.gitignore`

Open `.gitignore` in the project root and paste:
```
__pycache__/
*.pyc
*.pyo
venv/
.env
models/saved/*.h5
models/saved/distilbert_intent_classifier/pytorch_model.bin
data/train.jsonl
data/test.jsonl
.pytest_cache/
*.egg-info/
.vscode/
*.log