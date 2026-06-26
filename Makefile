.PHONY: help install setup test lint format clean docker-up docker-down api dashboard mlflow data

PYTHON = python3
PIP = pip3

help:
	@echo "QuantAI Platform - Available Commands"
	@echo "======================================"
	@echo "  make install     - Install all dependencies"
	@echo "  make setup       - Full setup (install + configure)"
	@echo "  make test        - Run test suite with coverage"
	@echo "  make lint        - Run linting (black, isort, flake8)"
	@echo "  make format      - Auto-format code"
	@echo "  make clean       - Remove generated files"
	@echo "  make docker-up   - Start all services with Docker"
	@echo "  make docker-down - Stop all services"
	@echo "  make api         - Start FastAPI server"
	@echo "  make dashboard   - Start Streamlit dashboard"
	@echo "  make mlflow      - Start MLflow server"
	@echo "  make data        - Download all market data"

install:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@echo "✅ Dependencies installed"

setup: install
	bash scripts/setup.sh

test:
	pytest tests/ --cov=. --cov-report=html --cov-report=term-missing -v

test-unit:
	pytest tests/unit/ -v --tb=short

test-api:
	pytest tests/api/ -v --tb=short

lint:
	black --check --diff . --exclude "(\.venv|notebooks|build)"
	isort --check-only --diff .
	flake8 . --max-line-length=100 --exclude=.venv,notebooks

format:
	black . --exclude "(\.venv|notebooks|build)"
	isort .

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name ".pytest_cache" -delete
	rm -rf htmlcov/ .coverage coverage.xml

docker-up:
	docker-compose up -d
	@echo "✅ Services started"
	@echo "   API:       http://localhost:8000"
	@echo "   Dashboard: http://localhost:8501"
	@echo "   MLflow:    http://localhost:5000"
	@echo "   Grafana:   http://localhost:3000"
	@echo "   Airflow:   http://localhost:8080"

docker-down:
	docker-compose down

api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

dashboard:
	streamlit run dashboards/app.py --server.port 8501

mlflow:
	mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlruns.db

data:
	$(PYTHON) scripts/download_data.py --symbols AAPL,MSFT,GOOGL,AMZN,TSLA,META,NVDA,JPM,BAC,GS
	$(PYTHON) scripts/download_macro_data.py
	$(PYTHON) scripts/download_crypto_data.py
	@echo "✅ Data downloaded"
