# Contributing to QuantAI Platform

Thank you for your interest in contributing! 🎉

## Getting Started

1. **Fork** the repository
2. **Clone** your fork: `git clone https://github.com/yourusername/quant-ai-platform.git`
3. **Create a branch**: `git checkout -b feature/your-feature-name`
4. **Install dev dependencies**: `pip install -r requirements.txt && pre-commit install`

## Development Workflow

```bash
# Run tests
pytest tests/ --cov=. -v

# Check code quality
black .
isort .
flake8 .

# Pre-commit hooks (auto-runs on git commit)
pre-commit run --all-files
```

## Pull Request Guidelines

- Write tests for new features (maintain 80%+ coverage)
- Follow the existing code style (Black formatting, type hints)
- Update documentation for new features
- Add a CHANGELOG entry

## Adding New Models

1. Inherit from `ml_models.forecasting.base_model.BaseModel`
2. Implement: `build_model()`, `train()`, `predict()`, `save()`, `load()`
3. Register model in `ml_models/ensemble/model_ensemble.py`
4. Add tests in `tests/unit/test_models.py`

## Bug Reports

Open an issue with:
- Environment info (OS, Python version, CUDA version)
- Minimal reproduction script
- Expected vs actual behavior
- Stack trace

## Code of Conduct

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
