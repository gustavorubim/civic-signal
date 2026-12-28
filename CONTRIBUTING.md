# Contributing to civic-signal

Contributions are welcome. Discuss substantial scope or methodology changes in an issue before opening a focused pull request.

## Local checks from repository root

```bash
uv sync --locked
uv run ruff check
uv run ruff format --check
uv run pytest --cov=src/civic_signal --cov-fail-under=90
```

## Pull requests

- Describe motivation, affected interfaces, and checks actually run. The smoke commands are not a numerical certification.
- Keep generated outputs, API keys and private datasets out of commits.
- For numerical changes, provide a reproducible fixture, baseline, units, assumptions and expected tolerance; disclose limitations.
- Update relevant documentation and respect existing code, model-weight, data and third-party licensing terms. Do not assume a license for external resources.
