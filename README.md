# Civic Signal

<p align="center">
  <img src="docs/assets/civic-signal-bayesian-performance-logo.png" alt="Civic Signal Bayesian statistical forecasting logo" width="420">
</p>

Civic Signal is a CLI-first U.S. election forecasting engine intended as a
Python-native alternative that builds on the Economist-style Bayesian election-modeling
lineage. It starts from the same broad forecasting problem: combine polls,
fundamentals, public signals, and uncertainty-aware simulation into a coherent
probabilistic forecast. The repo then extends that baseline into a broader engineering
surface for repeatable source sync, race normalization, component admission,
calibration, diagnostics, and reproducibility checks.

The project is also a methodology benchmark harness, not only one forecasting recipe.
It compares Bayesian state-space inference, analytic/Kalman baselines, rolling-origin
calibration, source coverage, forecast-vs-actual scoring, Silver/FiveThirtyEight-style
methodology readiness, and simulation-throughput performance. The intended
improvements are explicit: broader race and office coverage, row-level provenance,
sparse-race honesty, calibrated probability publication, reproducible run artifacts,
model cards, reward gates, and benchmarkable performance.

The default research workflow is fixture-backed. No API keys are needed for an offline smoke. Live-source coverage, sparse-race honesty, posterior fallback, and historical calibration must be assessed separately before publishing a forecast; fixture results do not establish a real-time 2026 election prediction.

## Quick start

```bash
uv sync --locked
uv run civic-signal --help
uv run civic-signal forecast run --as-of 2026-05-08 --run-id analytic-polling-smoke --inference-engine bayes --bayesian-backend analytic
uv run civic-signal verify run --run-id analytic-polling-smoke
```

Open `artifacts/runs/analytic-polling-smoke/diagnostics.html` for the report, charts and reward card. The Bayesian path is the production default in the repository configuration, using the compact NumPyro/NUTS backend; choosing analytic here keeps the smoke bounded. This is a configuration default, not a certification of live-source publication readiness. On macOS, if editable imports fail, see the [installation troubleshooting and full command reference](docs/README-reference.md).

## What the project provides

- A reproducible CLI pipeline for source synchronization, normalization, modeling, simulation, scoring and reporting.
- Presidential, Senate, House and Governor research artifacts and cross-office analysis.
- Historical and cycle-based backtests, baseline competition, admission/calibration gates, uncertainty and diagnostics.
- A documented distinction between sources with provenance and synthetic fixture panels. Tier C sparse races do not receive trusted probabilities simply because data rows exist.

## Where to go next

| Topic | Reference |
|---|---|
| Full commands, dated research results, model diagrams and examples | [Technical and command reference](docs/README-reference.md) |
| Research contract and architecture | [SPEC.md](SPEC.md), [modeling contract](docs/modeling_contract.md), [technical appendix](docs/technical_appendix.md) |
| Source registry and live ingestion | [Data sources](docs/data_sources.md), [API requirements](docs/api_requirements.md) |
| Methodology and readiness | [Methodology](docs/methodology.md), [2026 readiness](docs/2026_methodology_readiness.md) |
| Performance | [Performance](docs/performance.md) |

Research forecasts report uncertainty conditional on input evidence and model assumptions; they are not a recommendation on how to vote or trade. Separate observed outcomes, dated predicted probabilities and simulated outcomes. Do not treat historical accuracy examples as fresh estimates.

## Development

```bash
uv sync --locked
uv run ruff check
uv run ruff format --check
uv run pytest --cov=src/civic_signal --cov-fail-under=90
```

The [fixture CI workflow](.github/workflows/ci.yml) runs these checks on CPU with no external credentials and preserves the existing 90% coverage gate. It does not run the CLI's live-source ingestion or a full operational NUTS forecast.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Existing license file](LICENSE)

External datasets and their original source terms remain separate from the repository's code license.
