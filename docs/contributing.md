# Contributing

Thank you for contributing to Nadir MLX.

## Development setup

These are the steps of a first installation. [From source](from-source.md) explains each one, with the optional parts.

```bash
git clone https://github.com/assiadialeb/nadir-mlx.git
cd nadir-mlx
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install --no-deps -r requirements.txt
pip install -r requirements-dev.txt
cp .env.example .env
python manage.py migrate
```

`requirements.txt` holds everything that the app needs, and `requirements-dev.txt` what the tests and the documentation need. `--no-deps` is required: `requirements.txt` says why. When you add a package, add those it asks for too.

## Styles of the web interface

The pages load nothing from another site: the style sheet (Tailwind CSS) and the Outfit font are in `orchestrator/static/orchestrator/`.

After you use a new class in a template, or change `theme/`, build the style sheet and commit it:

```bash
scripts/build_css.sh
```

The first run downloads Tailwind's standalone program and checks its SHA-256; Node is not needed. A test fails when a class is missing from the committed file.

Colours are in `theme/tailwind.config.js`: the light theme uses Tailwind's values, the dark ones are in one table. Use the usual classes (`bg-white`, `text-slate-600`), without a `dark:` variant: they change with the theme. In a chart, use `nadirTheme.color('chart-indigo')`.

## Running tests

```bash
pip install -r requirements-dev.txt
export DJANGO_SETTINGS_MODULE=mlx_orchestrator.settings
pytest orchestrator/tests -q
```

Most tests use mocks and do not require a running MLX model or Apple Silicon GPU in CI.
GitHub Actions sets `NADIR_CI_STUB_MLX=1` and installs dependencies without `mlx*` / `mflux` packages.

### API contract tests (MLX-47)

OpenAPI contract tests for gateway endpoints marked ✅ in the coverage matrix:

```bash
pytest -m contract orchestrator/tests/contracts -q
```

Contract tests also run on every PR in CI (blocking). Drift against `openapi/nadir-curated.yaml` fails the quality gate workflow.

Lifecycle E2E tests (mocked subprocess/upstream, no real MLX):

```bash
pytest orchestrator/tests/test_lifecycle_e2e.py -q
```

Live smoke tests (optional, against a running gateway):

```bash
export NADIR_SMOKE_GATEWAY_URL=http://127.0.0.1:11380
export NADIR_SMOKE_MODEL_ALIAS=<text-alias>          # chat smoke (MLX-47)
export NADIR_SMOKE_ON_DEMAND_ALIAS=<on-demand-alias> # wake smoke (MLX-60)
export NADIR_SMOKE_EMBED_ALIAS=<embedding-alias>     # embeddings smoke (MLX-63)
export NADIR_SMOKE_RERANK_ALIAS=<reranker-alias>     # rerank smoke (MLX-63)
export NADIR_SMOKE_MTP_ALIAS=<multimodal-mtp-alias> # MTP generation smoke (MLX-70)
pytest -m smoke orchestrator/tests/smoke -q
```

SDK façade smokes (mocked upstream, no GPU — MLX-121):

```bash
pip install -r requirements-dev.txt   # includes openai, anthropic, ollama
pytest -m sdk orchestrator/tests/test_gateway_sdk_smoke.py -q
```

These exercise the official Python clients against the FastAPI app (`TestClient` /
`ASGITransport`). Anthropic/Ollama **stream** cases skip until streaming PRs are merged.

Deep instance health (optional, probes a minimal generation request):

```bash
export NADIR_DEEP_INSTANCE_HEALTH=1
export NADIR_DEEP_HEALTH_INTERVAL_SECONDS=300
```

A model is healthy when it answers, or when it is only busy (429). Any other status makes it `DEGRADED`: for example
400 or 422 (it refuses the request, or cannot load), 401 (it refuses the key of Nadir) and 503 (its model is not loaded).

Smoke tests skip automatically when the required environment variables are unset (CI-safe).

Contract suite scope is defined in `openapi/nadir-curated.yaml` (endpoints marked ✅ in the coverage matrix).

Disable the instance watchdog during one-off commands:

```bash
export MLX_DISABLE_INSTANCE_WATCHDOG=1
```

## Documentation

Build and preview locally:

```bash
pip install -r requirements-dev.txt
mkdocs serve
# open http://127.0.0.1:8000 (MkDocs dev server — not Django)
```

Strict build (same as CI):

```bash
mkdocs build --strict
```

Published docs: [https://assiadialeb.github.io/nadir-mlx/](https://assiadialeb.github.io/nadir-mlx/)

When adding or moving pages under `docs/`, update `nav` in `mkdocs.yml`.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

```text
feat: add gateway health endpoint
fix: handle empty SBOM in dependency parser
docs: update STT runbook
test: add unit tests for wake timeout
chore: bump mlx-lm dependency
```

Allowed types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `ci`, `style`, `perf`.

## Pull requests

1. Branch from `main` (e.g. `feat/my-feature`)
2. Keep changes focused; update docs when behaviour changes
3. Run `pytest` and `mkdocs build --strict` when touching docs
4. Open a PR against `main`

## Code standards

- Type hints on public Python functions (PEP 484)
- Business logic in `services.py` / `selectors.py`; thin views
- No raw stack traces in user-facing errors
- Timezone-aware datetimes (`datetime.now(timezone.utc)`)

## License

By contributing, you agree that your contributions will be licensed under the [GNU Affero General Public License v3.0](https://github.com/assiadialeb/nadir-mlx/blob/main/LICENSE).
