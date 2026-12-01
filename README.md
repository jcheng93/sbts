# SBTS: Schrödinger Bridge for time series generation

Group replication of *Nonparametric generative modeling for time series via Schrödinger Bridge*
(M. Hamdouche, P. Henry-Labordère, H. Pham).

## Setup

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Clone and sync. uv installs the pinned Python (3.13) and the exact package versions from `uv.lock`:

   ```bash
   git clone <repo-url>
   cd SBTS
   uv sync
   ```

3. Run code with `uv run`, e.g. `uv run pytest` or `uv run jupyter lab`.
   To use the environment in VS Code or Jupyter, select the `.venv` interpreter.
4. Open `notebooks/00_environment_check.ipynb` and run all cells. Every check should pass,
   and your environment fingerprint should match everyone else's.

## Managing dependencies

- Add a package: `uv add <package>` (dev-only tools: `uv add --dev <package>`).
- Remove a package: `uv remove <package>`.
- **Always commit `pyproject.toml` and `uv.lock` together.** After pulling, run `uv sync`.
- Do not `pip install` into `.venv`; it bypasses the lockfile.

## Layout

```
src/sbts/     reusable code (importable as `import sbts`)
notebooks/    experiments and figures
tests/        pytest tests
data/         local data (git-ignored)
```
