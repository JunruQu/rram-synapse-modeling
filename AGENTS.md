# Repository Guidelines

## Project Structure

`rram_model.py` contains the shared RRAM device equations and DC and transient solvers. `fit_dc.py`, `fit_pulse.py`, and `fit_ltp.py` calibrate the corresponding experiments. `fit_pulse_joint.py` implements the current HiRes `edge-joint` workflow. `simulate_ltp_independent.py` runs fixed-parameter LTP predictions. JSON recipes live in `configs/`, measurement inputs in `data/`, accepted results in `output/`, candidate runs in `tmp/`, and pytest suites in `tests/`. Read `README.md` for workflows and accepted results, `MODEL_NOTES.md` for physical assumptions, and `DEBUG_HISTORY.log` for prior investigations.

## Development Commands

- `uv sync --group dev` installs dependencies for Python 3.11 or newer.
- `uv run pytest` runs the full suite. Use `uv run pytest tests/test_transient.py` for focused transient checks.
- `uvx --from ruff==0.16.10 ruff check .` checks lint and import order. `uvx --from ruff==0.16.10 ruff format --check .` checks formatting.
- `uv run python fit_pulse.py edge-joint --edge-objective read-first --input data --dc-reference output/pulse/dc_reference_parameters.json --output tmp/pulse-candidate` fits eight Pulse datasets using the local DC reference.

## Coding Style and Tests

Use four-space indentation, `snake_case` for functions and variables, and Ruff settings from `pyproject.toml`. Keep shared equations in `rram_model.py` and include units where they help readers interpret parameters.

Use pytest with `test_*.py` modules and descriptive `test_*` function names. The project sets no numeric coverage threshold. For equation or solver changes, check physical limits, state continuity and bounds, conservation, and convergence under step-size or tolerance refinement. Compare results at the same measurement points and READ windows. When the local Pulse adoption manifest is present, replay all eight accepted groups on both grids.

## Data and Accepted Results

Preserve raw CSVs and treat accepted results listed in the README as read-only unless explicitly asked to update them. Write candidate runs to separate directories under `tmp/`. Check actual destinations before running calibration or simulation. The legacy Pulse `fit-batch` command writes to and cleans `outputs/pulse/`. The independent LTP script writes to `outputs/ltp_ltd_simulate/`.

## Commits and Pull Requests

Use concise, action-oriented commit subjects. Recent history includes both plain subjects and prefixes such as `feat:`, `fix:`, and `refactor:`. In pull requests, summarize the change and its motivation, report verification, and link relevant issues. For changes that affect calibration or simulation, identify the affected experiment and include comparison metrics or plots where helpful.
