# Repository Guidelines

## Project Structure

`rram_model.py` contains the shared RRAM device equations (`Parameters`, `State`, `OperatingPoint`, `TransientOptions`) and DC (`simulate_dc`) and transient (`simulate_transient`) solvers. `fit_dc.py` handles DC `simulate`, `fit`, `validate`, and `demo`. `fit_pulse.py` provides the Pulse CLI (`prepare`, `edge-joint`, and legacy `fit`, `fit-batch`, `validate`), while `fit_pulse_joint.py` implements the current HiRes `edge-joint` workflow (fixed rising-edge delay, `read-first` and comparison objectives, SET geometry/field variants, dual-grid evaluation). `fit_ltp.py` calibrates continuous `100 ns` and `1 ns` LTP/LTD datasets, and `simulate_ltp_independent.py` runs fixed-parameter shortened LTP/LTD predictions. Tracked JSON recipes live in `configs/` and test suites in `tests/`. Local raw inputs (`data/`), accepted outputs (`output/`), candidate runs (`tmp/`), and `*.pdf` are gitignored. Read `README.md` for workflows and accepted results, `MODEL_NOTES.md` for physical assumptions, and `DEBUG_HISTORY.log` for prior investigations.

## Development Commands

- `uv sync --group dev` installs dependencies for Python 3.11 or newer.
- `uv run pytest` runs the full suite. Use `uv run pytest tests/test_transient.py` or `uv run pytest tests/test_pulse_joint.py` for focused transient/Pulse checks.
- `uvx --from ruff==0.16.10 ruff check .` checks lint and import order. `uvx --from ruff==0.16.10 ruff format --check .` checks formatting.
- `uv run python fit_pulse.py edge-joint --joint-config configs/pulse_variable_cap_unified.json --input data --output tmp/pulse-candidate` reproduces the unified `variable-cap` + `read-edge-first` calibration for all eight Pulse datasets (`--output` must resolve under `tmp/`; pass `--dataset <file.csv>` to run a subset).

## Coding Style and Tests

Use four-space indentation, `snake_case` for functions and variables, and Ruff settings from `pyproject.toml` (Python 3.11 target; `RUF001`–`RUF003` ignored for Chinese punctuation). Keep shared equations in `rram_model.py` and include units where they help readers interpret parameters.

Use pytest with `test_*.py` modules and descriptive `test_*` function or `unittest.TestCase` method names. The project sets no numeric coverage threshold. For equation or solver changes, check physical limits, state continuity and bounds, conservation, and convergence under step-size or tolerance refinement. Compare results at the same measurement points and READ windows. When the local `output/pulse/accepted_manifest.json` is present, `tests/test_transient.py` replays all eight accepted groups on both grids and verifies raw CSV SHA-256 hashes.

## Data and Accepted Results

Preserve raw CSVs in `data/` and treat accepted results (`output/pulse/`, listed in `README.md`) as read-only unless explicitly asked to update them. Write candidate runs to separate directories under `tmp/`. Check actual input/output paths before running calibration or simulation:

- Local raw CSVs currently live flat in `data/` (`dc_iv_cycle1.csv`, `pulse_iv_*_HiRes.csv`, `ltp_ltd_{100,1}ns.csv`). Pass `--input data` to `fit_pulse.py` (whose default is `data/pulse`). `fit_ltp.py` reads `data/ltp_ltd/ltp_ltd_{width}ns.csv`, and `configs/dc_cycle1_balanced.json` references `../data/dc/prepared/cycle1_prepared.csv`.
- `output/` and `tmp/` are gitignored, whereas `outputs/` is **not** gitignored. Avoid leaving untracked `outputs/` directories in git: `fit_dc.py demo` defaults to `outputs/demo`, legacy `fit_pulse.py` defaults to `outputs/pulse/` (and `fit-batch` writes to and cleans `outputs/pulse/`), `fit_ltp.py` defaults to `outputs/ltp_ltd_hires/`, and `simulate_ltp_independent.py` writes to `outputs/ltp_ltd_simulate/`.

## Commits and Pull Requests

Use concise, action-oriented commit subjects. Recent history includes both plain subjects and prefixes such as `feat:`, `fix:`, and `refactor:`. In pull requests, summarize the change and its motivation, report verification, and link relevant issues. For changes that affect calibration or simulation, identify the affected experiment and include comparison metrics or plots where helpful.
