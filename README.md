# Asian marginal-sea carbonate saturation

Analysis code for **Spatiotemporal Variability and Forecasting of Surface Carbonate Saturation Across Asian Marginal Seas Using Explainable Machine Learning**.

The study examines surface aragonite and calcite saturation in the Arabian Sea, Bay of Bengal, East China Sea–Yellow Sea–Bohai Sea system, and South China Sea during 1985–2024, with conditional forecasts for 2025–2029.

## What is included

The repository separates the selected final code from a supplied 29,178-line notebook export. It includes Steps 1–16, final V2 figures, the corrected Step 9 V2 reader, Taylor and residual panels, and Step 16B figures and manuscript table. Older duplicate plotting versions are excluded. Step 10B and Steps 15/15B remain available as additional analyses and are excluded from the manuscript run profile. Step 11 matrix plots are included in that profile for the raw-correlation supplement.

The code was organized and syntax-checked without running the scientific analyses. Raw data, saved predictions, trained models and figure outputs are not bundled. Exact numerical reproduction and figure appearance have **not** been verified in this packaging environment. Package versions used in the original laptop run were not supplied; the dependency list is not an exact environment lock.

## Installation

Python 3.10 or 3.11 is recommended as a starting environment. From the extracted repository folder:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux alternative: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Cartopy may be easier to install using conda-forge on systems without compatible wheels. Cartopy may download Natural Earth coastlines on the first map run. PyTorch GPU support depends on the local installation; GPU use is optional. Do not reduce model settings to make the manuscript analysis faster without documenting a new run.

## Configure input and output locations

Copy `config/config.example.json` to `config/config.local.json` and edit the paths. Relative paths are resolved from the repository root. The example expects input files in `data/raw/`. You may instead point `data_root` to the existing data folder on your laptop and `study_root` to your existing `Asian_Marginal_Seas_Carbonate_Study` output folder. This avoids copying large datasets and allows figure-only steps to reuse the saved results.

Five file entries are configurable: carbonate, SST, ORAS5, regional climate/CO2 table, and spatial climate/CO2 table. The two index tables were different filenames in the source; do not substitute one without checking column names, dates and values. See `docs/DATA_SOURCES.md`.

Environment overrides are also supported: `CARBONATE_CONFIG`, `CARBONATE_DATA_ROOT`, `CARBONATE_STUDY_ROOT`. Keep local configuration out of Git.

```bash
python run_workflow.py --check-inputs
python run_workflow.py --list
python run_workflow.py --step 01_inspect_inputs
```

Step 1 inspects coverage and metadata. It does not train models. Step 2 prepares regional grids and area-weighted series. Further steps use those saved products.

## Execution order

`docs/EXECUTION_ORDER.md` describes the selected scripts and dependencies. No analysis runs simply by opening the repository or listing steps.

```bash
# Preview the complete manuscript workflow first:
python run_workflow.py --profile manuscript --dry-run
# Execute it only when prepared for a long run:
python run_workflow.py --profile manuscript
# Recreate final selected figures from existing results:
python run_workflow.py --profile figures --dry-run
python run_workflow.py --profile figures
# One existing-result figure, without model retraining:
python run_workflow.py --step 16b_spatial_figures
```

The figures profile needs existing saved results and regional grids. In particular, Step 3 recomputes climatologies, and Step 4 recomputes trend statistics; neither is part of the figure-only profile. They should already have been run for the historical figures. Optional exploratory steps can be run individually.

The source Step 8 and Step 9 relied on definitions in the Step 7 notebook kernel. Those definitions are now in `regional_models.py`, allowing independent execution without rerunning Step 7. Scientific function bodies and their settings are retained.

## Runtime and reuse of saved results

Training, Shapley explanation and spatial input loading can take substantial time on a laptop. The author's reported full Step 16 run took about 74 minutes; this is not a runtime guarantee. Step 16B only reads saved outputs. Step 7 and Step 8 can resume checkpoints, Step 5 V2 reuses its cache, and Step 16 skips existing regional result files. These caches do not comprehensively validate all settings or input changes: use a **new study output folder** after changing data or scientific settings.

## Manuscript outputs

See `docs/MANUSCRIPT_MAPPING.csv`. Numbering follows the supplied 21 December draft with 14 main figures. If the seasonal calcite map is moved to the supplement, subsequent main figures shift down by one; the mapping includes that alternative. File names do not need changing when manuscript numbering changes. Table S4 is the predictor-removal table; no duplicate main Table 4 is introduced.

Step 16B writes PNG figures at 600 dpi. Earlier selected scripts retain their source export settings and may also write PDF or other formats. Font availability can alter layout; inspect final exported figures before submission.

## Interpretation

Regional 2005–2024 evaluation uses observed predictors. The separate 2020–2024 forecast backtests use projected predictors. Spatial forecasts use independently fitted pooled regional models. These are different tests and their scores should not be treated as interchangeable. Forecasts are conditional on the specified predictor trajectories. Spatial prediction intervals are not estimated. Shapley importance describes fitted model behavior, not independent causal attribution. Targets are reconstructed carbonate fields.

## Validation and provenance

```bash
python tools/validate_repository.py
```

This verifies Python syntax, declared dependencies and the selected-file hashes; it does not execute an analysis or validate scientific results. See `docs/VALIDATION.md`, `docs/PACKAGING_CHANGES.md` and `docs/source_selection.json`. Before archiving the actual reproduction environment, save `python -m pip freeze > environment-used.txt` from that environment.

## Data, citation and licensing

Original datasets are obtained from their providers; see `docs/DATA_SOURCES.md`. The empty `data/` and `results/` directories are intentional. No confidential credentials are required in this repository. See `CITATION.md` for manuscript citation guidance. No software license is assigned by this package; the authors should select one before describing the code as open-source. Uploading or publishing this repository is a separate action and has not been performed.
