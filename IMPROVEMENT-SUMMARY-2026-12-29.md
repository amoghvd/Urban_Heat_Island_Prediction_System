# Urban Heat Island Prediction System, improvement summary, 2026-12-29

Local only. Nothing pushed to GitHub. Amogh approval needed before push.

## The main problem found

The old model had target leakage. Target was "extreme heat = LST above
32.24 C" and LST was also an input feature (importance 0.8057). Result:
AUC 1.0000, F1 1.0000 in results/model_performance.txt. That score was
the model reading the answer, not predicting heat. Any Data Scientist
interviewer would catch it.

Also: no feature raster or dataset is stored in the repo (only text
reports and old .pkl models), README said "aims to build" and "Next
Steps for Machine Learning", and requirements pinned an unavailable
scikit-learn version and missed matplotlib/pytest.

## What changed

- `src/heat_model.py` (new): leakage-safe features (NDVI, NDBI,
  brightness, population density, Bio1, vegetation-minus-built-up,
  log population density), LST as target only, leakage guard function,
  synthetic demo dataset generator (seed 42), spatial block fold
  assignment, real GeoTIFF loader, risk category and plain explanation.
- `train.py` (new): spatial block validation (24-pixel tiles, 5 folds)
  comparing Ridge, Random Forest, Hist Gradient Boosting. Writes
  results/metrics.json, results/metrics.csv, assets/results.png.
  Real data mode: `python train.py --raster results/features.tif`.
- `streamlit_app.py` (rewritten): clean single page, sliders for the
  five inputs, predicted temperature, difference from background
  climate, heat risk, plain reason. Demo data labelled in the app.
  No longer loads the old leaked .pkl models.
- `tests/test_heat_model.py` (new): 5 tests including leakage guard.
- `config/cities.json` (new): Phoenix scene on record, Bengaluru as
  planned second city with EarthExplorer search instructions.
- `README.md` (rewritten): new title, problem, data, method, results
  table, chart, run steps, real-data steps, honest limits.
- `requirements.txt` (fixed): numpy, pandas, scikit-learn, matplotlib,
  streamlit, rasterio, pytest with sane minimum versions.

Not touched: old src/ analysis scripts, old models/*.pkl, old results
text reports. The old .pkl models were trained with leakage and should
be deleted before push, pending Amogh approval. Old deployment scripts
(deployment_api.py, deploy_predictions.py, project_demonstration.py,
train_and_serialize.py, test_streamlit.py) were not run or verified and
still reference the old approach; recommend removing or updating them
before push, pending approval.

## Real vs synthetic data status

Synthetic demo only in this run. The repo contains no usable real
feature data, and downloading Landsat/SEDAC/WorldClim scenes is a
multi-GB step for Amogh to approve. Demo data: 14,400 grid cells,
seed 42, realistic relationships (built-up and dense hotter,
vegetation cooler, climate baseline). Metrics below prove the pipeline
works. They are not Phoenix or Bengaluru satellite results, and the
README says so plainly.

## Metrics from the actual run, 2026-12-29

Command: `.venv/bin/python train.py` (spatial block out-of-fold)

| Model | MAE (C) | RMSE (C) | R2 |
|---|---|---|---|
| Ridge | 1.057 | 1.321 | 0.9304 |
| Hist Gradient Boosting | 1.100 | 1.377 | 0.9243 |
| Random Forest | 1.123 | 1.405 | 0.9212 |

Permutation importance (Ridge): bio1_c 0.3138, ndbi 0.1568,
veg_built_diff 0.1266, ndvi 0.0777, log_pop_density 0.0217,
brightness 0.0054, pop_density -0.0001.

## Verification

- `.venv/bin/python -m pytest tests/ -q` : 5 passed.
- `py_compile` on streamlit_app.py, train.py, src/heat_model.py: OK.
- Streamlit headless run on port 8791: HTTP 200, then stopped.
- Environment note: scikit-learn/streamlit were installed into a local
  .venv (gitignored) for verification; system Python did not have them.

## Before GitHub push, Amogh to approve

1. Delete old leaked models/*.pkl and old results text reports, or keep?
2. Remove or update old deployment/demo scripts listed above?
3. Download real Phoenix or Bengaluru Landsat scene for real metrics,
   or push now with clearly labelled demo metrics?
4. Repo rename to urban-heat-island-prediction (old link redirects)?

## Suggested resume bullet (verified claims only)

Urban Heat Island Prediction System: built a leakage-safe ML pipeline
predicting land surface temperature from Landsat 8 vegetation and
built-up indices, population density and climate data, with spatial
block validation comparing Ridge, Random Forest and gradient boosting,
plus a Streamlit dashboard with plain-language heat risk explanations.

Note: do not add the demo MAE/R2 numbers to a resume as city results.
Add real numbers only after a Landsat scene run.
