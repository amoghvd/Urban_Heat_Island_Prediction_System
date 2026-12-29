# Urban Heat Island Prediction System

Predicts land surface temperature (LST) across a city from vegetation,
built-up area, surface brightness, population density and background
climate, so planners can see where heat risk is highest and why.

**Leakage-safe by design:** LST is the target only. It is never used as
an input feature. An earlier version of this project defined extreme
heat from LST while also feeding LST to the model, which produced a
meaningless AUC of 1.000. That approach and its saved models have been
retired; `src/heat_model.py` guards against it and a test enforces it.

## Data sources

1. **Landsat 8 Collection 2 Level-2** (USGS EarthExplorer)
   Bands: ST_B10 surface temperature (target), QA_PIXEL cloud mask,
   SR_B4 red, SR_B5 NIR, SR_B6 SWIR1, SR_B7 SWIR2.
   Example Phoenix scene: `LC08_L2SP_038037_20220615_20220628_02_T1`
2. **SEDAC GPWv4** population density (2020)
3. **WorldClim 2.1** monthly average temperature, Bio1 annual mean
4. **OpenStreetMap** extracts (planned green/blue space features, not yet used)

Cities are configured in `config/cities.json`: Phoenix (original scene)
and Bengaluru (planned second city, search instructions included, no
results claimed until a scene is downloaded and run).

## Method

- Features: NDVI, NDBI, brightness, population density, Bio1, plus
  derived vegetation-minus-built-up difference and log population density.
- Target: LST in degrees C.
- Validation: **spatial block validation**. Whole 24-pixel tiles are
  assigned to folds, so neighbouring pixels never sit on both sides of
  a split. Random pixel splits leak spatial autocorrelation and inflate scores.
- Models compared: Ridge regression, Random Forest, Hist Gradient Boosting.

## Results

The feature raster from the original Phoenix run is not stored in this
repo, so the table below is from the built-in **synthetic demo dataset**
(14,400 grid cells, seed 42, realistic feature relationships). It proves
the pipeline end to end. It is **not** a satellite result for Phoenix or
Bengaluru. Real-city metrics require the Landsat download below.

| Model | MAE (C) | RMSE (C) | R2 |
|---|---|---|---|
| Ridge | 1.057 | 1.321 | 0.9304 |
| Hist Gradient Boosting | 1.100 | 1.377 | 0.9243 |
| Random Forest | 1.123 | 1.405 | 0.9212 |

Spatial block out-of-fold metrics, run 2026-12-29 with `python train.py`.
Machine-readable output: `results/metrics.json`, `results/metrics.csv`.


Permutation importance (best model): background climate Bio1 first,
then built-up index NDBI and vegetation-minus-built-up difference.
That matches the physics: climate sets the baseline, built-up surfaces
add heat, vegetation cools.

## Run it

```bash
pip install -r requirements.txt
python train.py            # synthetic demo, writes metrics and chart
streamlit run streamlit_app.py
python -m pytest tests/ -q
```

## Run on real Landsat data

1. Download a Landsat 8 Collection 2 Level-2 scene (summer, cloud
   cover under 10 percent) for Phoenix or Bengaluru from USGS
   EarthExplorer, plus SEDAC GPWv4 and WorldClim 2.1 as above.
2. Build the 6-band feature GeoTIFF (LST, NDVI, NDBI, Brightness,
   PopDensity, Bio1) with the original analysis scripts in `src/`.
3. Train leakage-safe models on it:

```bash
python train.py --raster results/features.tif
```

The LST band is used as the target only and dropped from inputs.

## Streamlit app

Sliders for NDVI, NDBI, brightness, population density and background
temperature. Output: predicted surface temperature, difference from
background climate, heat risk category, and a plain-language reason.
The demo model is trained on synthetic data and labelled as such in the app.

## Honest limits

- Demo metrics are synthetic. No real-city accuracy is claimed yet.
- One Landsat scene is one day; heat patterns vary by season and weather.
- Population density and Bio1 are coarser than Landsat pixels and are resampled.
- OpenStreetMap green/blue space features are planned, not implemented.
- Old saved models in `models/` were trained with LST leakage and must
  not be used. They are kept only until the owner approves deletion.

## References

- Landsat Collection 2 Level-2 Product Guide, USGS
- GPWv4 Documentation, SEDAC
- WorldClim 2.1, worldclim.org
- OpenStreetMap, openstreetmap.org

Educational project. Follow each data source's usage policy.
