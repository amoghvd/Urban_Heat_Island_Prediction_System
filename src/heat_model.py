"""Leakage-safe urban heat island modelling.

Target: land surface temperature (LST, deg C), or LST anomaly.
LST is the target only. It is never an input feature. The previous
version of this project used LST as both input and target definition
(extreme heat = LST above a threshold), which produced AUC 1.000.
That result was leakage, not skill, and has been removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "lst_c"
# Input features. LST must never appear here (guarded by tests).
FEATURES = ["ndvi", "ndbi", "brightness", "pop_density", "bio1_c",
            "veg_built_diff", "log_pop_density"]
RAW_FEATURES = ["ndvi", "ndbi", "brightness", "pop_density", "bio1_c"]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Add non-LST derived features."""
    out = df.copy()
    out["veg_built_diff"] = out["ndvi"] - out["ndbi"]
    out["log_pop_density"] = np.log1p(out["pop_density"].clip(lower=0))
    return out


def assert_no_leakage(feature_names) -> None:
    bad = [f for f in feature_names if "lst" in f.lower()]
    if bad:
        raise ValueError(f"Target leakage: LST-derived features {bad} are not allowed as inputs")


def _smooth(rng, shape, passes=14):
    """Smooth random field by repeated neighbour averaging (no scipy needed)."""
    a = rng.normal(size=shape)
    for _ in range(passes):
        a = (a + np.roll(a, 1, 0) + np.roll(a, -1, 0)
             + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5.0
    return (a - a.mean()) / (a.std() + 1e-9)


def make_demo_dataset(n=120, seed=42) -> pd.DataFrame:
    """Small SYNTHETIC demo grid with realistic relationships.

    This exists so the pipeline runs end to end without a multi-GB
    Landsat download. Metrics on this data prove the code works.
    They are NOT satellite results for Phoenix or Bengaluru.
    """
    rng = np.random.default_rng(seed)
    urban = _smooth(rng, (n, n))          # built-up intensity field
    green = _smooth(rng, (n, n))          # vegetation field
    climate = _smooth(rng, (n, n), passes=30)
    yy, xx = np.mgrid[0:n, 0:n]

    ndvi = np.clip(0.38 + 0.22 * green - 0.18 * urban + rng.normal(0, 0.05, (n, n)), -0.1, 0.9)
    ndbi = np.clip(-0.05 + 0.28 * urban - 0.12 * green + rng.normal(0, 0.05, (n, n)), -0.6, 0.7)
    brightness = np.clip(0.32 + 0.10 * urban - 0.05 * green + rng.normal(0, 0.03, (n, n)), 0.05, 0.8)
    pop_density = np.clip(np.exp(6.2 + 1.1 * urban + rng.normal(0, 0.5, (n, n))), 0, 30000)
    bio1_c = 24.0 + 1.6 * climate + rng.normal(0, 0.2, (n, n))

    # True relationship: built-up and dense areas hotter, vegetation cooler.
    lst_c = (bio1_c + 7.5 * ndbi - 6.0 * ndvi + 3.0 * brightness
             + 0.55 * np.log1p(pop_density) + 1.1 * _smooth(rng, (n, n), passes=6)
             + rng.normal(0, 0.7, (n, n)))

    df = pd.DataFrame({
        "row": yy.ravel(), "col": xx.ravel(),
        "ndvi": ndvi.ravel(), "ndbi": ndbi.ravel(),
        "brightness": brightness.ravel(), "pop_density": pop_density.ravel(),
        "bio1_c": bio1_c.ravel(), TARGET: lst_c.ravel(),
    })
    return add_derived(df)


def spatial_blocks(df: pd.DataFrame, block=24, n_folds=5, seed=42) -> np.ndarray:
    """Assign whole grid tiles to folds so neighbouring pixels never
    sit on both sides of a split (spatial autocorrelation leakage)."""
    rng = np.random.default_rng(seed)
    tiles = {}
    fold_of_tile = {}
    keys = list(zip(df["row"] // block, df["col"] // block))
    for k in sorted(set(keys)):
        fold_of_tile[k] = int(rng.integers(0, n_folds))
    return np.array([fold_of_tile[k] for k in keys])


def load_feature_raster(path):
    """Load a real 6-band feature GeoTIFF (band order: LST, NDVI, NDBI,
    Brightness, PopDensity, Bio1, as produced by the original analysis).
    LST band becomes the target only and is dropped from inputs."""
    import rasterio  # optional, only needed for real data
    with rasterio.open(path) as src:
        bands = src.read().astype("float64")
    names = [TARGET, "ndvi", "ndbi", "brightness", "pop_density", "bio1_c"]
    h, w = bands.shape[1], bands.shape[2]
    yy, xx = np.mgrid[0:h, 0:w]
    data = {"row": yy.ravel(), "col": xx.ravel()}
    for name, band in zip(names, bands):
        data[name] = band.ravel()
    df = pd.DataFrame(data).replace([np.inf, -np.inf], np.nan).dropna()
    return add_derived(df)


def risk_category(lst_c: float, bio1_c: float) -> str:
    """Plain-language heat risk from predicted LST anomaly."""
    anomaly = lst_c - bio1_c
    if anomaly < 2:
        return "Low"
    if anomaly < 5:
        return "Moderate"
    if anomaly < 8:
        return "High"
    return "Very high"


def explain_prediction(row: dict, lst_c: float) -> str:
    reasons = []
    if row["ndbi"] > 0.15:
        reasons.append("high built-up index (NDBI) pushes temperature up")
    if row["ndvi"] < 0.2:
        reasons.append("low vegetation (NDVI) means less cooling")
    elif row["ndvi"] > 0.5:
        reasons.append("strong vegetation (NDVI) cools the surface")
    if row["pop_density"] > 5000:
        reasons.append("dense population adds waste heat")
    if not reasons:
        reasons.append("inputs are near typical urban values")
    return (f"Predicted surface temperature {lst_c:.1f} C, "
            f"{risk_category(lst_c, row['bio1_c']).lower()} heat risk, because "
            + "; ".join(reasons) + ".")
