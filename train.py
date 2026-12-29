"""Train leakage-safe heat models with spatial block validation.

Usage:
  python train.py                 # synthetic demo data (labelled as such)
  python train.py --raster results/features.tif   # real Landsat features
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent / "src"))
from heat_model import FEATURES, TARGET, assert_no_leakage, load_feature_raster, make_demo_dataset, spatial_blocks

ROOT = Path(__file__).parent


def models():
    return {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                               n_jobs=-1, random_state=42),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(random_state=42),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raster", help="Path to real 6-band feature GeoTIFF")
    args = ap.parse_args()

    if args.raster:
        df, source = load_feature_raster(args.raster), f"real raster: {args.raster}"
    else:
        df, source = make_demo_dataset(), "SYNTHETIC DEMO DATA (seed 42), not satellite results"
    print(f"Data: {source}\nRows: {len(df)}  Features: {FEATURES}")
    assert_no_leakage(FEATURES)

    folds = spatial_blocks(df)
    X, y = df[FEATURES], df[TARGET]
    rows, fitted, oof = [], {}, {}
    for name, model in models().items():
        pred = np.full(len(df), np.nan)
        for f in sorted(set(folds)):
            tr, te = folds != f, folds == f
            m = models()[name]
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        rows.append({
            "model": name,
            "mae_c": round(mean_absolute_error(y, pred), 3),
            "rmse_c": round(mean_squared_error(y, pred) ** 0.5, 3),
            "r2": round(r2_score(y, pred), 4),
        })
        oof[name] = pred
        model.fit(X, y)
        fitted[name] = model
        print(rows[-1])

    best = min(rows, key=lambda r: r["mae_c"])["model"]
    print("Best by spatial-block MAE:", best)

    # Permutation importance on the best model, held-out style via OOF folds is
    # expensive; use a single spatial fold as the importance test set.
    te = folds == 0
    imp = permutation_importance(fitted[best], X[te], y[te], n_repeats=5, random_state=42)
    importance = sorted(zip(FEATURES, imp.importances_mean), key=lambda t: -t[1])

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "assets").mkdir(exist_ok=True)
    out = {"data_source": source, "n_rows": int(len(df)), "features": FEATURES,
           "target": TARGET, "validation": "spatial block (24px tiles, 5 folds)",
           "metrics": rows, "best_model": best,
           "permutation_importance": {k: round(float(v), 4) for k, v in importance}}
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame(rows).to_csv(ROOT / "results" / "metrics.csv", index=False)

    # Charts
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].barh([k for k, _ in importance][::-1], [v for _, v in importance][::-1], color="#b3402a")
    axes[0].set_title("Permutation importance (best model)")
    axes[1].scatter(y, oof[best], s=4, alpha=0.35, color="#274156")
    lims = [y.min(), y.max()]
    axes[1].plot(lims, lims, "r--", lw=1)
    axes[1].set_xlabel("Actual LST (C)"); axes[1].set_ylabel("Predicted LST (C)")
    axes[1].set_title(f"Predicted vs actual, {best}\n(spatial block out-of-fold)")
    n = int(np.sqrt(len(df)))
    if n * n == len(df):
        im = axes[2].imshow(y.values.reshape(n, n), cmap="inferno")
        axes[2].set_title("Surface temperature map (demo grid)" if not args.raster else "Surface temperature map")
        fig.colorbar(im, ax=axes[2], shrink=0.85, label="LST (C)")
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "results.png", dpi=150)
    print("Wrote results/metrics.json, results/metrics.csv, assets/results.png")


if __name__ == "__main__":
    main()
