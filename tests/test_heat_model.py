import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from heat_model import (FEATURES, TARGET, add_derived, assert_no_leakage,
                        explain_prediction, make_demo_dataset, risk_category,
                        spatial_blocks)


def test_no_lst_in_features():
    assert not any("lst" in f.lower() for f in FEATURES)
    with pytest.raises(ValueError):
        assert_no_leakage(["ndvi", "lst_c"])


def test_derived_features():
    df = add_derived(pd.DataFrame([{"ndvi": 0.5, "ndbi": 0.1, "brightness": 0.3,
                                    "pop_density": 1000, "bio1_c": 24.0}]))
    assert df.loc[0, "veg_built_diff"] == pytest.approx(0.4)
    assert df.loc[0, "log_pop_density"] > 6


def test_demo_dataset_shape_and_ranges():
    df = make_demo_dataset(n=40)
    assert len(df) == 1600
    assert df["ndvi"].between(-0.1, 0.9).all()
    assert TARGET in df.columns


def test_spatial_blocks_keep_tiles_together():
    df = make_demo_dataset(n=48)
    folds = spatial_blocks(df, block=24)
    df = df.assign(fold=folds)
    per_tile = df.groupby([df["row"] // 24, df["col"] // 24])["fold"].nunique()
    assert (per_tile == 1).all()


def test_risk_and_explanation():
    assert risk_category(25.0, 24.0) == "Low"
    assert risk_category(34.0, 24.0) == "Very high"
    text = explain_prediction({"ndvi": 0.1, "ndbi": 0.3, "brightness": 0.4,
                               "pop_density": 9000, "bio1_c": 24.0}, 33.0)
    assert "33.0 C" in text and "built-up" in text
