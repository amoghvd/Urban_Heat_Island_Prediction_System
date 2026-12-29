"""Urban Heat Island Prediction System, Streamlit demo.

Trains the leakage-safe demo model on synthetic data (labelled in the UI)
so the app runs anywhere. For real predictions, train on a Landsat
feature raster with: python train.py --raster results/features.tif
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).parent / "src"))
from heat_model import FEATURES, TARGET, add_derived, explain_prediction, make_demo_dataset, risk_category

st.set_page_config(page_title="Urban Heat Island Prediction System", layout="centered")
st.title("Urban Heat Island Prediction System")
st.caption("Predicts land surface temperature from vegetation, built-up area, "
           "brightness, population density and background climate. "
           "Surface temperature itself is never used as an input.")


@st.cache_resource
def train_demo_model():
    df = make_demo_dataset()
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                  n_jobs=-1, random_state=42)
    model.fit(df[FEATURES], df[TARGET])
    return model


model = train_demo_model()
st.info("Demo model trained on synthetic data. Real city results need a "
        "Landsat scene download, see README.")

ndvi = st.slider("Vegetation index (NDVI)", -0.1, 0.9, 0.25, 0.01)
ndbi = st.slider("Built-up index (NDBI)", -0.6, 0.7, 0.15, 0.01)
brightness = st.slider("Surface brightness", 0.05, 0.8, 0.35, 0.01)
pop_density = st.slider("Population density (people per km2)", 0, 30000, 6000, 100)
bio1_c = st.slider("Background annual mean temperature (C)", 15.0, 35.0, 24.0, 0.1)

row = {"ndvi": ndvi, "ndbi": ndbi, "brightness": brightness,
       "pop_density": pop_density, "bio1_c": bio1_c}
X = add_derived(pd.DataFrame([row]))[FEATURES]
pred = float(model.predict(X)[0])

st.metric("Predicted surface temperature", f"{pred:.1f} C",
          delta=f"{pred - bio1_c:+.1f} C vs background climate")
st.write(f"**Heat risk: {risk_category(pred, bio1_c)}**")
st.write(explain_prediction(row, pred))
