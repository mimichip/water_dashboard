"""Shared helpers for the dashboard (data/model loading, constants, data-status flags)."""
import json
import os

import pandas as pd
import streamlit as st

from src.config import DEMAND_IS_REAL
from src.forecast import load_artifacts

DATA_PATH = "data/master_dataset.csv"
WEATHER_PATH = "data/weather_monthly.csv"
ANNUAL_PATH = "data/kelantan_annual.csv"
TARIFF_PATH = "data/tariff_kelantan.csv"
MODEL_PATH = "models/hybrid_model.joblib"
METRICS_PATH = "models/metrics.json"
PRED_PATH = "data/test_predictions.csv"
SELECTION_PATH = "models/hybrid_selection.json"

# ---------------------------------------------------------------------------------------
# DATA STATUS FLAGS. DEMAND_IS_REAL is set in src/config.py, because the training script uses it too.
# The warning banner on every page updates automatically.
# ---------------------------------------------------------------------------------------
WEATHER_IS_REAL = True        # temperature, rainfall, humidity <- MetMalaysia, Kota Bharu (received)
SOCIO_IS_REAL = True          # population <- OpenDOSM; tariff <- Kelantan water-rate regulations (received)

PRIMARY, SECONDARY, GREY = "#1f77b4", "#ff7f0e", "#8c8c8c"
TRAIN_FRACTION = 0.70  # must match src/train.py

DATA_STATUS = [  # used by the banner and the Introduction page
    ("Temperature, rainfall, relative humidity", "MetMalaysia, Kota Bharu station (monthly, 2006–2025)", WEATHER_IS_REAL),
    ("Population and water tariff", "OpenDOSM (Kelantan population); Kelantan water-rate regulations", SOCIO_IS_REAL),
    ("Monthly water demand and production", "AKSB (pending management approval)", DEMAND_IS_REAL),
]


def data_ready() -> bool:
    return os.path.exists(DATA_PATH)


def model_ready() -> bool:
    return os.path.exists(MODEL_PATH) and os.path.exists(METRICS_PATH)


def _csv(path, **kw):
    return pd.read_csv(path, **kw) if os.path.exists(path) else None


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)


@st.cache_data
def load_weather():
    """Long MetMalaysia record (None if the file has not been created yet)."""
    d = _csv(WEATHER_PATH, parse_dates=["date"])
    return None if d is None else d.sort_values("date").reset_index(drop=True)


@st.cache_data
def load_annual():
    """Kelantan annual table (OpenDOSM consumption/production/population, tariff, weather summary)."""
    return _csv(ANNUAL_PATH)


@st.cache_data
def load_tariff():
    return _csv(TARIFF_PATH, parse_dates=["date"])


@st.cache_resource
def get_artifacts():
    return load_artifacts(MODEL_PATH)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_selection():
    """How the hybrid pair was chosen on real yearly data (None if select_hybrid.py has not been run)."""
    if not os.path.exists(SELECTION_PATH):
        return None
    with open(SELECTION_PATH) as f:
        return json.load(f)


def hybrid_name() -> str:
    return " + ".join(load_metrics()["weights"])


@st.cache_data
def load_test_predictions():
    return _csv(PRED_PATH, parse_dates=["date"])


def results_are_real() -> bool:
    return WEATHER_IS_REAL and DEMAND_IS_REAL and SOCIO_IS_REAL


def sample_data_banner():
    """Tell the viewer exactly which inputs are real and which are placeholders."""
    if results_are_real():
        return
    real = [d for d, _, ok in DATA_STATUS if ok]
    fake = [d for d, _, ok in DATA_STATUS if not ok]
    msg = "⚠️ **Development data in use.** "
    if real:
        msg += "Real (Kelantan): " + "; ".join(real).lower() + ". "
    msg += "Placeholder (synthetic): " + "; ".join(fake).lower() + ". "
    msg += "Forecasts and accuracy metrics are therefore **not valid findings** until the real data are added."
    st.warning(msg)
