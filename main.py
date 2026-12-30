"""API that lets Grafana use the Kelantan water demand model.

Start command on Render:  uvicorn main:app --host 0.0.0.0 --port $PORT
Needs the environment variable API_KEY. Reuses src/forecast.py, so Grafana and
the Streamlit app calculate forecasts in the same way.
"""
import json
import os
import secrets
from pathlib import Path
from typing import Annotated, Optional

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query

from src.forecast import build_forecast, historical_growth_pct, load_artifacts

ROOT = Path(__file__).resolve().parent
API_KEY = os.environ["API_KEY"]


def read_dates(name):
    return pd.read_csv(ROOT / "data" / name, parse_dates=["date"]).sort_values("date").reset_index(drop=True)


# Loaded once, when the server starts
DF = read_dates("master_dataset.csv")
WEATHER = read_dates("weather_monthly.csv")
TEST = read_dates("test_predictions.csv")
METRICS = json.loads((ROOT / "models" / "metrics.json").read_text())
SELECTION = json.loads((ROOT / "models" / "hybrid_selection.json").read_text())
HYBRID = " + ".join(METRICS["weights"])
ARTIFACTS = load_artifacts(ROOT / "models" / "hybrid_model.joblib")
BASE_GROWTH = round(historical_growth_pct(DF), 1)


def check_key(x_api_key: Annotated[str, Header()] = ""):
    if not secrets.compare_digest(x_api_key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Wrong or missing X-API-Key")


app = FastAPI(title="Kelantan water demand API")
PROTECTED = [Depends(check_key)]

# Same limits as the sliders in the Streamlit app
Years = Annotated[int, Query(ge=1, le=15)]
Temp = Annotated[float, Query(ge=-3, le=5)]
Rain = Annotated[float, Query(ge=-50, le=50)]
Hum = Annotated[float, Query(ge=-15, le=15)]
Growth = Annotated[Optional[float], Query(ge=0, le=5)]
Tariff = Annotated[float, Query(ge=-0.3, le=1)]
Capacity = Annotated[float, Query(ge=100, le=2000)]


def records(df):
    out = df.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%dT00:00:00Z")
    return out.to_dict(orient="records")


def run(years, d_temp, d_rain, d_hum, pop_growth, d_tariff):
    growth = BASE_GROWTH if pop_growth is None else pop_growth
    scenario = build_forecast(DF, ARTIFACTS, years, d_temp, d_rain, d_hum, growth, d_tariff,
                              weather_history=WEATHER)
    baseline = build_forecast(DF, ARTIFACTS, years, 0, 0, 0, BASE_GROWTH, 0, weather_history=WEATHER)
    return scenario, baseline


@app.get("/")
def health():
    return {"status": "ok"}


@app.get("/history", dependencies=PROTECTED)
def history():
    return records(DF[["date", "demand_mld", "production_mld"]])


@app.get("/forecast", dependencies=PROTECTED)
def forecast(years: Years = 1, d_temp: Temp = 0, d_rain: Rain = 0, d_hum: Hum = 0,
             pop_growth: Growth = None, d_tariff: Tariff = 0, capacity: Capacity = 540):
    s, b = run(years, d_temp, d_rain, d_hum, pop_growth, d_tariff)
    return records(pd.DataFrame({
        "date": s["date"],
        "scenario": s["demand_mld"].astype(float).round(2),
        "baseline": b["demand_mld"].astype(float).round(2),
        "capacity": float(capacity),
        "margin": (capacity - s["demand_mld"]).astype(float).round(2),
    }))


@app.get("/kpis", dependencies=PROTECTED)
def kpis(years: Years = 1, d_temp: Temp = 0, d_rain: Rain = 0, d_hum: Hum = 0,
         pop_growth: Growth = None, d_tariff: Tariff = 0, capacity: Capacity = 540):
    s, b = run(years, d_temp, d_rain, d_hum, pop_growth, d_tariff)
    first_s, first_b = s["demand_mld"].iloc[:12].mean(), b["demand_mld"].iloc[:12].mean()
    return [{
        "demand_expected": round(float(first_s), 1),
        "variance_pct": round(float((first_s - first_b) / first_b * 100), 2),
        "peak_demand": round(float(s["demand_mld"].max()), 1),
        "min_margin": round(float(capacity - s["demand_mld"].max()), 1),
    }]


@app.get("/evaluation", dependencies=PROTECTED)
def evaluation():
    return [{"model": m.replace("Blend", HYBRID), **{k: round(v, 3) for k, v in vals.items()}}
            for m, vals in METRICS["metrics"].items()]


@app.get("/test-predictions", dependencies=PROTECTED)
def test_predictions():
    return records(TEST.rename(columns={"demand_mld": "actual", "Random Forest": "random_forest",
                                        "XGBoost": "xgboost", "ANN": "ann", "Hybrid (Blend)": "hybrid"}))


@app.get("/hybrid-selection", dependencies=PROTECTED)
def hybrid_selection():
    """RMSE on real yearly Kelantan consumption, used to choose the two models in the hybrid."""
    return [{**r, "chosen": "yes" if r["model"] == " + ".join(SELECTION["pair"]) else ""}
            for r in SELECTION["table"]]
