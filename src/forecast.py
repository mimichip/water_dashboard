"""Scenario forecasting logic (no Streamlit code here, so it is easy to test)."""
import joblib
import numpy as np
import pandas as pd


def load_artifacts(path="models/hybrid_model.joblib"):
    return joblib.load(path)


def predict_blend(artifacts, X: pd.DataFrame) -> np.ndarray:
    """Scale features, run every model, return the weighted-average prediction."""
    Xs = artifacts["scaler"].transform(X[artifacts["features"]])
    return sum(w * artifacts["models"][name].predict(Xs)
               for name, w in artifacts["weights"].items())


def historical_growth_pct(df: pd.DataFrame) -> float:
    """Average yearly % growth of Kelantan population in the history."""
    first, last = df["population"].iloc[0], df["population"].iloc[-1]
    years = (df["date"].iloc[-1] - df["date"].iloc[0]).days / 365.25
    return float(((last / first) ** (1 / years) - 1) * 100)


def build_forecast(df, artifacts, years, d_temp=0.0, d_rain_pct=0.0, d_hum=0.0,
                   pop_growth_pct=None, d_tariff=0.0, weather_history=None) -> pd.DataFrame:
    """Forecast monthly demand for `years` years after the last date in df.

    Future weather = historical average for that calendar month + the user's change.
    If `weather_history` (the long MetMalaysia record) is given, the average is taken from it,
    otherwise from df.
    Population grows by pop_growth_pct per year; tariff = last tariff + d_tariff.
    """
    if pop_growth_pct is None:
        pop_growth_pct = historical_growth_pct(df)

    src = weather_history if weather_history is not None else df
    clim = src.assign(m=src["date"].dt.month).groupby("m")[
        ["temperature", "rainfall", "humidity"]].mean()

    n = int(years * 12)
    dates = pd.date_range(df["date"].iloc[-1] + pd.offsets.MonthBegin(1), periods=n, freq="MS")
    months = dates.month

    fut = pd.DataFrame({"date": dates})
    fut["temperature"] = clim.loc[months, "temperature"].to_numpy() + d_temp
    fut["rainfall"] = np.clip(clim.loc[months, "rainfall"].to_numpy() * (1 + d_rain_pct / 100), 0, None)
    fut["humidity"] = np.clip(clim.loc[months, "humidity"].to_numpy() + d_hum, 0, 100)
    t_years = (np.arange(n) + 1) / 12
    fut["population"] = df["population"].iloc[-1] * (1 + pop_growth_pct / 100) ** t_years
    fut["tariff"] = df["tariff"].iloc[-1] + d_tariff
    fut["demand_mld"] = predict_blend(artifacts, fut)
    return fut
