"""Choose the two-model hybrid from REAL data: Kelantan yearly water consumption (OpenDOSM).

Run:  python src/select_hybrid.py      (about half a minute, before src/train.py)

Why yearly data? The monthly demand in master_dataset.csv is still a synthetic placeholder, so it
cannot show which hybrid is better. The yearly consumption is real, but short.

Method (walk-forward): to forecast a year, train only on the years before it, then move on one year.
  2013-2017  CHOOSE: the pair with the lowest RMSE here is selected
  2018-2024  CHECK : reported only, never used to choose
Each pair is a weighted average. The weights are 1/RMSE of each model on the training years only.
The weather of the forecast year is taken as known, as in the dashboard's scenarios.
"""
import itertools
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

FEATURES = ["previous_year", "population", "rainfall_total", "temperature_mean", "humidity_mean"]
CHOOSE, CHECK = range(2013, 2018), range(2018, 2025)
SEEDS = range(3)   # average a few random starts so the result does not depend on one lucky seed
NAMES = ["Random Forest", "XGBoost", "ANN"]
BASELINE = "Baseline (same as last year)"


def make(name, seed):
    """Small, fixed settings: with 6 to 17 training years there is too little data for a grid search."""
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=200, max_depth=3, random_state=seed)
    if name == "XGBoost":
        return XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=2, subsample=0.8,
                            random_state=seed, n_jobs=1)
    return make_pipeline(MinMaxScaler(), TransformedTargetRegressor(
        regressor=MLPRegressor(hidden_layer_sizes=(16,), learning_rate_init=0.01, max_iter=3000,
                               random_state=seed), transformer=StandardScaler()))


def fit_predict(name, X, y, X_new):
    return np.mean([make(name, s).fit(X, y).predict(X_new) for s in SEEDS], axis=0)


def rmse(actual, pred):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(pred)) ** 2)))


def walk_forward(annual):
    rows = {}
    for year in [*CHOOSE, *CHECK]:
        past = annual[annual.index < year]
        X, y = past[FEATURES].to_numpy(), past["consumption_total"].to_numpy()
        pred = {m: fit_predict(m, X, y, annual.loc[[year], FEATURES].to_numpy())[0] for m in NAMES}
        folds = list(TimeSeriesSplit(n_splits=3, test_size=1).split(X))
        err = {m: rmse([y[v][0] for _, v in folds],
                       [fit_predict(m, X[t], y[t], X[v])[0] for t, v in folds]) for m in NAMES}
        row = dict(pred)
        for a, b in itertools.combinations(NAMES, 2):
            wa, wb = 1 / err[a], 1 / err[b]
            row[f"{a} + {b}"] = (wa * pred[a] + wb * pred[b]) / (wa + wb)
        row[BASELINE] = annual.loc[year, "previous_year"]
        rows[year] = row
    return pd.DataFrame(rows).T


def main():
    annual = pd.read_csv("data/kelantan_annual.csv").set_index("year")
    annual["previous_year"] = annual["consumption_total"].shift()
    annual = annual.dropna(subset=["previous_year", "consumption_total"])
    pred = walk_forward(annual)
    actual = annual["consumption_total"]

    table = pd.DataFrame([{
        "model": m,
        "rmse_choose": round(rmse(actual[list(CHOOSE)], pred.loc[list(CHOOSE), m]), 2),
        "rmse_check": round(rmse(actual[list(CHECK)], pred.loc[list(CHECK), m]), 2),
    } for m in pred.columns])
    pairs = table[table["model"].str.contains(r" \+ ")]
    chosen = pairs.loc[pairs["rmse_choose"].idxmin(), "model"]

    with open("models/hybrid_selection.json", "w") as f:
        json.dump({"pair": chosen.split(" + "),
                   "data": "Kelantan yearly water consumption, OpenDOSM (real)",
                   "choose_years": [CHOOSE[0], CHOOSE[-1]], "check_years": [CHECK[0], CHECK[-1]],
                   "table": table.to_dict(orient="records")}, f, indent=2)
    print(table.to_string(index=False))
    print("Chosen hybrid:", chosen)


if __name__ == "__main__":
    main()
