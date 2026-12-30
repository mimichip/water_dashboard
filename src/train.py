"""Train RF, XGBoost and ANN, blend the chosen TWO, and save everything the dashboard needs.

Run after `python src/prepare_data.py` and `python src/select_hybrid.py`:  python src/train.py
"""
import itertools
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, os.path.dirname(__file__))
from config import DEMAND_IS_REAL  # noqa: E402

warnings.filterwarnings("ignore")

FEATURES = ["temperature", "rainfall", "humidity", "population", "tariff"]
TARGET = "demand_mld"

df = pd.read_csv("data/master_dataset.csv", parse_dates=["date"]).sort_values("date")

# 1. Chronological 70/30 split (no shuffling)
split = int(len(df) * 0.7)
train, test = df.iloc[:split], df.iloc[split:]

# 2. Fit the scaler on TRAIN only, then apply to test (prevents leakage)
scaler = MinMaxScaler().fit(train[FEATURES])
X_train, X_test = scaler.transform(train[FEATURES]), scaler.transform(test[FEATURES])
y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()

cv = TimeSeriesSplit(n_splits=3)  # time-aware cross-validation

searches = {
    "Random Forest": GridSearchCV(
        RandomForestRegressor(random_state=42),
        {"n_estimators": [100, 300], "max_depth": [3, 5, None]},
        cv=cv, scoring="neg_root_mean_squared_error",
    ),
    "XGBoost": GridSearchCV(
        XGBRegressor(random_state=42, objective="reg:squarederror"),
        {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]},
        cv=cv, scoring="neg_root_mean_squared_error",
    ),
    "ANN": GridSearchCV(
        # The target (~hundreds of MLD) is standardised for the ANN only
        TransformedTargetRegressor(
            regressor=MLPRegressor(max_iter=3000, random_state=42),
            transformer=StandardScaler(),
        ),
        {"regressor__hidden_layer_sizes": [(16,), (32, 16)],
         "regressor__activation": ["relu", "tanh"],
         "regressor__learning_rate_init": [0.001, 0.01]},
        cv=cv, scoring="neg_root_mean_squared_error",
    ),
}

models, preds, metrics, cv_rmse = {}, {}, {}, {}
for name, search in searches.items():
    search.fit(X_train, y_train)
    models[name] = search.best_estimator_
    cv_rmse[name] = float(-search.best_score_)  # RMSE from time-series CV on TRAIN data
    preds[name] = models[name].predict(X_test)
    print(name, "best params:", search.best_params_)

# 3. Blending layer: two models, inverse-RMSE weights (better model -> bigger weight).
#    Weights use CV error on the training data, NOT test error, to avoid leakage.
def pair_weights(pair):
    inv = {k: 1 / cv_rmse[k] for k in pair}
    return {k: v / sum(inv.values()) for k, v in inv.items()}


# Compare the three possible pairs by CV on the training period
folds = list(cv.split(X_train))
fold_preds = {m: [clone(models[m]).fit(X_train[a], y_train[a]).predict(X_train[b]) for a, b in folds]
              for m in models}
pairs = []
for pair in itertools.combinations(models, 2):
    w = pair_weights(pair)
    fold_rmse = [np.sqrt(mean_squared_error(y_train[b], sum(w[k] * fold_preds[k][i] for k in pair)))
                 for i, (_, b) in enumerate(folds)]
    pairs.append({"pair": list(pair), "cv_rmse": float(np.mean(fold_rmse)),
                  "test_rmse": float(np.sqrt(mean_squared_error(y_test, sum(w[k] * preds[k] for k in pair))))})

if DEMAND_IS_REAL:      # real monthly demand: the lowest CV error decides (never the test error)
    hybrid = min(pairs, key=lambda p: p["cv_rmse"])["pair"]
    chosen_by = "cross-validation on the monthly training period"
else:                   # placeholder demand cannot rank models: use the choice made on real yearly data
    with open("models/hybrid_selection.json") as f:
        hybrid = json.load(f)["pair"]
    chosen_by = "real yearly Kelantan consumption (src/select_hybrid.py)"
weights = pair_weights(hybrid)
preds["Hybrid (Blend)"] = sum(weights[k] * preds[k] for k in weights)
print("Hybrid:", " + ".join(hybrid), "| chosen by", chosen_by)

for name, p in preds.items():
    metrics[name] = {
        "MAE": float(mean_absolute_error(y_test, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, p))),
        "R2": float(r2_score(y_test, p)),
    }

# 4. Save artefacts
joblib.dump({"models": {k: models[k] for k in weights}, "weights": weights, "scaler": scaler, "features": FEATURES},
            "models/hybrid_model.joblib")
with open("models/metrics.json", "w") as f:
    json.dump({"metrics": metrics, "weights": weights, "hybrid": hybrid, "chosen_by": chosen_by,
               "pairs": pairs}, f, indent=2)

out = test[["date", TARGET]].copy()
for name, p in preds.items():
    out[name] = p
out.to_csv("data/test_predictions.csv", index=False)

print(json.dumps(metrics, indent=2))
print("Blend weights:", weights)
