"""Train RF + XGBoost + ANN, blend them, and save everything the dashboard needs.

Run after `python src/prepare_data.py`:  python src/train.py
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBRegressor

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

# 3. Blending layer: inverse-RMSE weights (better model -> bigger weight).
#    Weights use CV error on the training data, NOT test error, to avoid leakage.
inv = {k: 1 / v for k, v in cv_rmse.items()}
weights = {k: v / sum(inv.values()) for k, v in inv.items()}
preds["Hybrid (Blend)"] = sum(weights[k] * preds[k] for k in weights)

for name, p in preds.items():
    metrics[name] = {
        "MAE": float(mean_absolute_error(y_test, p)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, p))),
        "R2": float(r2_score(y_test, p)),
    }

# 4. Save artefacts
joblib.dump({"models": models, "weights": weights, "scaler": scaler, "features": FEATURES},
            "models/hybrid_model.joblib")
with open("models/metrics.json", "w") as f:
    json.dump({"metrics": metrics, "weights": weights}, f, indent=2)

out = test[["date", TARGET]].copy()
for name, p in preds.items():
    out[name] = p
out.to_csv("data/test_predictions.csv", index=False)

print(json.dumps(metrics, indent=2))
print("Blend weights:", weights)
