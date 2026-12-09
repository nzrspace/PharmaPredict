
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = "pharmacy_cleaned_v3.csv"
OUT = Path("artifacts_demand_v2")
OUT.mkdir(exist_ok=True)

TRAIN_END = pd.Timestamp("2024-09-18")
VALID_END = pd.Timestamp("2024-10-18")
TEST_END = pd.Timestamp("2024-12-31")

FEATURES = [
    "product_id", "dow", "month", "day",
    "lag1", "lag7", "lag14", "lag28",
    "roll7", "roll14", "roll28",
    "nonzero7", "nonzero28", "days_since_sale"
]

INVALID = {"c%2-a", "xxxxxxxxx", "xxxxxxxxxxx"}

COSMETICS = [
    "mascara", "eyebrow", "eyelash", "lipstick",
    "lip gloss", "lip tint", "blush", "concealer",
    "nail polish", "perfume", "brow gel",
    "brow pencil", "eyeshadow", "foundation makeup"
]


def valid_name(value):
    s = str(value).strip()
    if s.lower() in INVALID:
        return False
    if len(re.sub(r"[^A-Za-z0-9]", "", s)) < 3:
        return False
    if s.isdigit():
        return False
    return not any(
        re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", s.lower())
        for t in COSMETICS
    )


def make_features(history, date, pid):
    a = np.asarray(history, dtype=float)

    def lag(n):
        return float(a[-n]) if len(a) >= n else 0.0

    def avg(n):
        return float(a[-n:].mean()) if len(a) else 0.0

    def count(n):
        return int(np.count_nonzero(a[-n:]))

    sold = np.flatnonzero(a > 0)
    since = len(a) - sold[-1] if len(sold) else 365

    return [
        pid, date.weekday(), date.month, date.day,
        lag(1), lag(7), lag(14), lag(28),
        avg(7), avg(14), avg(28),
        count(7), count(28), min(int(since), 365)
    ]


def make_training(pivot, dates, ids, cutoff):
    X, y = [], []
    n = dates.searchsorted(cutoff)

    for j, (name, pid) in enumerate(ids.items()):
        values = pivot[name].to_numpy(dtype=float)

        for i in range(28, n):
            X.append(make_features(values[:i], dates[i], pid))
            y.append(values[i])

        if (j + 1) % 400 == 0:
            print("Prepared", j + 1, "products", flush=True)

    return (
        pd.DataFrame(X, columns=FEATURES),
        np.asarray(y)
    )


def forecast(model, pivot, ids, start, end):
    days = pd.date_range(start, end, freq="D")

    histories = {
        name: pivot.loc[pivot.index < start, name].tolist()
        for name in ids
    }

    rows = []

    for i, day in enumerate(days):
        X = pd.DataFrame(
            [
                make_features(histories[name], day, pid)
                for name, pid in ids.items()
            ],
            columns=FEATURES
        )

        predictions = np.maximum(model.predict(X), 0)

        for (name, _), pred in zip(ids.items(), predictions):
            histories[name].append(float(pred))
            rows.append((
                name, day,
                float(pivot.at[day, name]),
                float(pred)
            ))

        if (i + 1) % 10 == 0:
            print("Forecasted", i + 1, "days", flush=True)

    return pd.DataFrame(
        rows, columns=["name", "date", "actual", "predicted"]
    )


def score(actual, predicted):
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)

    return {
        "MAE": round(float(mean_absolute_error(a, p)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(a, p))), 4),
        "R2": round(float(r2_score(a, p)), 4),
        "WAPE_%": round(
            float(100 * np.abs(a - p).sum() / max(np.abs(a).sum(), 1)),
            2
        )
    }


def evaluate(df):
    results = {"daily": score(df.actual, df.predicted)}

    for label, rule in [
        ("weekly", "W-SUN"),
        ("monthly", "MS")
    ]:
        temp = df.copy()
        temp["period"] = (
            temp["date"].dt.to_period("W-SUN").dt.start_time
            if label == "weekly"
            else temp["date"].dt.to_period("M").dt.start_time
        )

        grouped = temp.groupby(
            ["name", "period"], as_index=False
        ).agg(
            actual=("actual", "sum"),
            predicted=("predicted", "sum"),
            days=("date", "size")
        )

        expected = (
            7 if label == "weekly"
            else grouped["period"].dt.days_in_month
        )

        complete = grouped[grouped["days"] == expected]

        if not complete.empty:
            results[label] = score(
                complete.actual, complete.predicted
            )

    return results


print("Loading data...", flush=True)

df = pd.read_csv(DATA, low_memory=False)

df["addeddate"] = pd.to_datetime(
    df["addeddate"], format="%m/%d/%Y", errors="coerce"
)
df["Sales_Sheet"] = pd.to_numeric(
    df["Sales_Sheet"], errors="coerce"
)

df = df.dropna(subset=["name", "addeddate", "Sales_Sheet"])
df = df[
    (df["Sales_Sheet"] >= 0)
    & df["name"].map(valid_name)
    & df["addeddate"].between("2024-01-01", TEST_END)
].copy()

df["name"] = df["name"].astype(str).str.strip()

daily = df.groupby(
    ["name", "addeddate"], as_index=False
)["Sales_Sheet"].sum()

counts = daily[
    daily["addeddate"] <= TRAIN_END
].groupby("name")["addeddate"].nunique()

products = sorted(counts[counts >= 20].index)
ids = {name: i for i, name in enumerate(products)}

dates = pd.date_range("2024-01-01", TEST_END, freq="D")

pivot = (
    daily[daily["name"].isin(products)]
    .pivot(index="addeddate", columns="name", values="Sales_Sheet")
    .reindex(index=dates, columns=products)
    .fillna(0)
)

print("Supported products:", len(products), flush=True)

X, y = make_training(
    pivot, dates, ids, TRAIN_END + pd.Timedelta(days=1)
)

configs = [
    dict(n_estimators=80, max_depth=12,
         min_samples_leaf=5, min_samples_split=10,
         max_features=0.8),

    dict(n_estimators=100, max_depth=18,
         min_samples_leaf=3, min_samples_split=8,
         max_features=0.8),

    dict(n_estimators=100, max_depth=14,
         min_samples_leaf=8, min_samples_split=16,
         max_features=0.8)
]

validation_results = []

for i, params in enumerate(configs, 1):
    print(f"\nTraining candidate {i}/3...", flush=True)

    model = RandomForestRegressor(
        **params, random_state=42, n_jobs=-1
    )
    model.fit(X, y)

    val = forecast(
        model, pivot, ids,
        TRAIN_END + pd.Timedelta(days=1), VALID_END
    )

    metrics = evaluate(val)

    print("Validation metrics:", metrics, flush=True)

    validation_results.append({
        "candidate": i,
        "params": params,
        "metrics": metrics
    })

best = min(
    validation_results,
    key=lambda item: item["metrics"]["daily"]["RMSE"]
)

print("\nBest candidate:", best["candidate"], flush=True)

# Retrain using all data before the test period
X_final, y_final = make_training(
    pivot, dates, ids, VALID_END + pd.Timedelta(days=1)
)

model = RandomForestRegressor(
    **best["params"], random_state=42, n_jobs=-1
)
model.fit(X_final, y_final)

print("\nEvaluating final test period...", flush=True)

test = forecast(
    model, pivot, ids,
    VALID_END + pd.Timedelta(days=1), TEST_END
)

metrics = evaluate(test)
metrics["n_products"] = len(products)
metrics["n_train_rows"] = len(X_final)
metrics["train_end"] = "2024-10-18"
metrics["test_start"] = "2024-10-19"
metrics["selected_params"] = best["params"]

joblib.dump(
    {
        "model": model,
        "features": FEATURES,
        "product_ids": ids,
        "start_date": str(dates.min().date()),
        "last_date": str(dates.max().date()),
        "history": {
            name: pivot[name].to_numpy(dtype=np.float32)
            for name in products
        }
    },
    OUT / "daily_demand_model.joblib",
    compress=3
)

test.to_csv(
    OUT / "daily_backtest.csv.gz",
    index=False,
    compression="gzip"
)

pd.DataFrame({"name": products}).to_csv(
    OUT / "supported_products.csv", index=False
)

with open(OUT / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

with open(OUT / "validation_results.json", "w") as f:
    json.dump(validation_results, f, indent=2)

print("\nFINAL TEST RESULTS")
print(json.dumps(metrics, indent=2))
print("\nSaved to:", OUT)
