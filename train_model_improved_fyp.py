
"""
PharmaPredict — Improved Random Forest Training
Uses chronological cross-validation and period-level evaluation.
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder

TARGET = "Sales_Sheet"
FEATURES = [
    "name_enc", "dosage_form_enc", "type_enc",
    "Day", "Month", "Year", "DayOfWeek", "Hour", "Minute"
]


def load_and_clean(path):
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows, {df.shape[1]} columns")

    missing = df["dosage_form"].isna().sum()
    df["dosage_form"] = df["dosage_form"].fillna("Unknown")
    print(f"Missing dosage forms filled: {missing:,}")

    before = len(df)
    df = df.drop_duplicates(
        subset=[c for c in df.columns
                if c not in ("barcode", "Sheet", "Sales_pack")]
    )
    print(f"Duplicates removed: {before - len(df):,}")

    df["addeddate"] = pd.to_datetime(
        df["addeddate"].astype(str).str.strip(),
        format="%m/%d/%Y", errors="coerce"
    )
    times = pd.to_datetime(
        df["time_"].astype(str).str.strip().str.upper()
        .str.replace(r"\s+", "", regex=True),
        format="%I:%M%p", errors="coerce"
    )

    df["Hour"] = times.dt.hour
    df["Minute"] = times.dt.minute
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=["addeddate", "Hour", TARGET]).copy()
    df[["Hour", "Minute"]] = df[["Hour", "Minute"]].astype(int)

    df["Day"] = df["addeddate"].dt.day
    df["Month"] = df["addeddate"].dt.month
    df["Year"] = df["addeddate"].dt.year
    df["DayOfWeek"] = df["addeddate"].dt.day_of_week
    df["type_enc"] = (
        df["type"].astype(str).str.strip().str.lower() == "supply"
    ).astype(int)

    return df.sort_values(
        ["addeddate", "Hour", "Minute"], kind="stable"
    ).reset_index(drop=True)


def outlier_report(df):
    q1, q3 = df[TARGET].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = int(((df[TARGET] < lo) | (df[TARGET] > hi)).sum())
    print(f"Target outliers: {n:,} ({n / len(df):.2%}); retained")
    return {
        "q1": float(q1), "q3": float(q3),
        "lower": float(lo), "upper": float(hi),
        "n_outliers": n
    }


def encode_and_split(df):
    cut = int(len(df) * 0.8)
    train = df.iloc[:cut].copy()
    test = df.iloc[cut:].copy()
    encoders = {}

    for col in ["name", "dosage_form"]:
        encoder = LabelEncoder().fit(train[col].astype(str))
        mapping = {v: i for i, v in enumerate(encoder.classes_)}
        train[col + "_enc"] = train[col].astype(str).map(mapping)
        test[col + "_enc"] = (
            test[col].astype(str).map(mapping).fillna(-1).astype(int)
        )
        encoders[col] = mapping

    print(f"Train: {len(train):,} ({train.addeddate.min().date()} to {train.addeddate.max().date()})")
    print(f"Test:  {len(test):,} ({test.addeddate.min().date()} to {test.addeddate.max().date()})")
    print(f"Unseen test products: {(test['name_enc'] == -1).mean():.2%}")
    return train, test, encoders


def evaluate(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    nonzero = actual != 0
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "MAPE_%": (
            float(np.mean(np.abs(
                (actual[nonzero] - predicted[nonzero]) /
                actual[nonzero]
            )) * 100) if nonzero.any() else float("nan")
        )
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="artifacts_improved")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--tune-sample", type=int, default=60000)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_and_clean(args.data)
    outliers = outlier_report(df)
    train, test, encoders = encode_and_split(df)

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    # Baseline Random Forest
    start = time.time()
    baseline = RandomForestRegressor(
        random_state=42, n_jobs=-1
    )
    baseline.fit(X_train, y_train)
    baseline_metrics = evaluate(
        y_test, baseline.predict(X_test)
    )
    print("\nBaseline:", baseline_metrics)
    print(f"Baseline training time: {time.time() - start:.1f}s")

    # Hyperparameter tuning
    if args.quick:
        grid = {
            "n_estimators": [50],
            "max_depth": [None, 10],
            "min_samples_leaf": [1, 3],
            "max_features": ["sqrt"]
        }
    else:
        grid = {
            "n_estimators": [100, 300],
            "max_depth": [None, 20],
            "min_samples_split": [2, 10],
            "min_samples_leaf": [1, 3],
            "max_features": ["sqrt", "log2"]
        }

    if args.tune_sample:
        X_tune = X_train.tail(args.tune_sample)
        y_tune = y_train.tail(args.tune_sample)
    else:
        X_tune, y_tune = X_train, y_train

    search = GridSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        grid,
        cv=TimeSeriesSplit(n_splits=5),
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
        verbose=1
    )
    search.fit(X_tune, y_tune)

    print("Best params:", search.best_params_)
    print(f"CV RMSE: {-search.best_score_:.4f}")

    # Train final model
    model = RandomForestRegressor(
        random_state=42,
        n_jobs=-1,
        **search.best_params_
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    tuned_metrics = evaluate(y_test, predictions)
    print("Tuned:", tuned_metrics)

    # Aggregate observed test order lines by period
    period_metrics = {}
    for label, rule in [
        ("Daily", "D"),
        ("Weekly", "W-SUN"),
        ("Monthly", "MS")
    ]:
        totals = pd.DataFrame({
            "date": test["addeddate"].to_numpy(),
            "actual": y_test.to_numpy(),
            "predicted": predictions
        }).set_index("date").resample(rule).sum()

        totals.to_csv(out / f"{label.lower()}_test_totals.csv")
        if len(totals) >= 2:
            period_metrics[label] = evaluate(
                totals["actual"], totals["predicted"]
            )

    print("Aggregated test metrics:", period_metrics)

    # Feature importance
    mdi = pd.Series(
        model.feature_importances_, index=FEATURES
    )
    sample = X_test.sample(
        min(10000, len(X_test)), random_state=42
    )
    perm = permutation_importance(
        model, sample, y_test.loc[sample.index],
        n_repeats=5, random_state=42, n_jobs=-1,
        scoring="neg_root_mean_squared_error"
    )
    importance = pd.DataFrame({
        "feature": FEATURES,
        "MDI": mdi.values,
        "Permutation": perm.importances_mean
    }).sort_values("MDI", ascending=False)
    importance.to_csv(out / "feature_importance.csv", index=False)

    # Save dashboard model
    joblib.dump({
        "model": model,
        "encoders": encoders,
        "features": FEATURES
    }, out / "rf_model.joblib", compress=3)

    results = test[
        ["addeddate", "Hour", "name",
         "dosage_form", "type", TARGET]
    ].copy()
    results["predicted"] = predictions
    results.to_csv(out / "test_predictions.csv.gz", index=False)

    cols = [
        "Invoice", "addeddate", "name",
        "dosage_form", "type", TARGET
    ]
    df[[c for c in cols if c in df.columns]].to_csv(
        out / "clean_data.csv.gz", index=False
    )

    with open(out / "metrics.json", "w", encoding="utf-8") as file:
        json.dump({
            "baseline": baseline_metrics,
            "tuned": tuned_metrics,
            "best_params": search.best_params_,
            "cv_rmse": float(-search.best_score_),
            "n_train": len(train),
            "n_test": len(test),
            "outliers": outliers,
            "period_metrics": period_metrics,
            "validation": "TimeSeriesSplit(5)",
            "prediction_unit": "order_line"
        }, file, indent=2)

    # Save charts for Chapter 4
    fig, ax = plt.subplots(figsize=(7, 4))
    importance.sort_values("MDI").plot.barh(
        x="feature", y="MDI", ax=ax, legend=False
    )
    ax.set_title("Feature importance (MDI)")
    fig.tight_layout()
    fig.savefig(out / "fig_feature_importance.png", dpi=200)
    plt.close(fig)

    daily = results.groupby(
        results["addeddate"].dt.date
    )[[TARGET, "predicted"]].sum()
    fig, ax = plt.subplots(figsize=(9, 4))
    daily.plot(ax=ax)
    ax.set_title("Daily total units: actual vs predicted")
    ax.set_xlabel("Date")
    ax.set_ylabel("Units")
    fig.tight_layout()
    fig.savefig(out / "fig_actual_vs_predicted_daily.png", dpi=200)
    plt.close(fig)

    print(f"\nDone. Artifacts saved to {out.resolve()}")


if __name__ == "__main__":
    main()
