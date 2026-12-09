"""
Predicting Online Pharmacy Order Demand Using Random Forest
Training pipeline: Phase 2 (preprocessing), Phase 4 (model development),
Phase 6 (evaluation + feature importance).

Usage:
    python train_model.py --data path/to/pharmacy.csv
    python train_model.py --data path/to/pharmacy.csv --quick   # small grid, for testing

Expected columns (Kaggle dataset): Invoice, barcode, name, dosage_form,
addeddate (MM/DD/YYYY), time_ (HH:MM AM/PM), type, Sheet, Sales_pack, Sales_Sheet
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
FEATURES = ["name_enc", "dosage_form_enc", "type_enc",
            "Day", "Month", "Year", "DayOfWeek", "Hour", "Minute"]
LEAKAGE_COLS = ["Sheet", "Sales_pack"]  # direct sales outcomes, excluded (Section 3.2.1)


# ------------------------------------------------------------------ Phase 2
def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows, {df.shape[1]} columns")

    # Missing values: dosage_form -> "Unknown" (Section 3.2.2)
    n_missing = df["dosage_form"].isna().sum()
    df["dosage_form"] = df["dosage_form"].fillna("Unknown")
    print(f"dosage_form missing filled with 'Unknown': {n_missing:,}")

    # Duplicates and barcode as string
    before = len(df)
    df = df.drop_duplicates()
    print(f"Duplicates removed: {before - len(df):,}")
    if "barcode" in df.columns:
        df["barcode"] = df["barcode"].astype(str)

    # Parse date and time, then sort chronologically
    # Dates look like 4/7/2024 (month/day/year); times look like 2:52PM
    df["addeddate"] = pd.to_datetime(df["addeddate"].astype(str).str.strip(), format="%m/%d/%Y", errors="coerce")
    tt = df["time_"].astype(str).str.strip().str.upper().str.replace(r"\s+", "", regex=True)
    t = pd.to_datetime(tt, format="%I:%M%p", errors="coerce")
    print(f"Unparsed dates: {df['addeddate'].isna().sum()}, unparsed times: {t.isna().sum()}")
    df["Hour"], df["Minute"] = t.dt.hour, t.dt.minute
    df = df.dropna(subset=["addeddate", "Hour", TARGET]).copy()
    df[["Hour", "Minute"]] = df[["Hour", "Minute"]].astype(int)

    # Feature extraction (Table 3.3)
    df["Day"] = df["addeddate"].dt.day
    df["Month"] = df["addeddate"].dt.month
    df["Year"] = df["addeddate"].dt.year
    df["DayOfWeek"] = df["addeddate"].dt.dayofweek  # 0 = Monday
    df["type_enc"] = (df["type"].astype(str).str.strip().str.lower() == "supply").astype(int)
    df = df.sort_values(["addeddate", "Hour", "Minute"], kind="stable").reset_index(drop=True)
    return df


def outlier_report(df: pd.DataFrame) -> dict:
    """Proposal says outlier detection is applied to the target. This reports it
    (IQR rule) but does NOT drop rows, so the test set stays realistic."""
    q1, q3 = df[TARGET].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[TARGET] < lo) | (df[TARGET] > hi)).sum())
    print(f"Target outliers (IQR rule): {n_out:,} rows ({n_out / len(df):.2%}); kept in data")
    return {"q1": float(q1), "q3": float(q3), "lower": float(lo), "upper": float(hi), "n_outliers": n_out}


def encode_and_split(df: pd.DataFrame):
    """Label-encode name and dosage_form, then chronological 80/20 split.
    Encoders are fitted on the TRAINING part only; unseen test categories -> -1."""
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut].copy(), df.iloc[cut:].copy()

    encoders = {}
    for col in ["name", "dosage_form"]:
        le = LabelEncoder().fit(train[col].astype(str))
        mapping = {c: i for i, c in enumerate(le.classes_)}
        train[f"{col}_enc"] = train[col].astype(str).map(mapping)
        test[f"{col}_enc"] = test[col].astype(str).map(mapping).fillna(-1).astype(int)
        encoders[col] = mapping
    print(f"Train: {len(train):,} ({train.addeddate.min().date()} to {train.addeddate.max().date()})")
    print(f"Test : {len(test):,} ({test.addeddate.min().date()} to {test.addeddate.max().date()})")
    unseen = (test["name_enc"] == -1).mean()
    print(f"Test rows with a product name unseen in training: {unseen:.2%}")
    return train, test, encoders


# ------------------------------------------------------------------ Phase 6
def evaluate(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    nz = y_true != 0  # MAPE undefined at 0
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_%": float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100) if nz.any() else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--quick", action="store_true", help="tiny grid for a fast test run")
    ap.add_argument("--tune-sample", type=int, default=60000,
                    help="rows (most recent in training set) used for GridSearchCV; 0 = all")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Phase 2
    df = load_and_clean(args.data)
    outliers = outlier_report(df)
    train, test, encoders = encode_and_split(df)
    X_tr, y_tr = train[FEATURES], train[TARGET]
    X_te, y_te = test[FEATURES], test[TARGET]

    # Phase 4, Step 1: baseline (default settings)
    t0 = time.time()
    base = RandomForestRegressor(random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    base_metrics = evaluate(y_te, base.predict(X_te))
    print(f"\nBaseline  {base_metrics}  ({time.time() - t0:.0f}s)")

    # Step 2: GridSearchCV, 5-fold, scored on RMSE (Table 3.5)
    if args.quick:
        grid = {"n_estimators": [50], "max_depth": [None, 10], "min_samples_leaf": [1, 3],
                "max_features": ["sqrt"]}
    else:
        grid = {"n_estimators": [100, 300], "max_depth": [None, 20],
                "min_samples_split": [2, 10], "min_samples_leaf": [1, 3],
                "max_features": ["sqrt", "log2"]}
    X_tune, y_tune = (X_tr, y_tr) if not args.tune_sample else (X_tr.tail(args.tune_sample), y_tr.tail(args.tune_sample))
    gs = GridSearchCV(RandomForestRegressor(random_state=42, n_jobs=-1), grid, cv=TimeSeriesSplit(n_splits=5),
                      scoring="neg_root_mean_squared_error", n_jobs=1, verbose=1)
    gs.fit(X_tune, y_tune)
    print(f"Best params: {gs.best_params_}  (CV RMSE {-gs.best_score_:.4f})")

    # Step 4: final model on the FULL training set with best params
    final = RandomForestRegressor(random_state=42, n_jobs=-1, **gs.best_params_).fit(X_tr, y_tr)
    pred = final.predict(X_te)
    tuned_metrics = evaluate(y_te, pred)
    print(f"Tuned     {tuned_metrics}")

    # Feature importance: MDI and permutation (Section 3.6.2)
    mdi = pd.Series(final.feature_importances_, index=FEATURES)
    samp = X_te.sample(min(10000, len(X_te)), random_state=42)
    perm = permutation_importance(final, samp, y_te.loc[samp.index], n_repeats=5,
                                  random_state=42, n_jobs=-1,
                                  scoring="neg_root_mean_squared_error")
    imp = pd.DataFrame({"feature": FEATURES, "MDI": mdi.values,
                        "Permutation": perm.importances_mean}).sort_values("MDI", ascending=False)
    imp.to_csv(out / "feature_importance.csv", index=False)

    # Save artefacts for the dashboard
    joblib.dump({"model": final, "encoders": encoders, "features": FEATURES}, out / "rf_model.joblib", compress=3)
    res = test[["addeddate", "Hour", "name", "dosage_form", "type", TARGET]].copy()
    res["predicted"] = pred
    res.to_csv(out / "test_predictions.csv.gz", index=False)
    cols = ["Invoice", "addeddate", "name", "dosage_form", "type", TARGET]
    df[[c for c in cols if c in df.columns]].to_csv(out / "clean_data.csv.gz", index=False)
    json.dump({"baseline": base_metrics, "tuned": tuned_metrics, "best_params": gs.best_params_,
               "cv_rmse": float(-gs.best_score_), "n_train": len(train), "n_test": len(test),
               "outliers": outliers}, open(out / "metrics.json", "w"), indent=2)

    # Figures for the thesis (Chapter 4)
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.sort_values("MDI").plot.barh(x="feature", y="MDI", ax=ax, legend=False, color="#2a6f97")
    ax.set_title("Feature importance (MDI)"); ax.set_xlabel("Importance")
    fig.tight_layout(); fig.savefig(out / "fig_feature_importance.png", dpi=200); plt.close(fig)

    daily = res.groupby(res["addeddate"].dt.date)[[TARGET, "predicted"]].sum()
    fig, ax = plt.subplots(figsize=(9, 4))
    daily.plot(ax=ax); ax.set_title("Daily total units: actual vs predicted (test set)")
    ax.set_xlabel("Date"); ax.set_ylabel("Units")
    fig.tight_layout(); fig.savefig(out / "fig_actual_vs_predicted_daily.png", dpi=200); plt.close(fig)

    print(f"\nDone. Artefacts saved to {out.resolve()}")


if __name__ == "__main__":
    main()
