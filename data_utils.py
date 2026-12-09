"""
Helpers for the dashboard's "upload your own dataset" feature.
prepare_upload() cleans an uploaded table the same way train_model.py does, so the
saved Random Forest can be applied to it.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET = "Sales_Sheet"
REQUIRED = ["name", "dosage_form", "addeddate", "time_", "type"]
OPTIONAL = ["Invoice", TARGET]


def _parse_dates(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    d = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")  # 4/7/2024
    if d.isna().mean() > 0.05:  # fall back to other common formats (2024-04-07, ...)
        d2 = pd.to_datetime(s, errors="coerce", format="mixed")
        if d2.isna().sum() < d.isna().sum():
            d = d2
    return d


def _parse_times(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip().str.upper().str.replace(r"\s+", "", regex=True)  # 2:52PM
    t = pd.to_datetime(s, format="%I:%M%p", errors="coerce")
    if t.isna().mean() > 0.05:
        t2 = pd.to_datetime(s, errors="coerce", format="mixed")  # 14:52, 14:52:10 ...
        if t2.isna().sum() < t.isna().sum():
            t = t2
    return t


def prepare_upload(raw: pd.DataFrame, encoders: dict):
    """Return (clean_df, info). Raises ValueError with a plain-English message."""
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Accept different capitalisation, e.g. "Name" or "ADDEDDATE"
    lower = {c.lower(): c for c in df.columns}
    rename = {lower[n.lower()]: n for n in REQUIRED + OPTIONAL
              if n not in df.columns and n.lower() in lower}
    df = df.rename(columns=rename)

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            f"Your file is missing these required columns: {', '.join(missing)}. "
            f"Columns found: {', '.join(df.columns[:15])}. "
            "Rename your columns to match, or download the template in the sidebar."
        )
    if df.empty:
        raise ValueError("Your file has no rows.")

    info = {"n_input": len(df)}
    df["name"] = df["name"].astype(str).str.strip()
    df["dosage_form"] = df["dosage_form"].fillna("Unknown").astype(str).str.strip()
    df["type"] = df["type"].astype(str).str.strip()

    df["addeddate"] = _parse_dates(df["addeddate"])
    t = _parse_times(df["time_"])
    df["Hour"], df["Minute"] = t.dt.hour, t.dt.minute
    bad = df["addeddate"].isna() | df["Hour"].isna()
    info["n_dropped_dates"] = int(bad.sum())
    df = df.loc[~bad].copy()
    if df.empty:
        raise ValueError(
            "No rows had a readable date and time. Dates should look like 4/7/2024 "
            "(month/day/year) and times like 2:52PM."
        )
    df[["Hour", "Minute"]] = df[["Hour", "Minute"]].astype(int)

    # Optional real values (lets the dashboard measure accuracy)
    info["has_actual"] = False
    info["n_dropped_target"] = 0
    if TARGET in df.columns:
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
        if df[TARGET].notna().any():
            info["n_dropped_target"] = int(df[TARGET].isna().sum())
            df = df.loc[df[TARGET].notna()].copy()
            info["has_actual"] = True
        else:
            df = df.drop(columns=[TARGET])

    # Same features as training (Table 3.3)
    df["Day"] = df["addeddate"].dt.day
    df["Month"] = df["addeddate"].dt.month
    df["Year"] = df["addeddate"].dt.year
    df["DayOfWeek"] = df["addeddate"].dt.day_of_week
    df["type_enc"] = (df["type"].str.lower() == "supply").astype(int)
    df["name_enc"] = df["name"].map(encoders["name"])
    df["dosage_form_enc"] = df["dosage_form"].map(encoders["dosage_form"])
    info["unseen_name_pct"] = float(df["name_enc"].isna().mean() * 100)
    info["unseen_form_pct"] = float(df["dosage_form_enc"].isna().mean() * 100)
    df["name_enc"] = df["name_enc"].fillna(-1).astype(int)  # -1 = product not seen in training
    df["dosage_form_enc"] = df["dosage_form_enc"].fillna(-1).astype(int)

    info["n_used"] = len(df)
    return df.reset_index(drop=True), info


def evaluate(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    nz = y_true != 0
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_%": float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100) if nz.any() else float("nan"),
    }


TEMPLATE_CSV = (
    "Invoice,name,dosage_form,addeddate,time_,type,Sales_Sheet\n"
    "1000001,istovin 20mg,Capsule,11/04/2025,2:52PM,Drug,2\n"
    "1000001,TMS forte 800/160mg,Tablet,11/04/2025,2:53PM,Drug,1\n"
    "1000002,caelin %2 sulfur,Soap,11/05/2025,10:15AM,Supply,1\n"
)
