
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ART = Path("artifacts_demand")

print("Loading Random Forest backtest...")

df = pd.read_csv(
    ART / "daily_backtest.csv.gz",
    parse_dates=["date"]
)

print("Loading historical demand...")

bundle = joblib.load(
    ART / "daily_demand_model.joblib"
)

test_start = df["date"].min().normalize()

history_start = pd.Timestamp(
    bundle["start_date"]
).normalize()

history_last = pd.Timestamp(
    bundle["last_date"]
).normalize()

print("Test start:", test_start.date())
print("History ends:", history_last.date())

# The saved history extends through the end of 2024.
# Only use observations BEFORE the test period.
cutoff = (test_start - history_start).days

baseline_by_product = {}

for product in df["name"].unique():

    history = np.asarray(
        bundle["history"][product],
        dtype=float
    )

    train_history = history[:cutoff]

    if len(train_history) >= 7:
        baseline = float(
            train_history[-7:].mean()
        )
    else:
        baseline = 0.0

    baseline_by_product[product] = baseline

df["baseline"] = (
    df["name"].map(baseline_by_product)
)

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    denominator = np.abs(actual).sum()

    wape = (
        np.abs(actual - predicted).sum()
        / denominator * 100
        if denominator > 0
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "WAPE (%)": wape
    }


def evaluate_frequency(data, frequency):

    if frequency == "Daily":
        evaluated = data.copy()

    else:

        rule = (
            "W-SUN"
            if frequency == "Weekly"
            else "MS"
        )

        evaluated = (
            data.groupby(
                ["name", pd.Grouper(key="date", freq=rule)]
            )[["actual", "predicted", "baseline"]]
            .sum()
            .reset_index()
        )

    actual = evaluated["actual"]

    rf = calculate_metrics(
        actual, evaluated["predicted"]
    )

    baseline = calculate_metrics(
        actual, evaluated["baseline"]
    )

    return rf, baseline


results = []

for frequency in ["Daily", "Weekly", "Monthly"]:

    rf, baseline = evaluate_frequency(
        df, frequency
    )

    for model_name, scores in [
        ("Random Forest", rf),
        ("7-day Baseline", baseline)
    ]:

        results.append({
            "Frequency": frequency,
            "Model": model_name,
            **scores
        })


result_df = pd.DataFrame(results)

print("\nBASELINE COMPARISON")
print(
    result_df.round(4).to_string(
        index=False
    )
)

output = ART / "baseline_comparison.csv"

result_df.to_csv(
    output,
    index=False
)

print("\nSaved to:", output)
