
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ART_V1 = Path("artifacts_demand")
ART_V2 = Path("artifacts_demand_v2")

TEST_START = pd.Timestamp("2024-10-19")
TEST_END = pd.Timestamp("2024-12-31")

# 1. Load existing model predictions
v1 = pd.read_csv(
    ART_V1 / "daily_backtest.csv.gz",
    parse_dates=["date"]
)

v2 = pd.read_csv(
    ART_V2 / "daily_backtest.csv.gz",
    parse_dates=["date"]
)

matched = v1.merge(
    v2,
    on=["name", "date"],
    suffixes=("_v1", "_v2"),
    validate="one_to_one"
)

matched = matched[
    matched["date"].between(TEST_START, TEST_END)
].copy()

assert np.allclose(
    matched["actual_v1"],
    matched["actual_v2"]
), "Actual demand values do not match."

matched = matched.rename(
    columns={"actual_v2": "actual"}
)

products = sorted(matched["name"].unique())
test_dates = pd.date_range(TEST_START, TEST_END)

assert len(products) == 1667
assert len(matched) == 123358

# 2. Load historical product demand
bundle = joblib.load(
    ART_V2 / "daily_demand_model.joblib"
)

start_date = pd.Timestamp(bundle["start_date"])
last_date = pd.Timestamp(bundle["last_date"])

history_dates = pd.date_range(
    start_date, last_date, freq="D"
)

# 3. Generate recursive 28-day moving-average forecasts
rows = []

for product in products:

    values = np.asarray(
        bundle["history"][product],
        dtype=float
    )

    assert len(values) == len(history_dates)

    # Use only actual demand before the test period
    history = values[
        history_dates < TEST_START
    ].tolist()

    assert len(history) >= 28

    for date in test_dates:

        prediction = max(
            0.0,
            float(np.mean(history[-28:]))
        )

        rows.append(
            (product, date, prediction)
        )

        # Append prediction, not actual test demand
        history.append(prediction)

baseline = pd.DataFrame(
    rows,
    columns=["name", "date", "baseline"]
)

comparison = matched.merge(
    baseline,
    on=["name", "date"],
    validate="one_to_one"
)

assert len(comparison) == 123358

# 4. Evaluation metrics
def evaluate(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    total_actual = np.abs(actual).sum()

    return {
        "MAE": mean_absolute_error(
            actual, predicted
        ),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
        "WAPE (%)": (
            100 * np.abs(actual - predicted).sum()
            / total_actual
            if total_actual > 0 else np.nan
        )
    }

# 5. Evaluate daily, weekly and monthly
columns = [
    "actual",
    "baseline",
    "predicted_v1",
    "predicted_v2"
]

results = []

for frequency, rule in [
    ("Daily", None),
    ("Weekly", "W-SUN"),
    ("Monthly", "MS")
]:

    if rule is None:
        data = comparison.copy()

    else:
        grouped = comparison.groupby([
            "name",
            pd.Grouper(key="date", freq=rule)
        ])

        data = grouped[columns].sum().reset_index()

        counts = grouped.size().reset_index(
            name="n"
        )

        data = data.merge(
            counts,
            on=["name", "date"]
        )

        # Include complete calendar periods only
        if frequency == "Weekly":
            data = data[data["n"] == 7]

        else:
            data = data[
                data["n"] ==
                data["date"].dt.days_in_month
            ]

    for model, column in [
        ("Baseline", "baseline"),
        ("V1", "predicted_v1"),
        ("V2", "predicted_v2")
    ]:

        metrics = evaluate(
            data["actual"],
            data[column]
        )

        results.append({
            "Frequency": frequency,
            "Model": model,
            **metrics
        })

# 6. Display and save results
results = pd.DataFrame(results).round(4)

print("\n28-DAY MOVING-AVERAGE BASELINE COMPARISON")
print("=" * 75)

print("Matched products:", len(products))
print("Product-day observations:", len(comparison))
print("Testing start:", TEST_START.date())
print("Testing end:", TEST_END.date())

print("\nMODEL PERFORMANCE COMPARISON\n")
print(results.to_string(index=False))

output = ART_V2 / "baseline_comparison.csv"

results.to_csv(output, index=False)

print("\nResults saved to:", output)
