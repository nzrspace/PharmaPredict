
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

v1 = pd.read_csv(
    "artifacts_demand/daily_backtest.csv.gz",
    parse_dates=["date"]
)

v2 = pd.read_csv(
    "artifacts_demand_v2/daily_backtest.csv.gz",
    parse_dates=["date"]
)

# Keep identical product-date combinations
merged = v1.merge(
    v2,
    on=["name", "date"],
    suffixes=("_v1", "_v2"),
    validate="one_to_one"
)

# Confirm actual demand agrees
if not np.allclose(
    merged["actual_v1"],
    merged["actual_v2"]
):
    raise ValueError(
        "Actual demand differs between versions. "
        "Check preprocessing before comparing."
    )

print("Matched products:", merged["name"].nunique())
print("Matched product-days:", len(merged))
print("Start:", merged["date"].min().date())
print("End:", merged["date"].max().date())


def metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
        "WAPE (%)": (
            np.abs(actual - predicted).sum()
            / max(np.abs(actual).sum(), 1)
            * 100
        )
    }


results = []

for frequency, rule in [
    ("Daily", None),
    ("Weekly", "W-SUN"),
    ("Monthly", "MS")
]:
    if rule is None:
        data = merged.copy()
    
    else:
        # Group predictions into weekly or monthly periods
        data = merged.copy()

        data["period"] = (
            data["date"].dt.to_period("W-SUN").dt.start_time
            if frequency == "Weekly"
            else data["date"].dt.to_period("M").dt.start_time
        )

        data = (
            data.groupby(["name", "period"], as_index=False)
            .agg(
                actual_v1=("actual_v1", "sum"),
                predicted_v1=("predicted_v1", "sum"),
                predicted_v2=("predicted_v2", "sum"),
                days=("date", "size")
            )
        )

        # Keep complete weeks and months only
        expected = (
            7
            if frequency == "Weekly"
            else data["period"].dt.days_in_month
        )

        data = data[data["days"] == expected].copy()

    for version in ["v1", "v2"]:
        scores = metrics(
            data["actual_v1"],
            data[f"predicted_{version}"]
        )

        results.append({
            "Frequency": frequency,
            "Model": version.upper(),
            **scores
        })

result = pd.DataFrame(results)

print("\nFAIR MODEL COMPARISON")
print(result.round(4).to_string(index=False))

result.to_csv(
    "artifacts_demand_v2/version_comparison.csv",
    index=False
)

print("\nComparison saved successfully.")
