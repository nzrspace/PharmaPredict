
import pandas as pd

DATA = "pharmacy_cleaned_v3.csv"

TRAIN_END = pd.Timestamp("2024-09-18")
VALID_END = pd.Timestamp("2024-10-18")
TEST_END = pd.Timestamp("2024-12-31")

INVALID_NAMES = {
    "c%2-a",
    "xxxxxxxxx",
    "xxxxxxxxxxx"
}

df = pd.read_csv(DATA, low_memory=False)

df["addeddate"] = pd.to_datetime(
    df["addeddate"],
    format="%m/%d/%Y",
    errors="coerce"
)

df["Sales_Sheet"] = pd.to_numeric(
    df["Sales_Sheet"],
    errors="coerce"
)

df = df.dropna(
    subset=["name", "addeddate", "Sales_Sheet"]
).copy()

df["name"] = df["name"].astype(str).str.strip()

df = df[
    (df["Sales_Sheet"] >= 0)
    & (~df["name"].str.lower().isin(INVALID_NAMES))
    & (df["addeddate"].between("2024-01-01", TEST_END))
].copy()

train = df[df["addeddate"] <= TRAIN_END]

validation = df[
    df["addeddate"].between(
        TRAIN_END + pd.Timedelta(days=1),
        VALID_END
    )
]

test = df[
    df["addeddate"].between(
        VALID_END + pd.Timedelta(days=1),
        TEST_END
    )
]

# Determine supported products from training data only
sales_days = train.groupby("name")["addeddate"].nunique()

supported = set(
    sales_days[sales_days >= 20].index
)

print("\nCHRONOLOGICAL SPLIT CHECK")
print("Supported products:", len(supported))

for label, part in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:
    selected = part[part["name"].isin(supported)]

    print(f"\n{label}")
    print("Start:", part["addeddate"].min().date())
    print("End:", part["addeddate"].max().date())
    print("Transaction rows:", len(part))
    print("Supported-product rows:", len(selected))
    print("Units sold:", selected["Sales_Sheet"].sum())

print("\nSplit check complete.")
