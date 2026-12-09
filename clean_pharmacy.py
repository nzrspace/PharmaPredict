
import pandas as pd

# Load original dataset
df = pd.read_csv("pharmacy.csv")
print("Original records:", len(df))

# Remove exact duplicates
df = df.drop_duplicates()

# Fill missing dosage forms
df["dosage_form"] = df["dosage_form"].fillna("Unknown")

# Remove unused columns
df = df.drop(
    columns=["barcode", "Sheet", "Sales_pack"],
    errors="ignore"
)

# Save cleaned dataset
df.to_csv("pharmacy_cleaned.csv", index=False)

print("Cleaned records:", len(df))
print("Cleaned dataset saved successfully!")
