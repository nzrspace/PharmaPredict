
import re
import pandas as pd

INPUT = "pharmacy_cleaned_v2.csv"
OUTPUT = "pharmacy_cleaned_v3.csv"
REPORT = "invalid_products_removed.csv"

df = pd.read_csv(INPUT)
original_count = len(df)

names = df["name"].fillna("").astype(str).str.strip()

# Products with these terms are outside our chosen
# drugs-and-medical-supplies scope.
COSMETIC_TERMS = [
    "eyebrow", "eyelash", "mascara", "eyeshadow",
    "lipstick", "lip gloss", "lip tint", "blusher",
    "blush", "foundation makeup", "concealer",
    "highlighter makeup", "brow gel", "brow pencil",
    "nail polish", "nail lacquer", "hair dye",
    "hair color", "hair colour", "perfume",
    "fragrance mist", "false lashes"
]

def removal_reason(name):
    name = str(name).strip()
    lower = name.lower()

    if not name or lower in {
        "nan", "none", "null", "unknown",
        "n/a", "na", "-", "--", "?"
    }:
        return "Missing or placeholder product name"

    # Examples: ........, --------, //////, %%%
    if not re.search(r"[a-zA-Z0-9]", name):
        return "Symbols or punctuation only"

    # Examples: 1234567, 000000
    if re.fullmatch(r"\d+", name):
        return "Numeric-only product name"

    # Examples: a, x, 1a
    if len(re.sub(r"[^a-zA-Z0-9]", "", name)) < 3:
        return "Insufficient meaningful characters"

    # Long repeated punctuation
    if re.fullmatch(r"[\W_]+", name):
        return "Invalid repeated punctuation"

    # Explicit cosmetic products
    for term in COSMETIC_TERMS:
        if re.search(
            r"(?<!\w)" + re.escape(term) + r"(?!\w)",
            lower
        ):
            return f"Cosmetic product: {term}"

    return None


df["removal_reason"] = names.apply(removal_reason)

removed = df[df["removal_reason"].notna()].copy()
cleaned = df[df["removal_reason"].isna()].copy()

# Preserve original training columns
cleaned = cleaned.drop(columns=["removal_reason"])

cleaned.to_csv(OUTPUT, index=False)
removed.to_csv(REPORT, index=False)

print(f"Original records: {original_count:,}")
print(f"Removed records: {len(removed):,}")
print(f"Remaining records: {len(cleaned):,}")
print(f"Remaining unique products: {cleaned['name'].nunique():,}")

print("\nRemoval reasons:")
print(removed["removal_reason"].value_counts())

print("\nSample removed products:")
print(
    removed[["name", "removal_reason"]]
    .drop_duplicates()
    .head(30)
    .to_string(index=False)
)

print("\nFiles saved:")
print(OUTPUT)
print(REPORT)
