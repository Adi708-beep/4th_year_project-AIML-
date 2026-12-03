
import pandas as pd
from pathlib import Path

# ----------------------------------
# 1. Define file paths
# ----------------------------------

# Current project directory: ENSO_Preprocessing
BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "data" / "enso_cleaned.csv"
OUTPUT_FILE = BASE_DIR / "data" / "enso_model_ready.csv"
REPORT_FILE = BASE_DIR / "data" / "training_missing_report.csv"


# ----------------------------------
# 2. Check and load cleaned dataset
# ----------------------------------

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

print("\nOriginal Dataset Shape:", df.shape)


# ----------------------------------
# 3. Select input features
# ----------------------------------

features = [
    "oni_anomaly_c",
    "roni_anomaly_c",
    "soi_3month"
]

# Keep date and time information
metadata = [
    "date",
    "year",
    "month"
]

selected_columns = metadata + features

# Check whether required columns exist
missing_columns = [
    col for col in selected_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing from dataset: {missing_columns}"
    )

df = df[selected_columns].copy()


# ----------------------------------
# 4. Check missing values
# ----------------------------------

print("\nMissing Values Before Treatment:")
print(df.isnull().sum())

# Save missing value report
missing_report = pd.DataFrame({
    "Column": df.columns,
    "Missing_Values": df.isnull().sum().values,
    "Missing_Percentage": (
        df.isnull().mean().values * 100
    ).round(2)
})

missing_report.to_csv(REPORT_FILE, index=False)

print("\nMissing value report saved:", REPORT_FILE)


# ----------------------------------
# 5. Remove rows with missing features
# ----------------------------------

before_rows = len(df)

df = df.dropna(subset=features)

after_rows = len(df)

removed_rows = before_rows - after_rows

print("\nRows Before Treatment:", before_rows)
print("Rows After Treatment:", after_rows)
print("Rows Removed:", removed_rows)


# ----------------------------------
# 6. Sort chronologically
# ----------------------------------

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)


# ----------------------------------
# 7. Verify missing values
# ----------------------------------

print("\nMissing Values After Treatment:")
print(df.isnull().sum())

if df[features].isnull().sum().sum() == 0:
    print("\nSUCCESS: All selected input features are complete!")
else:
    print("\nERROR: Missing values still exist!")


# ----------------------------------
# 8. Save model-ready dataset
# ----------------------------------

df.to_csv(OUTPUT_FILE, index=False)

print("\nFinal Dataset Shape:", df.shape)

print("\nModel-ready dataset saved successfully!")
print("File Location:", OUTPUT_FILE)
