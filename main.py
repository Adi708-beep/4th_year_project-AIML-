
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("data/enso_monthly_merged_full_season_names.csv")

# Display first five rows
print("FIRST FIVE ROWS:")
print(df.head())

# Display dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# Display column information
print("\nDATASET INFORMATION:")
df.info()


#----------------------------------------------------------------- Checking Missing Values---------------------------------------------


# Count missing values in each column
missing_values = df.isnull().sum()

print("\nMISSING VALUES:")
print(missing_values)

# Calculate missing percentage
missing_percentage = (df.isnull().sum() / len(df)) * 100

print("\nMISSING PERCENTAGE:")
print(missing_percentage.round(2))

# Create a missing values report
missing_report = pd.DataFrame({
    "Missing_Count": missing_values,
    "Missing_Percentage": missing_percentage.round(2)
})

# Save report
missing_report.to_csv("data/missing_values_report.csv")

print("\nMissing values report saved!")


#---------------------------------------------------Visualize missing values------------------------------------------------------

# Visualize missing values
plt.figure(figsize=(12, 6))

sns.heatmap(
    df.isnull(),
    cbar=False,
    cmap="viridis"
)

plt.title("Missing Values Heatmap")
plt.xlabel("Columns")
plt.ylabel("Rows")

plt.tight_layout()
plt.show()


# -----------------------------------------------------investigate missing values before filling them---------------------------------------------




# Find rows containing missing values

missing_rows = df[df.isnull().any(axis=1)]

print("\nROWS CONTAINING MISSING VALUES:")
print(missing_rows[[
    "year",
    "month",
    "oni_anomaly_c",
    "soi_3month",
    "heat_content_180w_100w_anomaly_c",
    "nino34_weekly_mean_c"
]])

# Save the missing rows
missing_rows.to_csv(
    "data/rows_with_missing_values.csv",
    index=False
)



# ------------------ check and remove the duplicate records------------------------



# Check duplicate year-month combinations

duplicates = df.duplicated(
    subset=["year", "month"]
)

print("\nDUPLICATE RECORDS:")
print(duplicates.sum())

# Remove duplicates
df = df.drop_duplicates(
    subset=["year", "month"],
    keep="first"
)

print("\nShape after removing duplicates:")
print(df.shape)


#------------------------- correct data types and clean text-----------------------


# Convert numerical columns into numeric data types

numeric_columns = [
    "year",
    "month",
    "oni_anomaly_c",
    "roni_anomaly_c",
    "soi_3month",
    "heat_content_180w_100w_anomaly_c",
    "nino34_weekly_mean_c",
    "nino34_weekly_weeks_in_mean"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# Clean categorical columns

categorical_columns = [
    "month_name",
    "season_centered_on_month",
    "oni_event_classification",
    "roni_event_classification"
]

for column in categorical_columns:
    df[column] = df[column].str.strip()


print("\nUPDATED DATA TYPES:")
print(df.dtypes)


#---------- chck invalid values ----------------------------------


# Check invalid year and month values

invalid_year = df[df["year"] <= 0]

invalid_month = df[
    (df["month"] < 1) |
    (df["month"] > 12)
]

print("\nINVALID YEARS:")
print(invalid_year)

print("\nINVALID MONTHS:")
print(invalid_month)


# Check negative weeks in mean

invalid_weeks = df[
    df["nino34_weekly_weeks_in_mean"] < 0
]

print("\nINVALID WEEK VALUES:")
print(invalid_weeks)


#------------------------ check outliers----------------------------------


# Select numerical columns for outlier detection

outlier_columns = [
    "oni_anomaly_c",
    "roni_anomaly_c",
    "soi_3month",
    "heat_content_180w_100w_anomaly_c",
    "nino34_weekly_mean_c"
]

outlier_results = []

for column in outlier_columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    outlier_results.append({
        "Column": column,
        "Lower_Limit": lower_limit,
        "Upper_Limit": upper_limit,
        "Outlier_Count": len(outliers)
    })

    print("\nColumn:", column)
    print("Lower limit:", lower_limit)
    print("Upper limit:", upper_limit)
    print("Outlier count:", len(outliers))


# Save outlier report

outlier_report = pd.DataFrame(outlier_results)

outlier_report.to_csv(
    "data/outlier_report.csv",
    index=False
)

print("\nOutlier report saved!")


#---------------------------------- check outliers----------------------------------------


# Select numerical columns for outlier detection

outlier_columns = [
    "oni_anomaly_c",
    "roni_anomaly_c",
    "soi_3month",
    "heat_content_180w_100w_anomaly_c",
    "nino34_weekly_mean_c"
]

outlier_results = []

for column in outlier_columns:

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    outlier_results.append({
        "Column": column,
        "Lower_Limit": lower_limit,
        "Upper_Limit": upper_limit,
        "Outlier_Count": len(outliers)
    })

    print("\nColumn:", column)
    print("Lower limit:", lower_limit)
    print("Upper limit:", upper_limit)
    print("Outlier count:", len(outliers))


# Save outlier report

outlier_report = pd.DataFrame(outlier_results)

outlier_report.to_csv(
    "data/outlier_report.csv",
    index=False
)

print("\nOutlier report saved!")

# ---- creating a proper data column ----------------------------------



# Create date column

df["date"] = pd.to_datetime(
    df[["year", "month"]].assign(day=1)
)

# Sort dataset chronologically

df = df.sort_values(
    by="date"
).reset_index(drop=True)

print("\nDATE COLUMN CREATED:")
print(df[["year", "month", "date"]].head(10))


#------------------- save the cleaned dataset---------------------


# Save cleaned dataset

df.to_csv(
    "data/enso_cleaned.csv",
    index=False
)

print("\n================================")
print("DATA PREPROCESSING COMPLETED")
print("================================")

print("Final dataset shape:", df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nCleaned dataset saved successfully!")
