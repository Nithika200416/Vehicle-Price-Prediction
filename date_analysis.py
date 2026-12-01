
import pandas as pd

# Load the original dataset
df = pd.read_csv("dataset/car_price_dataset.csv")

print("===================================")
print(" VEHICLE DATASET - DATE ANALYSIS")
print("===================================")

# Display original date format
print("\nOriginal date data type:")
print(df["Date"].dtype)

# Convert dates using the identified MM/DD/YYYY format
converted_dates = pd.to_datetime(
    df["Date"].astype(str).str.strip(),
    format="%m/%d/%Y",
    errors="coerce"
)

# Conversion results
print("\nSuccessfully converted dates:")
print(converted_dates.notnull().sum())

print("\nUnconverted dates:")
print(converted_dates.isnull().sum())

# Display earliest and latest dates
print("\nEarliest date:")
print(converted_dates.min())

print("\nLatest date:")
print(converted_dates.max())

# Display date range
print("\nDate range:")
print(
    (converted_dates.max() - converted_dates.min()).days,
    "days"
)

# Display most common dates
print("\nMost common dates:")
print(converted_dates.value_counts().head(15))

# Display any invalid dates
print("\nInvalid date records:")
invalid_dates = df.loc[
    converted_dates.isnull(), "Date"
]

print(invalid_dates.head(20).to_string(index=False))

print("\nDate analysis completed.")
