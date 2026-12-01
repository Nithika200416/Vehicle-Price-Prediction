
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/car_price_dataset.csv")

# Remove invalid model records
df = df[~df["Model"].isin(["#NAME?", "-123", "0"])]

# Convert Date column
df["Date"] = pd.to_datetime(
    df["Date"], format="%m/%d/%Y"
)

# Save cleaned dataset
df.to_csv("dataset/cleaned_vehicle_dataset.csv", index=False)

print("Dataset cleaning completed!")
print("Remaining records:", len(df))
print("Total columns:", len(df.columns))
print("Missing values:", df.isnull().sum().sum())
print("Duplicate records:", df.duplicated().sum())
print("Cleaned dataset saved successfully!")
