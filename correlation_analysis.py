
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# LOAD CLEANED DATASET
df = pd.read_csv("dataset/cleaned_vehicle_dataset.csv")


# ANALYSIS 1 - CORRELATION ANALYSIS

print("\n1. VEHICLE PRICE CORRELATION ANALYSIS")

correlation = df[
    ["YOM", "Engine (cc)", "Millage(KM)", "Price"]
].corr()

print(correlation)

print("\nCorrelation with Price:")
print(correlation["Price"].sort_values(ascending=False))


# CORRELATION HEATMAP

print("\nGenerating correlation heatmap...")

os.makedirs("graphs", exist_ok=True)

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    vmin=-1,
    vmax=1,
    square=True
)

plt.title("Vehicle Price Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    "graphs/vehicle_price_correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Correlation heatmap saved successfully!")


# ANALYSIS 2 - YOM AND MILEAGE INVESTIGATION

print("\n2. YOM AND MILEAGE INVESTIGATION")

print("\nFirst 20 records:")
print(df[["YOM", "Millage(KM)"]].head(20))

print("\nYOM statistics:")
print(df["YOM"].describe())

print("\nMileage statistics:")
print(df["Millage(KM)"].describe())

print("\nUnique mileage values:")
print(df["Millage(KM)"].nunique())

print("\nYOM and Mileage correlation:")
print(df["YOM"].corr(df["Millage(KM)"]))


# ANALYSIS 3 - MILEAGE FORMULA INVESTIGATION

print("\n3. MILEAGE FORMULA INVESTIGATION")

expected = (2025 - df["YOM"]) * 11000

difference = df["Millage(KM)"] - expected

print("\nMatching records:", (difference == 0).sum())
print("Non-matching records:", (difference != 0).sum())

print("\nFirst 10 actual and expected values:")

print(pd.DataFrame({
    "YOM": df["YOM"],
    "Actual Mileage": df["Millage(KM)"],
    "Expected Mileage": expected
}).head(10))


print("\n===================================")
print("ALL 3 ANALYSES COMPLETED")
print("===================================")
