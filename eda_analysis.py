
import pandas as pd
import matplotlib.pyplot as plt
import os

# Create graphs folder if it does not exist
os.makedirs("graphs", exist_ok=True)

# Load cleaned dataset


df = pd.read_csv("dataset/cleaned_vehicle_dataset.csv")

# Keep USED vehicles only
df["Condition"] = df["Condition"].astype(str).str.strip().str.upper()
df = df[df["Condition"] == "USED"].copy()

# Convert required numerical columns
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["YOM"] = pd.to_numeric(df["YOM"], errors="coerce")
df["Engine (cc)"] = pd.to_numeric(df["Engine (cc)"], errors="coerce")

# Remove records without a valid target price
df = df.dropna(subset=["Price"])

print("USED VEHICLE EXPLORATORY DATA ANALYSIS")
print("-------------------------------------")
print("Total USED vehicles:", len(df))
print("Total columns:", len(df.columns))
print("Missing prices:", df["Price"].isnull().sum())

if df.empty:
    raise ValueError("No USED vehicle records found. Check the Condition column.")

# 1. Vehicle Price Distribution
plt.figure(figsize=(10, 6))
plt.hist(df["Price"], bins=30, edgecolor="black")
plt.title("USED Vehicle Price Distribution")
plt.xlabel("Vehicle Price (LKR Millions)")
plt.ylabel("Number of Vehicles")
plt.tight_layout()
plt.savefig("graphs/vehicle_price_distribution.png")
plt.close()

# 2. Manufacturing Year vs Vehicle Price
year_data = df.dropna(subset=["YOM"])

plt.figure(figsize=(10, 6))
plt.scatter(year_data["YOM"], year_data["Price"], alpha=0.5)
plt.title("Manufacturing Year vs USED Vehicle Price")
plt.xlabel("Year of Manufacture")
plt.ylabel("Vehicle Price (LKR Millions)")
plt.tight_layout()
plt.savefig("graphs/year_vs_price.png")
plt.close()

# 3. Engine Capacity vs Vehicle Price
engine_data = df.dropna(subset=["Engine (cc)"])

plt.figure(figsize=(10, 6))
plt.scatter(engine_data["Engine (cc)"], engine_data["Price"], alpha=0.5)
plt.title("Engine Capacity vs USED Vehicle Price")
plt.xlabel("Engine Capacity (cc)")
plt.ylabel("Vehicle Price (LKR Millions)")
plt.tight_layout()
plt.savefig("graphs/engine_vs_price.png")
plt.close()

# 4. Vehicle Price by Fuel Type
fuel_data = df.dropna(subset=["Fuel Type"])

plt.figure(figsize=(10, 6))
fuel_data.boxplot(column="Price", by="Fuel Type", rot=30)
plt.title("USED Vehicle Price by Fuel Type")
plt.suptitle("")
plt.xlabel("Fuel Type")
plt.ylabel("Vehicle Price (LKR Millions)")
plt.tight_layout()
plt.savefig("graphs/price_by_fuel_type.png")
plt.close()

# 5. Average Vehicle Price by Brand (Top 15)
brand_prices = (
    df.groupby("Brand")["Price"]
    .mean()
    .sort_values(ascending=False)
    .head(15)
)

plt.figure(figsize=(12, 7))
brand_prices.sort_values().plot(kind="barh")
plt.title("Top 15 Brands by Average USED Vehicle Price")
plt.xlabel("Average Vehicle Price (LKR Millions)")
plt.ylabel("Vehicle Brand")
plt.tight_layout()
plt.savefig("graphs/average_price_by_brand.png")
plt.close()

# 6. Number of Vehicles by Brand (Top 15)
brand_counts = df["Brand"].value_counts().head(15)

plt.figure(figsize=(12, 7))
brand_counts.sort_values().plot(kind="barh")
plt.title("Top 15 Brands by Number of USED Vehicles")
plt.xlabel("Number of Vehicles")
plt.ylabel("Vehicle Brand")
plt.tight_layout()
plt.savefig("graphs/vehicle_count_by_brand.png")
plt.close()

# 7. Vehicle Price by Gear Type
gear_data = df.dropna(subset=["Gear"])

plt.figure(figsize=(10, 6))
gear_data.boxplot(column="Price", by="Gear", rot=20)
plt.title("USED Vehicle Price by Gear Type")
plt.suptitle("")
plt.xlabel("Gear Type")
plt.ylabel("Vehicle Price (LKR Millions)")
plt.tight_layout()
plt.savefig("graphs/price_by_gear.png")
plt.close()

# 8. Vehicle Price by Leasing Status
leasing_data = df.dropna(subset=["Leasing"])

plt.figure(figsize=(10, 6))
leasing_data.boxplot(column="Price", by="Leasing", rot=20)
plt.title("USED Vehicle Price by Leasing Status")
plt.suptitle("")
plt.xlabel("Leasing Status")
plt.ylabel("Vehicle Price (LKR Millions)")
plt.tight_layout()
plt.savefig("graphs/price_by_leasing.png")
plt.close()

# 9. Average Vehicle Price by Town (Top 10)
town_prices = (
    df.groupby("Town")["Price"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(12, 7))
town_prices.sort_values().plot(kind="barh")
plt.title("Top 10 Towns by Average USED Vehicle Price")
plt.xlabel("Average Vehicle Price (LKR Millions)")
plt.ylabel("Town")
plt.tight_layout()
plt.savefig("graphs/average_price_by_town.png")
plt.close()

# Remove old graphs that are not suitable for the final USED-only analysis
outdated_graphs = [
    "graphs/mileage_vs_price.png",
    "graphs/price_by_condition.png"
]

for graph in outdated_graphs:
    if os.path.exists(graph):
        os.remove(graph)

print("\nUSED-only EDA completed successfully!")
print("Total USED vehicle records analysed:", len(df))
print("Nine EDA graphs saved in the graphs folder.")
