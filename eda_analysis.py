
import pandas as pd
import matplotlib.pyplot as plt

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_vehicle_dataset.csv")


# GRAPH 1 - Vehicle Price Distribution
plt.figure(figsize=(8, 5))
plt.hist(df["Price"], bins=30, edgecolor="black")
plt.title("Vehicle Price Distribution")
plt.xlabel("Vehicle Price")
plt.ylabel("Number of Vehicles")
plt.tight_layout()
plt.savefig("graphs/vehicle_price_distribution.png")
plt.close()


# GRAPH 2 - Manufacturing Year vs Vehicle Price
plt.figure(figsize=(8, 5))
plt.scatter(df["YOM"], df["Price"], alpha=0.5)
plt.title("Manufacturing Year vs Vehicle Price")
plt.xlabel("Year of Manufacture")
plt.ylabel("Vehicle Price")
plt.tight_layout()
plt.savefig("graphs/year_vs_price.png")
plt.close()


# GRAPH 3 - Mileage vs Vehicle Price
plt.figure(figsize=(8, 5))
plt.scatter(df["Millage(KM)"], df["Price"], alpha=0.5)
plt.title("Vehicle Mileage vs Vehicle Price")
plt.xlabel("Mileage (KM)")
plt.ylabel("Vehicle Price")
plt.tight_layout()
plt.savefig("graphs/mileage_vs_price.png")
plt.close()


# GRAPH 4 - Engine Capacity vs Vehicle Price
plt.figure(figsize=(8, 5))
plt.scatter(df["Engine (cc)"], df["Price"], alpha=0.5)
plt.title("Engine Capacity vs Vehicle Price")
plt.xlabel("Engine Capacity (cc)")
plt.ylabel("Vehicle Price")
plt.tight_layout()
plt.savefig("graphs/engine_vs_price.png")
plt.close()


# GRAPH 5 - Vehicle Price by Fuel Type
df.boxplot(column="Price", by="Fuel Type", figsize=(8, 5))
plt.title("Vehicle Price by Fuel Type")
plt.suptitle("")
plt.xlabel("Fuel Type")
plt.ylabel("Vehicle Price")
plt.tight_layout()
plt.savefig("graphs/price_by_fuel_type.png")
plt.close()


# GRAPH 6 - Average Vehicle Price by Brand
brand_prices = df.groupby("Brand")["Price"].mean()
brand_prices = brand_prices.sort_values(ascending=False)

plt.figure(figsize=(12, 6))
brand_prices.plot(kind="bar")
plt.title("Average Vehicle Price by Brand")
plt.xlabel("Vehicle Brand")
plt.ylabel("Average Price")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig("graphs/average_price_by_brand.png")
plt.close()


# GRAPH 7 - Number of Vehicles by Brand
brand_counts = df["Brand"].value_counts()

plt.figure(figsize=(12, 6))
brand_counts.plot(kind="bar")
plt.title("Number of Vehicles by Brand")
plt.xlabel("Vehicle Brand")
plt.ylabel("Number of Vehicles")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig("graphs/vehicle_count_by_brand.png")
plt.close()


# GRAPH 8 - Vehicle Price by Condition
df.boxplot(column="Price", by="Condition", figsize=(8, 5))
plt.title("Vehicle Price by Condition")
plt.suptitle("")
plt.xlabel("Vehicle Condition")
plt.ylabel("Vehicle Price")
plt.tight_layout()
plt.savefig("graphs/price_by_condition.png")
plt.close()


# GRAPH 9 - Vehicle Price by Gear Type
df.boxplot(column="Price", by="Gear", figsize=(8, 5))
plt.title("Vehicle Price by Gear Type")
plt.suptitle("")
plt.xlabel("Gear Type")
plt.ylabel("Vehicle Price")
plt.tight_layout()
plt.savefig("graphs/price_by_gear.png")
plt.close()


# GRAPH 10 - Vehicle Price by Leasing Status
df.boxplot(column="Price", by="Leasing", figsize=(8, 5))
plt.title("Vehicle Price by Leasing Status")
plt.suptitle("")
plt.xlabel("Leasing Status")
plt.ylabel("Vehicle Price")
plt.tight_layout()
plt.savefig("graphs/price_by_leasing.png")
plt.close()


# GRAPH 11 - Top 10 Towns by Average Vehicle Price
town_prices = df.groupby("Town")["Price"].mean()
town_prices = town_prices.sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 5))
town_prices.plot(kind="bar")
plt.title("Top 10 Towns by Average Vehicle Price")
plt.xlabel("Town")
plt.ylabel("Average Vehicle Price")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/average_price_by_town.png")
plt.close()


print("===================================")
print(" ALL 11 EDA GRAPHS CREATED")
print("===================================")
print("All graphs saved in the graphs folder.")
