
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_vehicle_dataset.csv")

# Separate input features and target
X = df.drop(columns=["Price", "Millage(KM)", "Date"])
y = df["Price"]

# Display dataset information
print("MODEL DATA PREPARATION")
print("----------------------")

print("Input features shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget column: Price")
print("Model data preparation completed.")
