

import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# 1. CREATE REQUIRED FOLDERS


os.makedirs("models", exist_ok=True)
os.makedirs("graphs", exist_ok=True)


# 2. LOAD CLEANED DATASET


df = pd.read_csv("dataset/cleaned_vehicle_dataset.csv")

# Keep USED vehicles only
df = df[
    df["Condition"].astype(str).str.upper().str.strip() == "USED"
].copy()

# Prepare features and target
X = df.drop(
    columns=["Price", "Condition", "Millage(KM)", "Date"]
)

y = df["Price"]

# Identify numerical and categorical columns
numerical = X.select_dtypes(include="number").columns
categorical = X.select_dtypes(exclude="number").columns


# 3. DATA PREPROCESSING


preprocessor = ColumnTransformer([
    (
        "num",
        SimpleImputer(strategy="median"),
        numerical
    ),
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]),
        categorical
    )
])


# 4. SPLIT DATASET


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 5. CREATE RANDOM FOREST MODEL


model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "regressor",
        RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
    )
])


# 6. TRAIN MODEL


model.fit(X_train, y_train)


# 7. MODEL EVALUATION


predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, predictions)

print("\nUSED VEHICLE MODEL RESULTS")
print("--------------------------")

print("Total USED vehicles:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("MAE:", round(mae, 3))
print("MSE:", round(mse, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 4))


# 8. ACTUAL VS PREDICTED PRICE GRAPH


actual_prices = np.array(y_test)
predicted_prices = np.array(predictions)

plt.figure(figsize=(10, 7))

plt.scatter(
    actual_prices,
    predicted_prices,
    alpha=0.5
)

# Perfect prediction reference line
minimum = min(
    actual_prices.min(),
    predicted_prices.min()
)

maximum = max(
    actual_prices.max(),
    predicted_prices.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Vehicle Price (LKR Millions)")
plt.ylabel("Predicted Vehicle Price (LKR Millions)")

plt.title("Actual vs Predicted Used Vehicle Prices")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "graphs/actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Actual vs Predicted graph saved successfully!")


# 9. RESIDUAL ERROR DISTRIBUTION GRAPH


residuals = actual_prices - predicted_prices

plt.figure(figsize=(10, 6))

plt.hist(
    residuals,
    bins=30,
    edgecolor="black"
)

plt.axvline(
    x=0,
    linestyle="--",
    label="Zero Error"
)

plt.xlabel("Prediction Error (LKR Millions)")
plt.ylabel("Number of Vehicles")

plt.title("Residual Error Distribution - Random Forest")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "graphs/residual_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Residual distribution graph saved successfully!")


# 10. SAVE TRAINED MODEL


joblib.dump(
    model,
    "models/used_vehicle_price_model.pkl"
)

print("\nUSED vehicle model saved successfully!")

print("\nAll model evaluation graphs saved in graphs folder.")

print("\nProcess completed successfully!")
