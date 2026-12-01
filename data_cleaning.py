
import pandas as pd

# ==========================================
# VEHICLE PRICE PREDICTION SYSTEM
# DATA CLEANING AND ANALYSIS
# ==========================================

print("===================================")
print(" VEHICLE PRICE PREDICTION SYSTEM")
print("===================================")

# ==========================================
# 1. LOAD DATASET
# ==========================================

file_path = "dataset/car_price_dataset.csv"

df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")

print("\nTotal records:", len(df))
print("Total columns:", len(df.columns))

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 vehicle records:")
print(df.head())

print("\nDataset information:")
df.info()

# ==========================================
# 2. MISSING VALUES AND DUPLICATES
# ==========================================

print("\n===================================")
print(" INITIAL DATASET QUALITY CHECK")
print("===================================")

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

# ==========================================
# 3. UNIQUE BRANDS AND MODELS
# ==========================================

print("\n===================================")
print(" UNIQUE VEHICLE BRANDS")
print("===================================")

print("Total unique brands:", df["Brand"].nunique())

for brand in sorted(df["Brand"].dropna().unique()):
    print(brand)

print("\n===================================")
print(" UNIQUE VEHICLE MODELS")
print("===================================")

print("Total unique models:", df["Model"].nunique())

print("\nFirst 100 vehicle models:")

for model in sorted(df["Model"].dropna().unique())[:100]:
    print(model)

# ==========================================
# 4. IDENTIFY INVALID MODEL ENTRIES
# ==========================================

print("\n===================================")
print(" SUSPICIOUS VEHICLE MODEL ENTRIES")
print("===================================")

invalid_models = ["#NAME?", "-123", "0"]

for model in invalid_models:

    suspicious = df[
        df["Model"].astype(str).str.strip() == model
    ]

    if not suspicious.empty:

        print("\nModel:", model)
        print("Number of records:", len(suspicious))

        print(
            suspicious[
                ["Brand", "Model", "YOM", "Engine (cc)", "Price"]
            ].to_string(index=False)
        )

# ==========================================
# 5. REMOVE INVALID MODEL RECORDS
# ==========================================

cleaned_df = df[
    ~df["Model"].astype(str).str.strip().isin(invalid_models)
].copy()

print("\n===================================")
print(" AFTER REMOVING INVALID MODEL RECORDS")
print("===================================")

print("Original records:", len(df))
print("Remaining records:", len(cleaned_df))
print("Records removed:", len(df) - len(cleaned_df))

print("\nRemaining invalid model entries:")

print(
    cleaned_df[
        cleaned_df["Model"].astype(str).str.strip().isin(invalid_models)
    ]
)

# ==========================================
# 6. MANUFACTURING YEAR ANALYSIS
# ==========================================

print("\n===================================")
print(" VEHICLE MANUFACTURING YEAR ANALYSIS")
print("===================================")

print("\nOldest manufacturing year:")
print(cleaned_df["YOM"].min())

print("\nNewest manufacturing year:")
print(cleaned_df["YOM"].max())

print("\nManufacturing year statistics:")
print(cleaned_df["YOM"].describe())

print("\nVehicles by manufacturing year:")
print(cleaned_df["YOM"].value_counts().sort_index())

# ==========================================
# 7. ENGINE CAPACITY ANALYSIS
# ==========================================

print("\n===================================")
print(" ENGINE CAPACITY ANALYSIS")
print("===================================")

print("\nEngine capacity statistics:")
print(cleaned_df["Engine (cc)"].describe())

print("\nSmallest engine capacity:")
print(cleaned_df["Engine (cc)"].min(), "cc")

print("\nLargest engine capacity:")
print(cleaned_df["Engine (cc)"].max(), "cc")

print("\nDifferent engine capacities:")
print(cleaned_df["Engine (cc)"].nunique())

print("\nMost common engine capacities:")
print(cleaned_df["Engine (cc)"].value_counts().head(20))

# ==========================================
# 8. UNUSUAL ENGINE CAPACITY RECORDS
# ==========================================

print("\n===================================")
print(" UNUSUAL ENGINE CAPACITY RECORDS")
print("===================================")

small_engines = cleaned_df[
    cleaned_df["Engine (cc)"] < 600
]

print("\nVehicles below 600 cc:")

if not small_engines.empty:

    print(
        small_engines[
            ["Brand", "Model", "YOM", "Engine (cc)", "Fuel Type", "Price"]
        ].to_string(index=False)
    )

else:
    print("No records found.")

large_engines = cleaned_df[
    cleaned_df["Engine (cc)"] > 3000
]

print("\nVehicles above 3000 cc:")

if not large_engines.empty:

    print(
        large_engines[
            ["Brand", "Model", "YOM", "Engine (cc)", "Fuel Type", "Price"]
        ].to_string(index=False)
    )

else:
    print("No records found.")

print("\nNumber below 600 cc:", len(small_engines))
print("Number above 3000 cc:", len(large_engines))

# ==========================================
# 9. VEHICLE MILEAGE ANALYSIS
# ==========================================

print("\n===================================")
print(" VEHICLE MILEAGE ANALYSIS")
print("===================================")

print("\nMileage statistics:")
print(cleaned_df["Millage(KM)"].describe())

print("\nLowest mileage:")
print(cleaned_df["Millage(KM)"].min(), "KM")

print("\nHighest mileage:")
print(cleaned_df["Millage(KM)"].max(), "KM")

print("\nDifferent mileage values:")
print(cleaned_df["Millage(KM)"].nunique())

print("\nMost common mileage values:")
print(cleaned_df["Millage(KM)"].value_counts().head(20))

# ==========================================
# 10. UNUSUAL MILEAGE RECORDS
# ==========================================

print("\n===================================")
print(" UNUSUAL VEHICLE MILEAGE RECORDS")
print("===================================")

low_mileage = cleaned_df[
    cleaned_df["Millage(KM)"] < 30000
]

print("\nVehicles below 30,000 KM:")

if not low_mileage.empty:

    print(
        low_mileage[
            ["Brand", "Model", "YOM", "Millage(KM)", "Price"]
        ].to_string(index=False)
    )

else:
    print("No records found.")

high_mileage = cleaned_df[
    cleaned_df["Millage(KM)"] > 500000
]

print("\nVehicles above 500,000 KM:")

if not high_mileage.empty:

    print(
        high_mileage[
            ["Brand", "Model", "YOM", "Millage(KM)", "Price"]
        ].to_string(index=False)
    )

else:
    print("No records found.")

print("\nNumber below 30,000 KM:", len(low_mileage))
print("Number above 500,000 KM:", len(high_mileage))

# ==========================================
# 11. VEHICLE PRICE ANALYSIS
# ==========================================

print("\n===================================")
print(" VEHICLE PRICE ANALYSIS")
print("===================================")

print("\nVehicle price statistics:")
print(cleaned_df["Price"].describe())

print("\nLowest vehicle price:")
print(cleaned_df["Price"].min())

print("\nHighest vehicle price:")
print(cleaned_df["Price"].max())

print("\nAverage vehicle price:")
print(cleaned_df["Price"].mean())

print("\nMedian vehicle price:")
print(cleaned_df["Price"].median())

print("\nDifferent vehicle prices:")
print(cleaned_df["Price"].nunique())

print("\n10 lowest vehicle prices:")

print(
    cleaned_df.nsmallest(10, "Price")[
        ["Brand", "Model", "YOM", "Price"]
    ].to_string(index=False)
)

print("\n10 highest vehicle prices:")

print(
    cleaned_df.nlargest(10, "Price")[
        ["Brand", "Model", "YOM", "Price"]
    ].to_string(index=False)
)

# ==========================================
# 12. CATEGORICAL DATA ANALYSIS
# ==========================================

print("\n===================================")
print(" CATEGORICAL DATA ANALYSIS")
print("===================================")

categorical_columns = [
    "Brand",
    "Gear",
    "Fuel Type",
    "Town",
    "Leasing",
    "Condition",
    "AIR CONDITION",
    "POWER STEERING",
    "POWER MIRROR",
    "POWER WINDOW"
]

for column in categorical_columns:

    print("\nUnique values in", column + ":")
    print(cleaned_df[column].nunique())

    print("\nValue counts for", column + ":")

    print(cleaned_df[column].value_counts().head(20))

    print("-----------------------------------")

# ==========================================
# 13. FUEL TYPE CLASSIFICATION INVESTIGATION
# ==========================================

print("\n===================================")
print(" FUEL TYPE CLASSIFICATION INVESTIGATION")
print("===================================")

print("\nVehicle counts by fuel type:")
print(cleaned_df["Fuel Type"].value_counts())

# Select vehicles currently labelled Electric

electric_vehicles = cleaned_df[
    cleaned_df["Fuel Type"].astype(str).str.strip().str.lower()
    == "electric"
].copy()

print("\nTotal vehicles currently classified as Electric:")
print(len(electric_vehicles))

# Group vehicles by brand and model

electric_summary = (
    electric_vehicles
    .groupby(["Brand", "Model"])
    .size()
    .reset_index(name="Number of Records")
    .sort_values(by="Number of Records", ascending=False)
)

print("\nElectric-category vehicles grouped by model:")
print(electric_summary.to_string(index=False))

# ==========================================
# 14. CLASSIFY ELECTRIC-CATEGORY RECORDS
# FOR MANUAL REVIEW
# ==========================================

print("\n===================================")
print(" FUEL TYPE MANUAL REVIEW GROUPS")
print("===================================")

# These labels are investigation suggestions only.
# They do NOT change the original Fuel Type values.

def review_fuel_type(row):

    brand = str(row["Brand"]).strip().upper()
    model = str(row["Model"]).strip().upper()

    # Nissan Leaf models are electric.
    if brand == "NISSAN" and "LEAF" in model:
        return "Likely Electric - Verify"

    # Other known electric model candidates.
    if (
        (brand == "TESLA" and "MODEL 3" in model)
        or (brand == "BYD" and "SEAL" in model)
        or (brand == "MG" and "4 TROPHY" in model)
        or (brand == "CITROEN" and "E-C4" in model)
        or (brand == "AUDI" and model == "Q4")
    ):
        return "Likely Electric - Verify"

    # Hybrid model candidates.
    if (
        (brand == "TOYOTA" and "AQUA" in model)
        or (brand == "HONDA" and "INSIGHT" in model)
        or (brand == "HONDA" and "FIT GP5" in model)
        or (brand == "SUZUKI" and "WAGON R FZ SAFETY" in model)
    ):
        return "Likely Hybrid - Verify"

    # Hyundai Zip Plus is likely petrol, but verify the record.
    if brand == "HYUNDAI" and "ZIP PLUS" in model:
        return "Likely Petrol - Verify"

    # All other cases need manual checking.
    return "Needs Manual Verification"


electric_vehicles["Review Category"] = electric_vehicles.apply(
    review_fuel_type,
    axis=1
)

print("\nReview category counts:")
print(electric_vehicles["Review Category"].value_counts())

# Display likely electric vehicles

likely_electric = electric_vehicles[
    electric_vehicles["Review Category"] == "Likely Electric - Verify"
]

print("\nLIKELY ELECTRIC VEHICLES - VERIFY:")

print(
    likely_electric[
        ["Brand", "Model", "YOM", "Engine (cc)", "Price"]
    ].to_string(index=False)
)

# Display likely hybrid vehicles

likely_hybrid = electric_vehicles[
    electric_vehicles["Review Category"] == "Likely Hybrid - Verify"
]

print("\nLIKELY HYBRID VEHICLES - VERIFY:")

print(
    likely_hybrid[
        ["Brand", "Model", "YOM", "Engine (cc)", "Price"]
    ].to_string(index=False)
)

# Display likely petrol vehicles

likely_petrol = electric_vehicles[
    electric_vehicles["Review Category"] == "Likely Petrol - Verify"
]

print("\nLIKELY PETROL VEHICLES - VERIFY:")

print(
    likely_petrol[
        ["Brand", "Model", "YOM", "Engine (cc)", "Price"]
    ].to_string(index=False)
)

# Display records needing manual verification

needs_verification = electric_vehicles[
    electric_vehicles["Review Category"] == "Needs Manual Verification"
]

print("\nVEHICLES NEEDING MANUAL VERIFICATION:")

print(
    needs_verification[
        ["Brand", "Model", "YOM", "Engine (cc)", "Price"]
    ].to_string(index=False)
)

# ==========================================
# 15. IMPORTANT DATA PRESERVATION CHECK
# ==========================================

print("\n===================================")
print(" DATA PRESERVATION CHECK")
print("===================================")

print("\nOriginal fuel type values:")
print(df["Fuel Type"].value_counts())

print("\nFuel type values after cleaning:")
print(cleaned_df["Fuel Type"].value_counts())

print("\nMissing engine capacity values:")
print(cleaned_df["Engine (cc)"].isnull().sum())

print("\nImportant:")
print("No fuel type classifications were automatically changed.")
print("No engine capacity values were automatically removed.")

# ==========================================
# 16. FINAL DATASET SUMMARY
# ==========================================

print("\n===================================")
print(" FINAL DATASET SUMMARY")
print("===================================")

print("\nOriginal dataset records:")
print(len(df))

print("\nFinal cleaned dataset records:")
print(len(cleaned_df))

print("\nTotal columns:")
print(len(cleaned_df.columns))

print("\nMissing values:")
print(cleaned_df.isnull().sum())

print("\nDuplicate records:")
print(cleaned_df.duplicated().sum())

print("\nFinal first 5 records:")
print(cleaned_df.head())

print("\n===================================")
print(" DATA CLEANING AND ANALYSIS COMPLETED")
print("===================================")
