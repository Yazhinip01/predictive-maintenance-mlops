import pandas as pd

RAW_PATH = "predictive_maintenance_project/data/engine_data.csv"

# Load the raw dataset
df = pd.read_csv(RAW_PATH)

# Validate that the expected columns are present before registering it
expected_columns = [
    "Engine rpm",
    "Lub oil pressure",
    "Fuel pressure",
    "Coolant pressure",
    "lub oil temp",
    "Coolant temp",
    "Engine Condition"
]

missing = [column for column in expected_columns if column not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing expected columns: {missing}")

# Display registration summary
print("Dataset registered successfully.")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print("Columns:", list(df.columns))

# Display missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# Display duplicate records
print("\nNumber of duplicate records:")
print(df.duplicated().sum())

# Display target distribution
print("\nEngine Condition distribution:")
print(df["Engine Condition"].value_counts().sort_index())
