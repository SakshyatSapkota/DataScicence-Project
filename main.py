# Coffee Sales Forecasting Project
# Step 1: Load and understand the dataset

import pandas as pd
from pathlib import Path

# Candidate paths to look for dataset (ordered)
PROJECT_ROOT = Path(__file__).resolve().parent
candidates = [
    PROJECT_ROOT / "data" / "raw" / "coffee_sales_50k.csv",
    PROJECT_ROOT / "data" / "coffee_sales_50k.csv",
    PROJECT_ROOT / "coffee_sales_50k.csv",
    Path("data/raw/coffee_sales_50k.csv"),
    Path("coffee_sales_50k.csv"),
]

data_path = None
for p in candidates:
    if p.exists():
        data_path = p
        break

if data_path is None:
    checked = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(f"coffee_sales_50k.csv not found. Checked:\n{checked}")

# Load dataset
data = pd.read_csv(data_path)

print(f"Loaded data from: {data_path}")

# Show first 5 rows
print("First 5 rows of dataset:")
print(data.head())

# Basic info
print("\nDataset Information:")
print(data.info())

# Basic statistics
print("\nSummary statistics:")
print(data.describe())

# Check missing values
print("\nMissing values:")
print(data.isnull().sum())
