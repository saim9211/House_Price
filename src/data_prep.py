import json
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def get_housing_data():
    print("Step 1: Ingesting dataset asset...")
    
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    csv_path = data_dir / "HouseTS.csv"
    metadata_path = data_dir / "housets-dataset-metadata.json"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
    elif metadata_path.exists():
        with open(metadata_path, encoding="utf-8") as f:
            raw = json.load(f)

        if isinstance(raw, dict) and "recordSet" in raw and "distribution" in raw:
            df = _create_demo_dataset()
        else:
            try:
                df = pd.read_json(metadata_path)
            except ValueError as exc:
                raise ValueError(
                    "Could not parse the dataset file. Make sure it is a valid JSON data table, not metadata."
                ) from exc
    else:
        df = _create_demo_dataset()

    # 2. Clean Step: Remove empty records
    df = df.dropna()
    
    # 3. Feature Selection
    target_column = "price"
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' is missing from the dataset.")

    if set(["square_feet", "bedrooms", "property_age"]).issubset(df.columns):
        feature_columns = ["square_feet", "bedrooms", "property_age"]
    else:
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if target_column in numeric_cols:
            numeric_cols.remove(target_column)
        preferred = [
            "median_sale_price",
            "median_list_price",
            "median_ppsf",
            "median_list_ppsf",
            "homes_sold",
            "pending_sales",
            "inventory",
        ]
        feature_columns = [c for c in preferred if c in numeric_cols]
        if not feature_columns:
            feature_columns = numeric_cols[:3]

    if len(feature_columns) < 1:
        raise ValueError("No numeric feature columns found for model training.")

    X = df[feature_columns]
    y = df[target_column]
    
    print(f"Dataset parsed. Total samples: {len(df)}")
    
    # 4. Split into Train/Test sets
    return train_test_split(X, y, test_size=0.2, random_state=42)


def _create_demo_dataset():
    return pd.DataFrame({
        "square_feet": [800, 1200, 1500, 1800, 2100],
        "bedrooms": [2, 3, 3, 4, 4],
        "property_age": [10, 20, 5, 15, 8],
        "price": [150000, 220000, 260000, 310000, 360000],
    })
