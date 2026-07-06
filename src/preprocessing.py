"""
Data Preprocessing Module.

This module handles data loading, cleaning (handling missing and duplicate values),
feature selection, and feature scaling using StandardScaler.
"""

from typing import Tuple, List
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_raw_data(file_path: str) -> pd.DataFrame:
    """
    Load raw CSV data from the specified path.

    Args:
        file_path: Path to the CSV file.

    Returns:
        pd.DataFrame containing the raw data.
    """
    return pd.read_csv(file_path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset by checking for and handling missing values and duplicate rows.

    Args:
        df: Input DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    df_clean = df.copy()

    # Check for missing values
    missing_count = df_clean.isnull().sum().sum()
    if missing_count > 0:
        # In a real-world scenario, we might impute or drop.
        # Since Mall Customers typically has no missing values, we'll drop them just in case.
        df_clean = df_clean.dropna()
        print(f"[Preprocessing] Warning: Dropped {missing_count} missing values.")
    else:
        print("[Preprocessing] Success: No missing values detected.")

    # Check for duplicates
    duplicate_count = df_clean.duplicated().sum()
    if duplicate_count > 0:
        df_clean = df_clean.drop_duplicates()
        print(f"[Preprocessing] Warning: Dropped {duplicate_count} duplicate rows.")
    else:
        print("[Preprocessing] Success: No duplicate rows detected.")

    return df_clean


def select_features(df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    """
    Select the target features for clustering.

    Args:
        df: Input cleaned DataFrame.
        feature_names: List of column names to select.

    Returns:
        DataFrame containing only the selected columns.
    """
    # Verify columns exist
    for col in feature_names:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in dataset. Available: {list(df.columns)}")
    return df[feature_names]


def scale_features(X: pd.DataFrame) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Scale the features using StandardScaler (zero mean, unit variance).

    Args:
        X: DataFrame of raw features.

    Returns:
        A tuple of:
            - DataFrame of scaled features (maintaining column names and index)
            - Fitted StandardScaler instance for inverse transforms
    """
    scaler = StandardScaler()
    X_scaled_array = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled_array, columns=X.columns, index=X.index)
    return X_scaled, scaler
