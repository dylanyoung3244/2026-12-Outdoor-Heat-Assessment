"""
Heat Assessment ETL and EDA Pipeline.

This module processes raw HOBO MX2302A BLE downloads, cleans the data,
and performs Exploratory Data Analysis (EDA), including mandatory Proxy
Variable Detection using Mutual Information (MI) and Variance Inflation Factor (VIF).
"""

import os
import glob
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from typing import List
from sklearn.feature_selection import mutual_info_regression
from statsmodels.stats.outliers_influence import variance_inflation_factor


def extract_hobo_data(raw_data_dir: str) -> pd.DataFrame:
    """Extracts and merges all HOBO CSV files from the raw data directory.

    Args:
        raw_data_dir: The root directory containing subfolders of raw CSV downloads.

    Returns:
        A concatenated pandas DataFrame containing all sensor data.
    """
    all_files: List[str] = glob.glob(os.path.join(raw_data_dir, "**", "*.csv"), recursive=True)
    df_list: List[pd.DataFrame] = []

    for file in all_files:
        try:
            # HOBO files often have metadata in the first row. Adjust skiprows if necessary.
            temp_df: pd.DataFrame = pd.read_csv(file, skiprows=1)
            
            # Extract metadata from filename (Format: YYYYMMDD_LocationName_SerialNumber.csv)
            base_name: str = os.path.basename(file).replace(".csv", "")
            parts: List[str] = base_name.split("_")
            
            if len(parts) >= 3:
                temp_df["Download_Date"] = parts[0]
                temp_df["Location_Name"] = parts[1]
                temp_df["Serial_Number"] = parts[2]
            else:
                temp_df["Source_File"] = base_name

            df_list.append(temp_df)
        except Exception as e:
            print(f"Error processing {file}: {e}")

    if not df_list:
        return pd.DataFrame()

    merged_df: pd.DataFrame = pd.concat(df_list, ignore_index=True)
    return merged_df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes column names and handles missing values.

    Args:
        df: The raw merged DataFrame.

    Returns:
        A cleaned pandas DataFrame ready for analysis.
    """
    # Standardizing common HOBO column names
    col_mapping = {
        df.columns[0]: "Row_ID",
        df.columns[1]: "Timestamp",
        df.columns[2]: "Temperature_F",
        df.columns[3]: "RH_Percent"
    }
    df = df.rename(columns=col_mapping)
    
    # Enforce data types
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["Temperature_F"] = pd.to_numeric(df["Temperature_F"], errors="coerce")
    df["RH_Percent"] = pd.to_numeric(df["RH_Percent"], errors="coerce")
    
    df = df.dropna(subset=["Timestamp", "Temperature_F"])
    return df


def calculate_vif(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    """Calculates the Variance Inflation Factor for a set of features.

    Args:
        df: The DataFrame containing the features.
        features: A list of column names to evaluate.

    Returns:
        A DataFrame containing the VIF scores.
    """
    vif_data: pd.DataFrame = pd.DataFrame()
    vif_data["Feature"] = features
    
    # Drop NaNs and extract the feature matrix
    x_matrix: np.ndarray = df[features].dropna().values
    
    vif_data["VIF"] = [variance_inflation_factor(x_matrix, i) for i in range(len(features))]
    return vif_data


def proxy_variable_detection(df: pd.DataFrame, target_col: str, feature_cols: List[str]) -> None:
    """Explicitly performs Proxy Variable Detection using Mutual Information and VIF.
    
    Visualizes if neutral features are highly dependent on target/protected attributes.

    Args:
        df: The analytical DataFrame.
        target_col: The target variable (e.g., protected class or geographical proxy).
        feature_cols: The neutral features to evaluate.
    """
    print("--- PROXY VARIABLE DETECTION ---")
    
    # 1. Variance Inflation Factor (Collinearity)
    print("\nCalculating Variance Inflation Factor (VIF)...")
    vif_results: pd.DataFrame = calculate_vif(df, feature_cols)
    print(vif_results)
    
    # 2. Mutual Information
    print(f"\nCalculating Mutual Information against target: {target_col}...")
    
    # Prepare data
    df_clean: pd.DataFrame = df.dropna(subset=[target_col] + feature_cols).copy()
    
    # If the target is categorical (like Location_Name), factorize it for MI
    if df_clean[target_col].dtype == 'object':
        df_clean[target_col] = pd.factorize(df_clean[target_col])[0]
        
    x_data: pd.DataFrame = df_clean[feature_cols]
    y_data: pd.Series = df_clean[target_col]
    
    mi_scores: np.ndarray = mutual_info_regression(x_data, y_data, discrete_features=False, random_state=42)
    mi_series: pd.Series = pd.Series(mi_scores, index=feature_cols).sort_values(ascending=False)
    
    # Visualization
    plt.figure(figsize=(10, 6))
    sns.barplot(x=mi_series.values, y=mi_series.index, palette="viridis")
    plt.title(f"Mutual Information Scores (Proxy Detection against {target_col})", fontsize=14)
    plt.xlabel("Mutual Information Score", fontsize=12)
    plt.ylabel("Neutral Features", fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


def main() -> None:
    """Main execution function."""
    raw_dir: str = "../01_Raw_Data/"
    processed_dir: str = "../02_Processed_Data/"
    
    print("Starting data ingestion...")
    raw_df: pd.DataFrame = extract_hobo_data(raw_dir)
    
    if raw_df.empty:
        print("No raw data found. Pipeline terminated.")
        return
        
    print("Cleaning data...")
    clean_df: pd.DataFrame = clean_data(raw_df)
    
    # Save processed data for downstream BI tools
    os.makedirs(processed_dir, exist_ok=True)
    output_path: str = os.path.join(processed_dir, "master_heat_data.csv")
    clean_df.to_csv(output_path, index=False)
    print(f"Processed data saved to {output_path}")
    
    # Run Proxy Variable Detection
    # Using 'Location_Name' as the target to determine if localized geographies 
    # are acting as proxies for specific temperature/humidity bounds.
    if "Location_Name" in clean_df.columns:
        feature_columns: List[str] = ["Temperature_F", "RH_Percent"]
        proxy_variable_detection(clean_df, "Location_Name", feature_columns)


if __name__ == "__main__":
    main()