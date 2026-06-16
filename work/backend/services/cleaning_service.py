"""
cleaning_service.py
All data-cleaning operations requested for the Data Preview > Data Cleaning tab.
Each function takes a DataFrame and returns (new_df, message).
"""

import numpy as np
import pandas as pd


def fill_missing_mean(df, columns=None):
    cols = columns or df.select_dtypes(include=["number"]).columns.tolist()
    n = 0
    for c in cols:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            n += int(df[c].isnull().sum())
            df[c] = df[c].fillna(df[c].mean())
    return df, f"Filled {n} missing numeric values with the column mean."


def fill_missing_median(df, columns=None):
    cols = columns or df.select_dtypes(include=["number"]).columns.tolist()
    n = 0
    for c in cols:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            n += int(df[c].isnull().sum())
            df[c] = df[c].fillna(df[c].median())
    return df, f"Filled {n} missing numeric values with the column median."


def fill_missing_mode(df, columns=None):
    cols = columns or df.columns.tolist()
    n = 0
    for c in cols:
        if c in df.columns and df[c].isnull().any():
            mode = df[c].mode()
            if not mode.empty:
                n += int(df[c].isnull().sum())
                df[c] = df[c].fillna(mode.iloc[0])
    return df, f"Filled {n} missing values with the column mode."


def drop_missing(df, columns=None):
    before = len(df)
    df = df.dropna(subset=columns) if columns else df.dropna()
    return df, f"Dropped {before - len(df)} rows containing missing values."


def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, f"Removed {before - len(df)} duplicate rows."


def remove_outliers(df, columns=None):
    """IQR method across selected (or all) numeric columns."""
    cols = columns or df.select_dtypes(include=["number"]).columns.tolist()
    before = len(df)
    mask = pd.Series(True, index=df.index)
    for c in cols:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            mask &= df[c].between(lo, hi) | df[c].isnull()
    df = df[mask].reset_index(drop=True)
    return df, f"Removed {before - len(df)} outlier rows (IQR method)."


def fill_missing(df, columns=None, method="mean"):
    """Targeted missing-value fill: apply mean / median / mode to the given
    columns (or all eligible columns when none are specified). Powers the
    interactive Missing-Value cleaning panel."""
    if method == "mean":
        return fill_missing_mean(df, columns)
    if method == "median":
        return fill_missing_median(df, columns)
    if method == "mode":
        return fill_missing_mode(df, columns)
    return df, f"Unknown fill method '{method}'."


def remove_outliers_zscore(df, columns=None, threshold=3.0):
    """Z-Score method: drop rows whose value in any selected numeric column
    lies more than `threshold` standard deviations from the column mean."""
    cols = columns or df.select_dtypes(include=["number"]).columns.tolist()
    before = len(df)
    mask = pd.Series(True, index=df.index)
    for c in cols:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            mean, std = df[c].mean(), df[c].std()
            if std and std > 0:
                z = (df[c] - mean) / std
                mask &= (z.abs() <= threshold) | df[c].isnull()
    df = df[mask].reset_index(drop=True)
    return df, f"Removed {before - len(df)} outlier rows (Z-Score, |z| > {threshold})."


def remove_outliers_iqr(df, columns=None):
    """IQR outlier removal limited to the selected columns (interactive panel)."""
    return remove_outliers(df, columns)


def convert_dtype(df, column, target_type):
    if column not in df.columns:
        return df, f"Column '{column}' not found."
    try:
        if target_type == "int":
            df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")
        elif target_type == "float":
            df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
        elif target_type == "string":
            df[column] = df[column].astype(str)
        elif target_type == "category":
            df[column] = df[column].astype("category")
        elif target_type == "datetime":
            df[column] = pd.to_datetime(df[column], errors="coerce")
        else:
            return df, f"Unknown target type '{target_type}'."
        return df, f"Converted '{column}' to {target_type}."
    except Exception as e:
        return df, f"Conversion failed: {e}"


OPERATIONS = {
    "fill_mean": fill_missing_mean,
    "fill_median": fill_missing_median,
    "fill_mode": fill_missing_mode,
    "drop_missing": drop_missing,
    "remove_duplicates": remove_duplicates,
    "remove_outliers": remove_outliers,
}
