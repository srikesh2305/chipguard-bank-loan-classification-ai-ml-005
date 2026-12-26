"""Shared preprocessing for CHIPGUARD training and the Flask app."""
import pandas as pd

FEATURE_COLUMNS = [
    "Age", "Experience", "Income", "Family", "CCAvg", "Education",
    "Mortgage", "Securities_Account", "CD_Account", "Online", "CreditCard",
    "Income_to_CC_ratio", "Income_to_Mortgage_ratio", "Exp_to_Age_ratio",
]
TARGET = "Personal_Loan"


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Accept both 'Personal Loan' and 'Personal_Loan' style headers."""
    df = df.copy()
    df.columns = [str(c).strip().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={"ZIP_Code": "ZIPCode"})
    return df


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer the three ratio features required by the brief."""
    df = df.copy()
    df["Income_to_CC_ratio"] = df["Income"] / (df["CCAvg"] + 1)
    df["Income_to_Mortgage_ratio"] = df["Income"] / (df["Mortgage"] + 1)
    df["Exp_to_Age_ratio"] = df["Experience"] / (df["Age"] + 1)
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise headers, add ratios, drop ID/ZIPCode, return model features."""
    df = add_ratio_features(normalise_columns(df))
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
