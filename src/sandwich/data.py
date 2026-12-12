from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def load_sales() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "WEEKLY_SALES_10STORES.csv")
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    return df


def load_weather() -> pd.DataFrame:
    df = pd.read_csv(RAW_DIR / "WEEKLY_WEATHER.csv")
    # Day-first, unlike the sales file.
    df["Weather_Date"] = pd.to_datetime(df["Weather_Date"], format="%d/%m/%Y")
    return df


def load_stores() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "AppWichStoreAttributes.csv", thousands=",")


def load_county_crime() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "county_crime.csv")


def load_county_demographics() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "county_demographic.csv")


def load_county_employment() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "county_employment.csv", thousands=",")
