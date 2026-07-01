"""
data_loader.py
--------------
Loads and preprocesses real NIFTY options minute-price data from the two CSV files:
  - 20260204_option_minute_prices_non_expiry.csv  (non-expiry day)
  - 20260205_option_minute_prices_expiry.csv       (expiry day)

Parses option symbols, converts paisa prices to rupees, computes time-to-expiry,
and builds clean DataFrames ready for analysis and delta-hedging simulation.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────────────
# Symbol Parsing
# ──────────────────────────────────────────────────────────────────────────────

def parse_symbol(symbol: str):
    """
    Parse NSE option symbol into (strike_rupees, option_type).

    Symbol format example: NIFTY2621025700CE
      - Digits before CE/PE give strike in paisa (last 5 digits → × 100 = rupees).
    """
    option_type = None
    strike = None

    for suffix, otype in [("CE", "call"), ("PE", "put")]:
        if suffix in symbol:
            option_type = otype
            digits = "".join(filter(str.isdigit, symbol.split(suffix)[0]))
            if len(digits) >= 5:
                strike = float(digits[-5:]) * 100.0   # paisa × 100 = paise → rupees
            break

    return strike, option_type


# ──────────────────────────────────────────────────────────────────────────────
# Core Loader
# ──────────────────────────────────────────────────────────────────────────────

def load_options_data(filepath: str, expiration_datetime: str, r: float = 0.05) -> pd.DataFrame:
    """
    Load a single CSV of minute-level option prices and enrich it.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    expiration_datetime : str
        Expiry datetime string, e.g. '2026-02-05 15:30:00'.
    r : float
        Risk-free rate for Black-Scholes (default 5 %).

    Returns
    -------
    pd.DataFrame
        Enriched DataFrame with columns:
        observation_datetime, symbol, last_trade_price, strike, option_type,
        T (time to expiry in years), is_futures.
    """
    df = pd.read_csv(filepath)

    # Build observation datetime from date + minute_end columns
    df["observation_datetime"] = pd.to_datetime(
        df["date"].astype(str) + df["minute_end"].astype(str).str.zfill(6),
        format="%Y%m%d%H%M%S",
    )

    expiry = pd.to_datetime(expiration_datetime)
    df["T"] = (expiry - df["observation_datetime"]).dt.total_seconds() / (365.25 * 24 * 3600)

    # Flag futures rows
    df["is_futures"] = df["symbol"].str.contains("FUT")

    # Parse options
    parsed = df.loc[~df["is_futures"], "symbol"].apply(
        lambda s: pd.Series(parse_symbol(s), index=["strike", "option_type"])
    )
    df = df.join(parsed)
    df.loc[df["is_futures"], ["strike", "option_type"]] = [None, None]

    # Drop rows where option parsing failed
    option_mask = ~df["is_futures"]
    df = df[~option_mask | (option_mask & df["strike"].notna())].copy()
    df.reset_index(drop=True, inplace=True)

    return df


def get_futures_series(df: pd.DataFrame) -> pd.DataFrame:
    """Return the time-series of futures prices from a loaded DataFrame."""
    return (
        df[df["is_futures"]][["observation_datetime", "last_trade_price"]]
        .sort_values("observation_datetime")
        .reset_index(drop=True)
    )


def get_options_at_time(df: pd.DataFrame, minute_end: int) -> pd.DataFrame:
    """
    Filter option rows for a specific minute_end value (e.g. 110000 = 11:00 AM).
    """
    return df[(df["minute_end"] == minute_end) & (~df["is_futures"])].copy()


def get_option_timeseries(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Extract full minute-level time series for a specific option symbol.
    """
    return (
        df[df["symbol"] == symbol][["observation_datetime", "last_trade_price", "T"]]
        .sort_values("observation_datetime")
        .reset_index(drop=True)
    )


def build_hedging_timeseries(df: pd.DataFrame, option_symbol: str) -> pd.DataFrame:
    """
    Build a merged futures + option time-series for delta-hedging simulation.

    Returns
    -------
    pd.DataFrame with columns:
        observation_datetime, last_trade_price_fut, last_trade_price_opt, T
    """
    fut_df = get_futures_series(df).rename(columns={"last_trade_price": "last_trade_price_fut"})
    opt_df = get_option_timeseries(df, option_symbol).rename(
        columns={"last_trade_price": "last_trade_price_opt"}
    )

    merged = pd.merge(fut_df, opt_df, on="observation_datetime").sort_values(
        "observation_datetime"
    ).reset_index(drop=True)

    return merged


# ──────────────────────────────────────────────────────────────────────────────
# Quick data summary
# ──────────────────────────────────────────────────────────────────────────────

def summarise_dataset(df: pd.DataFrame) -> None:
    """Print a quick summary of the loaded dataset."""
    print(f"Total rows     : {len(df):,}")
    print(f"Futures rows   : {df['is_futures'].sum():,}")
    print(f"Option rows    : {(~df['is_futures']).sum():,}")
    print(f"Unique symbols : {df['symbol'].nunique()}")
    print(f"Time range     : {df['observation_datetime'].min()} → {df['observation_datetime'].max()}")
    if "option_type" in df.columns:
        vc = df.loc[~df["is_futures"], "option_type"].value_counts()
        for k, v in vc.items():
            print(f"  {k.capitalize()} options: {v:,}")
