"""
delta_hedging.py
----------------
Implements two delta-hedging strategies on real NIFTY options data:

  1. Fixed-Volatility Delta Hedging  – uses a constant sigma (e.g. 0.60).
  2. Implied-Volatility Delta Hedging – recalculates IV from market prices at
     every minute and uses the live BS delta.

Both strategies simulate the hedger's P&L using the formula from Buehler et al.
(Deep Hedging, 2019):

    PL_T = -Z(S) + Σ δ_ti * (S_{ti+1} - S_ti)

No transaction costs are applied (C_T = 0).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import List, Optional

from black_scholes import black_scholes, implied_volatility


# ──────────────────────────────────────────────────────────────────────────────
# Result container
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class HedgingResult:
    strategy_name: str
    total_pnl: float
    option_payoff: float
    cumulative_trading_pnl: float
    delta_history: List[float]
    asset_price_history: List[float]
    timestamps: List
    iv_history: Optional[List[float]] = field(default=None)

    def summary(self) -> str:
        lines = [
            f"\n{'='*55}",
            f"  {self.strategy_name}",
            f"{'='*55}",
            f"  Final Underlying Price (S_T)   : {self.asset_price_history[-1]:.2f}",
            f"  Option Payoff at Expiry (-Z_T)  : {-self.option_payoff:.2f}",
            f"  Cumulative Trading P&L          : {self.cumulative_trading_pnl:.2f}",
            f"  Total P&L (PL_T)               : {self.total_pnl:.2f}",
            f"{'='*55}",
        ]
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _option_payoff(S_T: float, K: float, option_type: str) -> float:
    if option_type == "call":
        return max(0.0, S_T - K)
    elif option_type == "put":
        return max(0.0, K - S_T)
    raise ValueError("option_type must be 'call' or 'put'")


# ──────────────────────────────────────────────────────────────────────────────
# Strategy 1 – Fixed-Volatility Delta Hedging
# ──────────────────────────────────────────────────────────────────────────────

def fixed_vol_delta_hedge(
    time_series: pd.DataFrame,
    K: float,
    r: float,
    sigma: float,
    option_type: str,
) -> HedgingResult:
    """
    Delta-hedge using a constant volatility (sigma) for BS delta calculation.

    Parameters
    ----------
    time_series : pd.DataFrame
        Merged futures+option series from data_loader.build_hedging_timeseries().
        Must have columns: observation_datetime, last_trade_price_fut, T.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    sigma : float
        Fixed volatility to use.
    option_type : str
        'call' or 'put'.

    Returns
    -------
    HedgingResult
    """
    cumulative_pnl = 0.0
    delta_history, price_history, timestamps = [], [], []

    ts = time_series.reset_index(drop=True)

    for i in range(len(ts) - 1):
        S_ti = ts["last_trade_price_fut"].iloc[i]
        T_ti = ts["T"].iloc[i]

        _, delta, _, _ = black_scholes(S_ti, K, T_ti, r, sigma, option_type)

        delta_history.append(delta)
        price_history.append(S_ti)
        timestamps.append(ts["observation_datetime"].iloc[i])

        S_ti1 = ts["last_trade_price_fut"].iloc[i + 1]
        cumulative_pnl += delta * (S_ti1 - S_ti)

    S_T = ts["last_trade_price_fut"].iloc[-1]
    price_history.append(S_T)
    timestamps.append(ts["observation_datetime"].iloc[-1])

    payoff = _option_payoff(S_T, K, option_type)
    total_pnl = -payoff + cumulative_pnl

    return HedgingResult(
        strategy_name=f"Fixed-Vol Delta Hedge (σ={sigma})",
        total_pnl=total_pnl,
        option_payoff=payoff,
        cumulative_trading_pnl=cumulative_pnl,
        delta_history=delta_history,
        asset_price_history=price_history,
        timestamps=timestamps,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Strategy 2 – Implied-Volatility Delta Hedging
# ──────────────────────────────────────────────────────────────────────────────

def iv_delta_hedge(
    time_series: pd.DataFrame,
    K: float,
    r: float,
    option_type: str,
    default_sigma: float = 0.6,
) -> HedgingResult:
    """
    Delta-hedge recalculating implied volatility at every minute from market prices.

    Parameters
    ----------
    time_series : pd.DataFrame
        Must have columns: observation_datetime, last_trade_price_fut,
        last_trade_price_opt, T.
    K : float
        Strike price.
    r : float
        Risk-free rate.
    option_type : str
        'call' or 'put'.
    default_sigma : float
        Fallback volatility when IV cannot be computed (e.g. at expiry).

    Returns
    -------
    HedgingResult
    """
    cumulative_pnl = 0.0
    delta_history, price_history, iv_history, timestamps = [], [], [], []

    ts = time_series.reset_index(drop=True)
    prev_iv = default_sigma

    for i in range(len(ts) - 1):
        S_ti = ts["last_trade_price_fut"].iloc[i]
        opt_price_ti = ts["last_trade_price_opt"].iloc[i]
        T_ti = ts["T"].iloc[i]

        # Compute IV; fall back to previous value if it fails
        iv = implied_volatility(opt_price_ti, S_ti, K, T_ti, r, option_type)
        if np.isnan(iv) or iv <= 0:
            iv = prev_iv
        prev_iv = iv

        _, delta, _, _ = black_scholes(S_ti, K, T_ti, r, iv, option_type)

        delta_history.append(delta)
        price_history.append(S_ti)
        iv_history.append(iv)
        timestamps.append(ts["observation_datetime"].iloc[i])

        S_ti1 = ts["last_trade_price_fut"].iloc[i + 1]
        cumulative_pnl += delta * (S_ti1 - S_ti)

    S_T = ts["last_trade_price_fut"].iloc[-1]
    price_history.append(S_T)
    timestamps.append(ts["observation_datetime"].iloc[-1])

    payoff = _option_payoff(S_T, K, option_type)
    total_pnl = -payoff + cumulative_pnl

    return HedgingResult(
        strategy_name="IV-Based Delta Hedge",
        total_pnl=total_pnl,
        option_payoff=payoff,
        cumulative_trading_pnl=cumulative_pnl,
        delta_history=delta_history,
        asset_price_history=price_history,
        timestamps=timestamps,
        iv_history=iv_history,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_hedge_result(result: HedgingResult, save_path: Optional[str] = None) -> None:
    """Plot delta, IV (if available), and underlying price for a hedging result."""
    n_plots = 3 if result.iv_history else 2
    fig, axes = plt.subplots(n_plots, 1, figsize=(14, 4 * n_plots), sharex=True)
    fig.suptitle(result.strategy_name, fontsize=14)

    timestamps = result.timestamps[:-1]

    axes[0].plot(timestamps, result.delta_history, color="steelblue", lw=1.5)
    axes[0].set_ylabel("Delta")
    axes[0].set_title("Delta Hedge Position Over Time")
    axes[0].grid(True, alpha=0.4)

    ax_price = axes[1]
    if result.iv_history:
        axes[1].plot(timestamps, result.iv_history, color="seagreen", lw=1.5)
        axes[1].set_ylabel("Implied Volatility")
        axes[1].set_title("Implied Volatility Over Time")
        axes[1].grid(True, alpha=0.4)
        ax_price = axes[2]

    ax_price.plot(result.timestamps, result.asset_price_history, color="darkorange", lw=1.5)
    ax_price.set_ylabel("Price (₹)")
    ax_price.set_title("Underlying Asset Price")
    ax_price.set_xlabel("Time")
    ax_price.grid(True, alpha=0.4)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()
