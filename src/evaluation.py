"""
evaluation.py
-------------
Evaluation metrics and visualisation utilities for comparing deep hedging
against Black-Scholes delta hedging.

Metrics
-------
  - Mean P&L
  - Std Dev of P&L
  - Value at Risk (VaR) at alpha %
  - Conditional Value at Risk / Expected Shortfall (CVaR) at alpha %

Plots
-----
  - P&L distribution histograms (Deep Hedger vs BS Delta Hedger)
  - Training loss curve
  - Greeks surface plots (Delta, Gamma, Theta vs Strike)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# Risk Metrics
# ──────────────────────────────────────────────────────────────────────────────

def compute_var(pnl: np.ndarray, alpha: float = 0.05) -> float:
    """Value at Risk: the alpha-quantile of the P&L distribution."""
    return float(np.sort(pnl)[int(np.floor(len(pnl) * alpha))])


def compute_cvar(pnl: np.ndarray, alpha: float = 0.05) -> float:
    """CVaR (Expected Shortfall): expected P&L in the worst-alpha tail."""
    sorted_pnl = np.sort(pnl)
    cutoff = max(1, int(np.floor(len(sorted_pnl) * alpha)))
    return float(np.mean(sorted_pnl[:cutoff]))


def metrics_table(
    pnl_dh_train: np.ndarray,
    pnl_bs_train: np.ndarray,
    pnl_dh_test:  np.ndarray,
    pnl_bs_test:  np.ndarray,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Compile a summary metrics DataFrame comparing Deep Hedger vs BS Hedger.

    Returns
    -------
    pd.DataFrame with multi-level columns (Train / Test) and rows for each metric.
    """
    def _row(pnl):
        return {
            "Mean P&L":   round(np.mean(pnl), 4),
            "Std Dev":    round(np.std(pnl),  4),
            f"VaR({alpha:.0%})":  round(compute_var(pnl, alpha), 4),
            f"CVaR({alpha:.0%})": round(compute_cvar(pnl, alpha), 4),
        }

    data = {
        ("Train", "Deep Hedger"):     _row(pnl_dh_train),
        ("Train", "BS Delta Hedger"): _row(pnl_bs_train),
        ("Test",  "Deep Hedger"):     _row(pnl_dh_test),
        ("Test",  "BS Delta Hedger"): _row(pnl_bs_test),
    }
    df = pd.DataFrame(data).T
    df.index = pd.MultiIndex.from_tuples(df.index)
    return df


def print_metrics(
    pnl_dh_train, pnl_bs_train,
    pnl_dh_test,  pnl_bs_test,
    alpha: float = 0.05,
) -> None:
    """Print formatted metrics table to stdout."""
    df = metrics_table(pnl_dh_train, pnl_bs_train, pnl_dh_test, pnl_bs_test, alpha)
    print(f"\n{'='*65}")
    print(f"  Hedging Performance Metrics  (alpha = {alpha:.0%})")
    print(f"{'='*65}")
    print(df.to_string())
    print(f"{'='*65}\n")


# ──────────────────────────────────────────────────────────────────────────────
# P&L Distribution Plots
# ──────────────────────────────────────────────────────────────────────────────

def plot_pnl_distributions(
    pnl_dh_train: np.ndarray,
    pnl_bs_train: np.ndarray,
    pnl_dh_test:  np.ndarray,
    pnl_bs_test:  np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """
    Four-panel histogram of P&L distributions for Deep Hedger vs BS.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=False, sharey=False)
    fig.suptitle(
        "P&L Distributions: Deep Hedger vs Black-Scholes Delta Hedger",
        fontsize=15, fontweight="bold",
    )

    panels = [
        (axes[0, 0], pnl_dh_train, "skyblue",    "Deep Hedger – Train Set"),
        (axes[0, 1], pnl_bs_train, "lightcoral",  "BS Delta Hedger – Train Set"),
        (axes[1, 0], pnl_dh_test,  "steelblue",   "Deep Hedger – Test Set"),
        (axes[1, 1], pnl_bs_test,  "firebrick",    "BS Delta Hedger – Test Set"),
    ]

    for ax, pnl, color, title in panels:
        sns.histplot(pnl, bins=50, kde=True, ax=ax, color=color, alpha=0.75)
        ax.axvline(np.mean(pnl), color="black",  lw=1.5, ls="--", label=f"Mean: {np.mean(pnl):.4f}")
        ax.axvline(compute_var(pnl),  color="red",    lw=1.2, ls=":",  label=f"VaR(5%): {compute_var(pnl):.4f}")
        ax.axvline(compute_cvar(pnl), color="purple", lw=1.2, ls="-.", label=f"CVaR(5%): {compute_cvar(pnl):.4f}")
        ax.set_title(title)
        ax.set_xlabel("P&L")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# Training Loss Curve
# ──────────────────────────────────────────────────────────────────────────────

def plot_training_loss(losses: list, save_path: Optional[str] = None) -> None:
    """Plot the CVaR loss over training epochs."""
    plt.figure(figsize=(10, 5))
    plt.plot(losses, color="steelblue", lw=1.8)
    plt.title("Deep Hedger Training – CVaR Loss per Epoch", fontsize=13)
    plt.xlabel("Epoch")
    plt.ylabel("CVaR Loss")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# Greeks Plots (from real market data snapshot)
# ──────────────────────────────────────────────────────────────────────────────

def plot_greeks(options_df: pd.DataFrame, save_path: Optional[str] = None) -> None:
    """
    Plot Delta, Gamma, and Theta vs Strike for CE/PE options at a snapshot.

    Parameters
    ----------
    options_df : pd.DataFrame
        Must have columns: strike, option_type, delta, gamma, theta.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("NIFTY Options Greeks (Snapshot at 11:00 AM – 5 Feb 2026)", fontsize=14)

    for ax, col, ylabel in zip(
        axes,
        ["delta", "gamma", "theta"],
        ["Delta", "Gamma", "Theta (per year)"],
    ):
        for otype, color, label in [("call", "steelblue", "CE"), ("put", "tomato", "PE")]:
            sub = options_df[options_df["option_type"] == otype].sort_values("strike")
            ax.plot(sub["strike"], sub[col], marker="o", ms=4, color=color, label=label, lw=1.5)
        ax.set_title(ylabel)
        ax.set_xlabel("Strike Price (₹)")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.4)
        ax.xaxis.set_tick_params(rotation=30)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# Volatility Smile / Skew
# ──────────────────────────────────────────────────────────────────────────────

def plot_vol_smile(options_df: pd.DataFrame, save_path: Optional[str] = None) -> None:
    """
    Plot Implied Volatility vs Strike (volatility smile / skew).

    Requires 'iv' column in options_df.
    """
    if "iv" not in options_df.columns:
        print("No 'iv' column found – skipping volatility smile plot.")
        return

    plt.figure(figsize=(10, 5))
    for otype, color, label in [("call", "steelblue", "CE"), ("put", "tomato", "PE")]:
        sub = options_df[options_df["option_type"] == otype].sort_values("strike")
        valid = sub.dropna(subset=["iv"])
        plt.plot(valid["strike"], valid["iv"], marker="o", ms=4, color=color, label=label, lw=1.5)

    plt.title("NIFTY Implied Volatility Smile (11:00 AM, 5 Feb 2026)")
    plt.xlabel("Strike Price (₹)")
    plt.ylabel("Implied Volatility")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()

# ──────────────────────────────────────────────────────────────────────────────
# P&L Path Analysis and Delta Tracking
# ──────────────────────────────────────────────────────────────────────────────

def plot_delta_distribution(
    bs_deltas: np.ndarray,
    dh_deltas: np.ndarray,
    save_path: Optional[str] = None
) -> None:
    """Plot the distribution of predicted deltas."""
    plt.figure(figsize=(10, 5))
    sns.histplot(bs_deltas.flatten(), color='red', alpha=0.5, label='Black-Scholes Delta', kde=True)
    sns.histplot(dh_deltas.numpy().flatten() if hasattr(dh_deltas, 'numpy') else np.array(dh_deltas).flatten(), color='blue', alpha=0.5, label='Deep Hedger Delta', kde=True)
    plt.title('Distribution of Predicted Deltas (Test Set)')
    plt.xlabel('Delta Value')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()

def plot_path_pnl_scatter(
    bs_pnl: np.ndarray,
    dh_pnl: np.ndarray,
    save_path: Optional[str] = None
) -> None:
    """Scatter plot of path-by-path P&L comparison."""
    plt.figure(figsize=(10, 6))
    plt.scatter(range(len(bs_pnl)), bs_pnl, color='red', alpha=0.4, label='Black-Scholes P&L', s=10)
    plt.scatter(range(len(dh_pnl)), dh_pnl, color='blue', alpha=0.6, label='Deep Hedger P&L', s=10)
    plt.axhline(y=0, color='black', linestyle='--', linewidth=1)
    plt.title('Path-by-Path P&L Comparison (Test Set)')
    plt.xlabel('Simulation Path Index')
    plt.ylabel('Total P&L')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()

def plot_pnl_tracking_error(
    s_path: np.ndarray,
    bs_deltas: np.ndarray,
    dh_deltas: np.ndarray,
    path_idx: int,
    save_path: Optional[str] = None
) -> None:
    """Plot tracking error over time for a single simulation path."""
    price_changes = s_path[1:] - s_path[:-1]
    bs_pnl = bs_deltas[:-1] * price_changes
    dh_pnl = np.squeeze(dh_deltas)[:-1] * price_changes

    bs_cum = np.cumsum(bs_pnl)
    dh_cum = np.cumsum(dh_pnl)

    pnl_diff = dh_cum - bs_cum

    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.set_xlabel('Time Step (Minutes)')
    ax1.set_ylabel('P&L Difference (DH - BS)', color='purple')
    ax1.plot(pnl_diff, label='Relative P&L (DH vs BS)', color='purple', linewidth=2)
    ax1.tick_params(axis='y', labelcolor='purple')
    ax1.axhline(y=0, color='black', linestyle='--', alpha=0.5)

    ax2 = ax1.twinx()
    ax2.set_ylabel('Underlying Price', color='orange')
    ax2.plot(s_path, label='Asset Price', color='orange', alpha=0.3)
    ax2.tick_params(axis='y', labelcolor='orange')

    plt.title(f'Path {path_idx}: Deep Hedger Performance Relative to Black-Scholes')
    fig.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()
