"""
main.py
-------
Full pipeline runner for the Deep Hedging vs Black-Scholes Delta Hedging project.

Usage
-----
    python main.py

Steps
-----
1.  Load real NIFTY minute-level option data (non-expiry day + expiry day).
2.  Compute Black-Scholes Greeks and Implied Volatility snapshot at 11 AM.
3.  Run IV-based delta-hedging simulation on the expiry-day data.
4.  Generate GBM synthetic price paths calibrated to real market parameters.
5.  Calculate BS deltas for each synthetic path (training features).
6.  Train a deep hedger (MLP, CVaR loss) on the synthetic paths.
7.  Evaluate and compare Deep Hedger vs BS Delta Hedger on train/test splits.
8.  Save all results plots to results/.
"""

import os
import sys
import numpy as np
import pandas as pd

# Ensure src/ is on the path when running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from black_scholes   import black_scholes, implied_volatility
from data_loader     import load_options_data, build_hedging_timeseries, get_options_at_time, summarise_dataset
from delta_hedging   import iv_delta_hedge, fixed_vol_delta_hedge, plot_hedge_result
from deep_hedger     import (
    generate_gbm_paths,
    DeepHedger,

    calculate_pnl,
    train_deep_hedger,
    predict_deltas,
)
from evaluation      import (
    print_metrics,
    plot_pnl_distributions,
    plot_training_loss,
    plot_greeks,
    plot_vol_smile,
    compute_var,
    compute_cvar,
    plot_delta_distribution,
    plot_path_pnl_scatter,
    plot_pnl_tracking_error,
)

import tensorflow as tf
from sklearn.model_selection import train_test_split

os.makedirs("results", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

NON_EXPIRY_CSV = "data/20260204_option_minute_prices_non_expiry.csv"
EXPIRY_CSV     = "data/20260205_option_minute_prices_expiry.csv"
EXPIRY_DT      = "2026-02-05 15:30:00"

RISK_FREE_RATE = 0.05          # 5 %
FIXED_SIGMA    = 0.60          # historical vol estimate
SNAPSHOT_TIME  = 110000        # 11:00 AM (minute_end format)

TARGET_SYMBOL  = "NIFTY2621025700CE"  # ATM call on expiry day
TARGET_STRIKE  = 25700.0 * 100        # 2570000 paisa = ₹25,700
TARGET_OTYPE   = "call"

NUM_GBM_PATHS  = 1000
EPOCHS         = 100
BATCH_SIZE     = 32
ALPHA          = 0.05          # CVaR confidence level


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load and Explore Data
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("  STEP 1 – Load Real Market Data")
print("="*60)

df_expiry = load_options_data(EXPIRY_CSV, EXPIRY_DT, r=RISK_FREE_RATE)
summarise_dataset(df_expiry)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Black-Scholes Greeks Snapshot (11 AM, expiry day)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("  STEP 2 – Greeks Snapshot at 11:00 AM")
print("="*60)

snap = get_options_at_time(df_expiry, SNAPSHOT_TIME).copy()

# Futures price at 11 AM
fut_snap = df_expiry[(df_expiry["minute_end"] == SNAPSHOT_TIME) & df_expiry["is_futures"]]
if not fut_snap.empty:
    S_snap = fut_snap["last_trade_price"].iloc[0]
    print(f"  Futures price at 11 AM: ₹{S_snap:,.2f}")
else:
    S_snap = df_expiry[df_expiry["is_futures"]]["last_trade_price"].iloc[0]
    print(f"  Futures price fallback : ₹{S_snap:,.2f}")

rows = []
for _, row in snap.iterrows():
    K_opt = row["strike"]
    T_opt = row["T"]
    mkt_price = row["last_trade_price"]

    price, delta, gamma, theta = black_scholes(S_snap, K_opt, T_opt, RISK_FREE_RATE, FIXED_SIGMA, row["option_type"])
    iv = implied_volatility(mkt_price, S_snap, K_opt, T_opt, RISK_FREE_RATE, row["option_type"])

    rows.append({
        "symbol":      row["symbol"],
        "strike":      K_opt,
        "option_type": row["option_type"],
        "market_price": mkt_price,
        "bs_price":    price,
        "delta":       delta,
        "gamma":       gamma,
        "theta":       theta,
        "iv":          iv,
    })

greeks_df = pd.DataFrame(rows)
print(greeks_df[["symbol","strike","option_type","market_price","delta","gamma","theta","iv"]].to_string(index=False))

plot_greeks(greeks_df, save_path="results/greeks_snapshot.png")
plot_vol_smile(greeks_df, save_path="results/vol_smile.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Delta Hedging Simulation on Real Data (Expiry Day)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("  STEP 3 – Delta Hedging Simulation (Real Data, Expiry Day)")
print("="*60)

ts = build_hedging_timeseries(df_expiry, TARGET_SYMBOL)
n_pts = len(ts)
print(f"  {n_pts} minute-bars loaded for {TARGET_SYMBOL}")
print(f"  From: {ts['observation_datetime'].iloc[0]}  →  {ts['observation_datetime'].iloc[-1]}")

iv_result = iv_delta_hedge(ts, TARGET_STRIKE, RISK_FREE_RATE, TARGET_OTYPE)
print(iv_result.summary())
plot_hedge_result(iv_result, save_path="results/iv_hedge_simulation.png")

fv_result = fixed_vol_delta_hedge(ts, TARGET_STRIKE, RISK_FREE_RATE, FIXED_SIGMA, TARGET_OTYPE)
print(fv_result.summary())
plot_hedge_result(fv_result, save_path="results/fixed_vol_hedge_simulation.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Generate GBM Synthetic Price Paths
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("  STEP 4 – GBM Synthetic Path Generation")
print("="*60)

S0       = ts["last_trade_price_fut"].iloc[0]
num_steps = len(ts) - 1
total_secs = (ts["observation_datetime"].iloc[-1] - ts["observation_datetime"].iloc[0]).total_seconds()
T_total  = total_secs / (365.25 * 24 * 3600)
dt       = T_total / num_steps

synthetic_paths = generate_gbm_paths(S0, RISK_FREE_RATE, FIXED_SIGMA, dt, num_steps, NUM_GBM_PATHS, seed=42)
print(f"  Generated {NUM_GBM_PATHS} GBM paths  |  S0={S0:.2f}  σ={FIXED_SIGMA}  dt={dt:.6f} yr")
print(f"  Path shape: {synthetic_paths.shape}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Calculate BS Deltas for Synthetic Paths
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("  STEP 5 – Black-Scholes Deltas for Synthetic Paths")
print("="*60)

all_bs_deltas = np.zeros_like(synthetic_paths)

for path_idx, s_path in enumerate(synthetic_paths):
    for t in range(num_steps + 1):
        T_rem = max(0.0, T_total - t * dt)
        _, delta, _, _ = black_scholes(s_path[t], TARGET_STRIKE, T_rem, RISK_FREE_RATE, FIXED_SIGMA, TARGET_OTYPE)
        all_bs_deltas[path_idx, t] = delta

print(f"  Computed BS deltas for all {NUM_GBM_PATHS} paths.")

# Train / Test split
S_train, S_test, dlt_train, dlt_test = train_test_split(
    synthetic_paths, all_bs_deltas, test_size=0.20, random_state=42
)
print(f"  Train: {len(S_train)} paths  |  Test: {len(S_test)} paths")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Train Deep Hedger
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("  STEP 6 – Train Deep Hedger (CVaR Loss)")
print("="*60)

model = DeepHedger(num_units=64, strike=TARGET_STRIKE)
# model.summary() - removed due to subclassing

print(f"\n  Training for {EPOCHS} epochs  |  batch={BATCH_SIZE}  |  α={ALPHA:.0%}\n")
model, losses = train_deep_hedger(
    model, S_train, dlt_train,
    option_K=TARGET_STRIKE,
    option_r=RISK_FREE_RATE,
    option_type=TARGET_OTYPE,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    alpha=ALPHA,
    verbose=True,
)
plot_training_loss(losses, save_path="results/training_loss.png")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Evaluate Deep Hedger vs BS Delta Hedger
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "="*60)
print("  STEP 7 – Evaluate & Compare")
print("="*60)

K_tf  = tf.constant(TARGET_STRIKE,  dtype=tf.float32)
r_tf  = tf.constant(RISK_FREE_RATE, dtype=tf.float32)
ot_tf = tf.constant(TARGET_OTYPE,   dtype=tf.string)

# Deep Hedger P&L
print("  Computing Deep Hedger P&L (train)…")
dh_deltas_train = predict_deltas(model, tf.constant(S_train, tf.float32), tf.constant(dlt_train, tf.float32), num_steps + 1)
dh_pnl_train    = calculate_pnl(tf.constant(S_train, tf.float32), dh_deltas_train, K_tf, r_tf, ot_tf).numpy()

print("  Computing Deep Hedger P&L (test)…")
dh_deltas_test  = predict_deltas(model, tf.constant(S_test, tf.float32), tf.constant(dlt_test, tf.float32), num_steps + 1)
dh_pnl_test     = calculate_pnl(tf.constant(S_test, tf.float32), dh_deltas_test, K_tf, r_tf, ot_tf).numpy()

# Black-Scholes Hedger P&L (using pre-computed BS deltas directly)
print("  Computing BS Delta Hedger P&L (train)…")
bs_pnl_train = []
for i in range(len(S_train)):
    pnl = calculate_pnl(
        tf.expand_dims(tf.constant(S_train[i], tf.float32), 0),
        tf.expand_dims(tf.constant(dlt_train[i], tf.float32), 0),
        K_tf, r_tf, ot_tf,
    ).numpy()[0]
    bs_pnl_train.append(pnl)
bs_pnl_train = np.array(bs_pnl_train)

print("  Computing BS Delta Hedger P&L (test)…")
bs_pnl_test = []
for i in range(len(S_test)):
    pnl = calculate_pnl(
        tf.expand_dims(tf.constant(S_test[i], tf.float32), 0),
        tf.expand_dims(tf.constant(dlt_test[i], tf.float32), 0),
        K_tf, r_tf, ot_tf,
    ).numpy()[0]
    bs_pnl_test.append(pnl)
bs_pnl_test = np.array(bs_pnl_test)

print_metrics(dh_pnl_train, bs_pnl_train, dh_pnl_test, bs_pnl_test, alpha=ALPHA)
plot_pnl_distributions(
    dh_pnl_train, bs_pnl_train,
    dh_pnl_test,  bs_pnl_test,
    save_path="results/pnl_distributions.png",
)

print("\n✅  Pipeline complete. All outputs saved to results/")

# Additional Visualization
print("  Plotting Delta Distributions...")
plot_delta_distribution(dlt_test, dh_deltas_test, save_path="results/delta_distributions.png")

print("  Plotting Path-by-Path P&L Scatter...")
plot_path_pnl_scatter(bs_pnl_test, dh_pnl_test, save_path="results/path_pnl_scatter.png")

print("  Plotting P&L Tracking Error for Path 10...")
plot_pnl_tracking_error(S_test[10], dlt_test[10], dh_deltas_test[10].numpy() if hasattr(dh_deltas_test[10], 'numpy') else dh_deltas_test[10], path_idx=10, save_path="results/pnl_tracking_error_path10.png")

print("  Plotting P&L Tracking Error for Path 25...")
plot_pnl_tracking_error(S_test[25], dlt_test[25], dh_deltas_test[25].numpy() if hasattr(dh_deltas_test[25], 'numpy') else dh_deltas_test[25], path_idx=25, save_path="results/pnl_tracking_error_path25.png")
