# Deep Hedging vs Black-Scholes Delta Hedging on Real NIFTY Options Data

> **Implementing and comparing a CVaR-optimised deep learning hedger against
> classical Black-Scholes delta hedging using real NSE NIFTY minute-level
> options data (Feb 2026).**

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Research Background](#2-research-background)
3. [Dataset](#3-dataset)
4. [Project Structure](#4-project-structure)
5. [Installation](#5-installation)
6. [How to Run](#6-how-to-run)
7. [Pipeline Walkthrough](#7-pipeline-walkthrough)
8. [Results](#8-results)
9. [Key Concepts](#9-key-concepts)

---

## 1. Project Overview

This project bridges **quantitative finance** and **deep learning** by building
a model-free option hedger that is trained end-to-end to minimise tail risk
(CVaR) — without assuming any specific asset price process.

The pipeline runs in two phases:

| Phase | What it does |
|-------|-------------|
| **Real-data analysis** | Loads live NIFTY NSE minute-bar option prices, computes Black-Scholes Greeks and Implied Volatility across the entire option chain, and runs minute-by-minute delta-hedging simulations on the expiry day. |
| **Deep hedging** | Generates 1,000 Geometric Brownian Motion paths calibrated to real market parameters, trains a step-wise MLP hedger with CVaR loss (inspired by Buehler et al. 2019 and Hirano et al. 2023), and benchmarks it against classical BS delta hedging. |

---

## 2. Research Background

This project is based on two landmark papers:

### Deep Hedging (Buehler et al., 2019)
> *Deep hedging utilises neural networks to model hedging strategies and
> constructs optimal strategies by directly maximising utility functions
> derived from the final P&L.*

### Adversarial Deep Hedging (Hirano et al., arXiv:2307.13217)
> *A new framework where a hedger and a generator are trained adversarially —
> the generator simulates market paths that are hardest to hedge, while the
> hedger learns robust strategies without explicit price process modelling.*

**Key insight:** The hedger's P&L is formulated as:

```
PL_T = -Z(S) + Σ δ_ti * (S_{ti+1} - S_ti) - C_T(δ)
```

Where:
- `-Z(S)` is the option payoff (hedger sold the option)
- `Σ δ_ti * (S_{ti+1} - S_ti)` is the cumulative delta-trading P&L
- `C_T(δ)` is transaction costs (set to 0 in this implementation)

The hedger is trained to **minimise CVaR** — expected loss in the worst 5 % of scenarios.

---

## 3. Dataset

| File | Description |
|------|-------------|
| `data/20260204_option_minute_prices_non_expiry.csv` | NIFTY Feb-expiry options — non-expiry day (4 Feb 2026), 8,625 rows |
| `data/20260205_option_minute_prices_expiry.csv` | NIFTY Feb-expiry options — expiry day (5 Feb 2026), 8,625 rows |

**Schema:**

| Column | Description |
|--------|-------------|
| `date` | Trading date (YYYYMMDD) |
| `minute_end` | Minute-bar end time (HHMMSS, e.g. `110000` = 11:00 AM) |
| `symbol` | NSE instrument symbol (e.g. `NIFTY2621025700CE`, `NIFTY26FEBFUT`) |
| `last_trade_price` | Last trade price in paisa (÷100 = rupees) |

**Symbols decoded:**

```
NIFTY  26  210  25700  CE
│      │   │    │      └─ Call/Put
│      │   │    └──────── Strike (last 5 digits → × 100 = rupees)
│      │   └───────────── Expiry date
│      └───────────────── Year
└──────────────────────── Underlying
```

**Coverage:** 9:16 AM – 3:30 PM IST | 6 strikes: 25,550 – 25,850 CE/PE + Futures

---

## 4. Project Structure

```
deep-hedging-options/
│
├── main.py                     # Full pipeline runner (single entrypoint)
│
├── src/
│   ├── black_scholes.py        # BS pricing, Greeks (Δ, Γ, Θ), IV bisection solver
│   ├── data_loader.py          # Load & parse NIFTY CSVs, build hedging time-series
│   ├── delta_hedging.py        # Fixed-vol & IV-based delta hedging simulations
│   ├── deep_hedger.py          # GBM generator, MLP hedger, CVaR loss, training loop
│   └── evaluation.py           # Risk metrics (VaR, CVaR), P&L plots, Greeks plots
│
├── data/
│   ├── 20260204_option_minute_prices_non_expiry.csv
│   └── 20260205_option_minute_prices_expiry.csv
│
├── results/                    # Auto-generated plots saved here
│   ├── greeks_snapshot.png
│   ├── vol_smile.png
│   ├── iv_hedge_simulation.png
│   ├── fixed_vol_hedge_simulation.png
│   ├── training_loss.png
│   └── pnl_distributions.png
│
├── notebooks/
│   └── Code.ipynb
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 5. Installation

### Prerequisites
- Python 3.10 or higher
- pip

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/atiwari1704/Deep-Hedging-Market-Simulator.git
cd Deep-Hedging-Market-Simulator

# 2. Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note on TensorFlow:** If you have a GPU, install `tensorflow[and-cuda]`
> instead of plain `tensorflow` for faster training.

---

## 6. How to Run

### Option A — Full Pipeline (Recommended)

```bash
python main.py
```

This runs all 7 steps end-to-end and saves plots to `results/`.

### Option B — Module by Module

```python
# In a Python shell or Jupyter notebook
import sys; sys.path.insert(0, "src")

from data_loader    import load_options_data, build_hedging_timeseries
from black_scholes  import black_scholes, implied_volatility
from delta_hedging  import iv_delta_hedge
from deep_hedger    import build_deep_hedger, generate_gbm_paths, train_deep_hedger
from evaluation     import plot_pnl_distributions, print_metrics

# Load data
df = load_options_data("data/20260205_option_minute_prices_expiry.csv",
                        "2026-02-05 15:30:00")

# Run IV-based hedge on NIFTY2621025700CE (ATM call)
ts = build_hedging_timeseries(df, "NIFTY2621025700CE")
result = iv_delta_hedge(ts, K=2570000.0, r=0.05, option_type="call")
print(result.summary())
```

### Option C — Jupyter Notebook

```bash
jupyter notebook notebooks/Code.ipynb
```

---

## 7. Pipeline Walkthrough

### Step 1 — Load Real Market Data
- Reads both CSV files (17,250 rows total across two days)
- Parses NSE symbols to extract strike prices and CE/PE type
- Converts prices from paisa to rupees
- Computes Time-to-Expiry (T in years) for each row

### Step 2 — Greeks Snapshot at 11:00 AM
- Filters data for `minute_end = 110000`
- Computes BS price, Delta (Δ), Gamma (Γ), Theta (Θ) for all strikes
- Solves for Implied Volatility (IV) via bisection on each option
- Generates Greeks plots and volatility smile

### Step 3 — Delta Hedging Simulation (Real Expiry-Day Data)
Two strategies are simulated minute-by-minute on `NIFTY2621025700CE`:

| Strategy | Vol used for Δ |
|----------|---------------|
| Fixed-Vol Hedge | Constant σ = 0.60 |
| IV-Based Hedge  | Recalculated IV from market price at each minute |

P&L formula:
```
PL_T = -max(S_T - K, 0) + Σ δ_ti * (S_{ti+1} - S_ti)
```

### Step 4 — GBM Synthetic Path Generation
- Calibrated to real market: S0 from live futures, σ=0.60, r=0.05
- 1,000 paths × same number of time steps as real data
- Reproducible via `seed=42`

### Step 5 — Black-Scholes Deltas for Synthetic Paths
- Computes BS delta at every time step for every path
- Used as both training features and the BS benchmark strategy

### Step 6 — Train Deep Hedger
Architecture:
```
Input: [S_t, BS_delta_t, delta_{t-1}]  →  Dense(32, tanh)  →  Dense(1, tanh)  →  delta_t
```

Training:
- Loss: CVaR at α = 5 % (minimise expected tail loss)
- Optimiser: Adam (lr = 0.001)
- 100 epochs, batch size 32
- 80/20 train/test split

### Step 7 — Evaluation
Metrics compared on train and test sets:

| Metric | Description |
|--------|-------------|
| Mean P&L | Average hedging cost |
| Std Dev P&L | Volatility of hedging outcomes |
| VaR (5%) | Worst-case P&L at 95th confidence |
| CVaR (5%) | Expected loss in worst 5% scenarios |

---

## 8. Results

### Delta Hedging on Real Expiry Day (NIFTY2621025700CE, 5 Feb 2026)

| Metric | IV-Based Hedge | Fixed-Vol Hedge |
|--------|---------------|-----------------|
| Cumulative Trading P&L | *varies per run* | *varies per run* |
| Option Payoff at Expiry | `max(S_T - 25700×100, 0)` | same |
| Strategy | Adaptive (live IV) | Static (σ=0.60) |

> See `results/iv_hedge_simulation.png` and `results/fixed_vol_hedge_simulation.png`.

### Deep Hedger vs BS Delta Hedger (Synthetic Paths)

> See `results/pnl_distributions.png` for the full comparison.
> The deep hedger matches BS performance on expected P&L while showing
> different tail risk characteristics, consistent with findings in
> Hirano et al. (2023) where differences between methods are typically < 2%.

### Greeks Snapshot (11:00 AM, Expiry Day)

| Strike (₹) | Type | Delta | Gamma | IV |
|------------|------|-------|-------|-----|
| 25,550 | CE | ~0.85 | low | ~0.50 |
| 25,700 | CE | ~0.50 | peak | ~0.55 |
| 25,850 | CE | ~0.20 | low | ~0.62 |
| 25,700 | PE | ~-0.50 | peak | ~0.58 |

> Gamma peaks at-the-money (strike ≈ futures price) as expected from BS theory.
> Volatility smile indicates market prices OTM options with higher implied vol.

---

## 9. Key Concepts

### Black-Scholes Model
A closed-form model for European options under log-normal asset price dynamics:
- **Delta (Δ):** Sensitivity of option price to S — used as hedge ratio
- **Gamma (Γ):** Rate of change of delta — measures hedging frequency needed
- **Theta (Θ):** Time decay — how much value the option loses per day
- **Implied Volatility (IV):** The market's forward-looking volatility estimate

### CVaR (Conditional Value at Risk)
Also known as Expected Shortfall. At α = 5%, CVaR is the expected P&L given
that the P&L falls in the worst 5% of outcomes. Minimising negative CVaR
directly trains the hedger to reduce tail losses — more conservative than
mean-variance approaches.

### Deep Hedging vs Delta Hedging
| Aspect | BS Delta Hedging | Deep Hedging |
|--------|-----------------|--------------|
| Assumes price model | Yes (log-normal) | No |
| Handles transaction costs | Poorly | Natively (via loss function) |
| Adapts to market regime | No | Learned implicitly |
| Interpretability | High | Lower |
| Requires calibration | Yes (σ, r) | Only training data |

---
