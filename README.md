# Deep Hedging vs Black-Scholes Delta Hedging on Real NIFTY Options Data

> **Implementing and comparing a CVaR-optimised deep learning hedger against
> classical Black-Scholes delta hedging using real NSE NIFTY minute-level
> options data.**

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

The hedger is trained to **minimise CVaR** — expected loss in the worst 5% of scenarios.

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
│   ├── deep_hedger.py          # GBM generator, MLP hedger, CVaR loss, inference
│   └── evaluation.py           # Risk metrics (VaR, CVaR), P&L and tracking plots
│
├── data/                       # CSV dataset
├── results/                    # Auto-generated plots and artifacts
├── notebooks/                  # Experimental Jupyter Notebooks
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

---

## 5. Installation

### Prerequisites
- Python 3.10 or higher
- pip

### Setup

Clone the repository and install requirements via pip:

```bash
git clone https://github.com/atiwari1704/Deep-Hedging-Market-Simulator.git
cd Deep-Hedging-Market-Simulator
pip install -r requirements.txt
```

---

## 6. How to Run

```bash
python main.py
```

This runs the entire end-to-end pipeline covering data loading, theoretical Black-Scholes computations, GBM simulations, model training, and performance evaluation, subsequently saving detailed plots under the `results/` folder.

---

## 7. Pipeline Walkthrough

### Step 1 — Load Real Market Data
- Reads the historical tick data.
- Maps symbols, processes futures, and standardizes options to regular rupees.

### Step 2 — Greeks Snapshot at 11:00 AM
- Computes BS price, Delta (Δ), Gamma (Γ), Theta (Θ) across options.
- Solves for Implied Volatility (IV) on each option using bisection.

### Step 3 — Delta Hedging Simulation
Simulates minute-by-minute performance using:
1. Fixed-Vol Hedge (Constant σ = 0.60)
2. IV-Based Hedge (Live Recalculated IV)

### Step 4 — GBM Synthetic Path Generation
- S0 from live futures, σ=0.60, r=0.05.
- Computes 1000 paths matched to real market step increments.

### Step 5 — Black-Scholes Deltas for Synthetic Paths
- Computes BS delta along synthetic paths to serve as the training baseline features.

### Step 6 — Train Deep Hedger
Architecture maps `[Moneyness (S_t / Strike), BS_delta_t, delta_{t-1}]` to `delta_t` via two Dense `tanh` layers ending in a `sigmoid` activation to bound Delta outputs.
- Optimization targets tail loss metric (CVaR at α = 5%).

### Step 7 — Evaluation
- Analyzes expected P&L, Volatility of returns, VaR, and CVaR for the newly-trained Deep Hedger against the Black-Scholes Delta Hedging benchmark.
- Visualizes Delta Distributions and Relative Tracking Error.

---

## 8. Results

Both the Black-Scholes Delta Hedger and the Deep Hedger produce comparable expected P&L profiles on real & synthetic options data.

The Deep Hedger successfully discovers alternative hedging strategies without requiring dynamic continuous formula derivations. Performance plots comparing path-wise errors (`pnl_tracking_error`) outline deviations and tracking precision versus actual market swings. Differences between the analytical Black-Scholes and the deep-learned Hedger are typically bounded.

## 9. Key Concepts

### Black-Scholes Model
A foundational continuous-time mathematical model. Relies on:
- **Delta (Δ):** Determines required position sizing for neutral hedging.
- **Gamma (Γ) & Theta (Θ):** Inform frequency of hedge adjustment relative to price and time movement.

### Deep Hedging vs Delta Hedging
- **Deep Hedging:** Assumes NO strict geometric price model, implicitly accounts for transaction costs within loss, adjusts dynamically to varying regimes. Less interpretable.
- **BS Delta Hedging:** Grounded in log-normal assumptions, theoretically elegant but brittle to transaction frictions.
