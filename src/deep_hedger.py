"""
deep_hedger.py
--------------
Deep Hedging model built with TensorFlow/Keras, inspired by:

  Buehler et al. "Deep Hedging" (Quantitative Finance, 2019)
  Hirano et al.  "Adversarial Deep Hedging" (arXiv:2307.13217, 2023)

Architecture
------------
A step-wise MLP hedger that at each time step t takes:
  - S_t       : current underlying asset price (normalised)
  - BS_delta_t: Black-Scholes delta at t (as an informative feature)
  - delta_{t-1}: previous hedge position

And outputs delta_t (the new hedge position), trained end-to-end to
minimise the CVaR of the hedging P&L distribution across GBM-simulated paths.

Loss
----
CVaR (Conditional Value at Risk / Expected Shortfall) at alpha=5 %:
  CVaR_α = E[PL | PL ≤ VaR_α]
Minimising -CVaR encourages the model to reduce tail losses.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Concatenate
from typing import Tuple


# ──────────────────────────────────────────────────────────────────────────────
# GBM Path Generator
# ──────────────────────────────────────────────────────────────────────────────

def generate_gbm_paths(
    S0: float,
    mu: float,
    sigma: float,
    dt: float,
    num_steps: int,
    num_paths: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate synthetic asset price paths via Geometric Brownian Motion.

    dS = S * (mu * dt + sigma * sqrt(dt) * Z),  Z ~ N(0,1)

    Parameters
    ----------
    S0 : float
        Initial asset price.
    mu : float
        Drift (use risk-free rate r for risk-neutral measure).
    sigma : float
        Annualised volatility.
    dt : float
        Time step size in years.
    num_steps : int
        Number of time steps per path.
    num_paths : int
        Number of paths to generate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray of shape (num_paths, num_steps + 1)
    """
    np.random.seed(seed)
    paths = np.zeros((num_paths, num_steps + 1))
    paths[:, 0] = S0

    Z = np.random.normal(0, 1, size=(num_paths, num_steps))
    increments = np.exp((mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z)

    for t in range(num_steps):
        paths[:, t + 1] = paths[:, t] * increments[:, t]

    return paths


# ──────────────────────────────────────────────────────────────────────────────
# Model Construction
# ──────────────────────────────────────────────────────────────────────────────

def build_deep_hedger(num_units: int = 32) -> Model:
    """
    Build the step-wise deep hedger MLP.

    Inputs  : [S_t (1,), BS_delta_t (1,), delta_{t-1} (1,)]
    Output  : delta_t (1,)  in range [-1, 1] via tanh activation.

    Parameters
    ----------
    num_units : int
        Number of units in the hidden dense layer.

    Returns
    -------
    tf.keras.Model
    """
    s_input        = Input(shape=(1,), name="S_t")
    bs_delta_input = Input(shape=(1,), name="BS_delta_t")
    prev_delta_inp = Input(shape=(1,), name="delta_prev")

    x = Concatenate(axis=-1)([s_input, bs_delta_input, prev_delta_inp])
    x = Dense(num_units, activation="tanh")(x)
    output = Dense(1, activation="tanh", name="delta_t")(x)

    model = Model(inputs=[s_input, bs_delta_input, prev_delta_inp], outputs=output)
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Loss Functions (TensorFlow-compatible)
# ──────────────────────────────────────────────────────────────────────────────

@tf.function
def calculate_pnl(
    S_paths: tf.Tensor,
    deltas: tf.Tensor,
    K: tf.Tensor,
    r: tf.Tensor,
    option_type: tf.Tensor,
) -> tf.Tensor:
    """
    Compute terminal P&L for a batch of paths (no transaction costs).

    PL_T = -Z(S_T) + Σ δ_ti * (S_{ti+1} - S_ti)

    Parameters
    ----------
    S_paths : (batch, T+1)
    deltas  : (batch, T+1)  — delta at each step; last column unused for trading
    K       : scalar tensor
    r       : scalar tensor  (unused here; kept for API consistency)
    option_type : string tensor ('call' or 'put')

    Returns
    -------
    tf.Tensor of shape (batch,) — P&L per path.
    """
    S_paths = tf.cast(S_paths, tf.float32)
    deltas  = tf.cast(deltas,  tf.float32)
    K       = tf.cast(K,       tf.float32)

    if len(deltas.shape) == 3:
        deltas = tf.squeeze(deltas, axis=-1)

    price_changes        = S_paths[:, 1:] - S_paths[:, :-1]
    cumulative_trade_pnl = tf.reduce_sum(deltas[:, :-1] * price_changes, axis=1)

    S_T = S_paths[:, -1]
    is_call = tf.strings.bytes_split(option_type)[0] == tf.constant(b"c")
    payoff_call = tf.maximum(0.0, S_T - K)
    payoff_put  = tf.maximum(0.0, K - S_T)
    payoff      = tf.where(is_call, payoff_call, payoff_put)

    return -payoff + cumulative_trade_pnl


@tf.function
def cvar_loss(pnl_values: tf.Tensor, alpha: float = 0.05) -> tf.Tensor:
    """
    CVaR loss: expected P&L in the worst-alpha tail (to be minimised).

    Lower (more negative) CVaR = worse tail performance.
    Training minimises this value → improves tail hedging.

    Parameters
    ----------
    pnl_values : (batch,)
    alpha      : confidence level (default 5 %)

    Returns
    -------
    Scalar tensor.
    """
    sorted_pnl  = tf.sort(pnl_values)
    n           = tf.cast(tf.shape(sorted_pnl)[0], tf.float32)
    cutoff_idx  = tf.cast(tf.math.floor(n * alpha), tf.int32)
    cutoff_idx  = tf.maximum(cutoff_idx, 1)
    tail        = sorted_pnl[:cutoff_idx]
    return tf.reduce_mean(tail)


# ──────────────────────────────────────────────────────────────────────────────
# Inference Helper
# ──────────────────────────────────────────────────────────────────────────────

@tf.function
def predict_deltas(
    model: Model,
    S_paths: tf.Tensor,
    BS_deltas: tf.Tensor,
    num_steps: int,
) -> tf.Tensor:
    """
    Roll the hedger forward through time to produce a delta sequence per path.

    Parameters
    ----------
    model     : trained deep hedger
    S_paths   : (N, T+1)
    BS_deltas : (N, T+1)
    num_steps : T+1

    Returns
    -------
    tf.Tensor of shape (N, T+1) — predicted delta at every time step.
    """
    all_deltas = tf.TensorArray(tf.float32, size=S_paths.shape[0], dynamic_size=False)

    for i in tf.range(S_paths.shape[0]):
        path_deltas = tf.TensorArray(tf.float32, size=num_steps, dynamic_size=False)
        delta_prev  = tf.zeros((1, 1), dtype=tf.float32)

        for t in tf.range(num_steps):
            S_t      = tf.expand_dims(tf.expand_dims(S_paths[i, t], 0), 0)
            bsd_t    = tf.expand_dims(tf.expand_dims(BS_deltas[i, t], 0), 0)
            delta_t  = model([S_t, bsd_t, delta_prev])
            path_deltas = path_deltas.write(t, delta_t)
            delta_prev  = delta_t

        all_deltas = all_deltas.write(i, tf.squeeze(path_deltas.stack(), axis=-1))

    return all_deltas.stack()   # (N, T+1)


# ──────────────────────────────────────────────────────────────────────────────
# Training Loop
# ──────────────────────────────────────────────────────────────────────────────

def train_deep_hedger(
    model: Model,
    S_train: np.ndarray,
    BS_deltas_train: np.ndarray,
    option_K: float,
    option_r: float,
    option_type: str,
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    alpha: float = 0.05,
    verbose: bool = True,
) -> Tuple[Model, list]:
    """
    Train the deep hedger to minimise CVaR of hedging P&L.

    Parameters
    ----------
    model           : deep_hedger model from build_deep_hedger()
    S_train         : (N_train, T+1) price paths
    BS_deltas_train : (N_train, T+1) Black-Scholes deltas
    option_K        : strike price
    option_r        : risk-free rate
    option_type     : 'call' or 'put'
    epochs          : number of training epochs
    batch_size      : mini-batch size
    learning_rate   : Adam learning rate
    alpha           : CVaR confidence level
    verbose         : print epoch losses

    Returns
    -------
    (trained model, list of epoch losses)
    """
    optimizer  = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    num_steps  = S_train.shape[1]
    K_tf       = tf.constant(option_K,    dtype=tf.float32)
    r_tf       = tf.constant(option_r,    dtype=tf.float32)
    otype_tf   = tf.constant(option_type, dtype=tf.string)

    dataset = (
        tf.data.Dataset.from_tensor_slices((S_train, BS_deltas_train))
        .shuffle(len(S_train))
        .batch(batch_size)
    )

    epoch_losses = []

    for epoch in range(epochs):
        loss_metric = tf.keras.metrics.Mean()

        for batch_S, batch_BS in dataset:
            with tf.GradientTape() as tape:
                # Roll hedger forward in time
                deltas_ta   = tf.TensorArray(tf.float32, size=num_steps, dynamic_size=False, clear_after_read=False)
                delta_prev  = tf.zeros((tf.shape(batch_S)[0], 1), dtype=tf.float32)

                for t in tf.range(num_steps):
                    S_t    = tf.expand_dims(batch_S[:, t], axis=-1)
                    bsd_t  = tf.expand_dims(batch_BS[:, t], axis=-1)
                    pred   = model([S_t, bsd_t, delta_prev])
                    deltas_ta  = deltas_ta.write(t, pred)
                    delta_prev = pred

                deltas_seq = tf.squeeze(tf.transpose(deltas_ta.stack(), perm=[1, 0, 2]), axis=-1)

                pnl  = calculate_pnl(batch_S, deltas_seq, K_tf, r_tf, otype_tf)
                loss = cvar_loss(pnl, alpha=alpha)

            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            loss_metric.update_state(loss)

        epoch_loss = float(loss_metric.result())
        epoch_losses.append(epoch_loss)

        if verbose and (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:>4}/{epochs}  CVaR Loss: {epoch_loss:.6f}")

    return model, epoch_losses
