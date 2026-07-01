"""
black_scholes.py
----------------
Black-Scholes option pricing, Greeks calculation, and Implied Volatility solver.

Supports European Call and Put options.
Greeks computed: Delta, Gamma, Theta.
IV solved via bisection method.
"""

import numpy as np
from scipy.stats import norm


def black_scholes(S: float, K: float, T: float, r: float, sigma: float, option_type: str):
    """
    Calculate Black-Scholes option price and Greeks (Delta, Gamma, Theta).

    Parameters
    ----------
    S : float
        Current underlying asset price.
    K : float
        Strike price.
    T : float
        Time to expiration in years.
    r : float
        Risk-free interest rate (annualised).
    sigma : float
        Volatility of the underlying asset (annualised).
    option_type : str
        'call' for Call option, 'put' for Put option.

    Returns
    -------
    price : float
        Theoretical option price.
    delta : float
        First derivative of option price w.r.t. S.
    gamma : float
        Second derivative of option price w.r.t. S.
    theta : float
        First derivative of option price w.r.t. T (time decay per year).
    """
    if T <= 0:
        if option_type == "call":
            delta = 1.0 if S > K else 0.0
            return max(0.0, S - K), delta, 0.0, 0.0
        else:
            delta = -1.0 if S < K else 0.0
            return max(0.0, K - S), delta, 0.0, 0.0

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        delta = norm.cdf(d1)
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        theta = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) - r * K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        theta = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T)) + r * K * np.exp(-r * T) * norm.cdf(-d2)
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return price, delta, gamma, theta


def implied_volatility(
    observed_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str,
    tol: float = 1e-5,
    max_iter: int = 100,
) -> float:
    """
    Solve for Implied Volatility using bisection.

    Parameters
    ----------
    observed_price : float
        Market price of the option.
    S, K, T, r, option_type : see black_scholes()
    tol : float
        Convergence tolerance.
    max_iter : int
        Maximum iterations.

    Returns
    -------
    float
        Implied volatility. Returns NaN if T <= 0.
    """
    if T <= 0:
        return float("nan")

    low_vol, high_vol = 0.001, 5.0

    for _ in range(max_iter):
        mid_vol = (low_vol + high_vol) / 2
        mid_vol = max(mid_vol, 1e-6)

        bs_price, _, _, _ = black_scholes(S, K, T, r, mid_vol, option_type)

        if abs(bs_price - observed_price) < tol:
            return mid_vol

        if bs_price < observed_price:
            low_vol = mid_vol
        else:
            high_vol = mid_vol

        if (high_vol - low_vol) < tol:
            return mid_vol

    return mid_vol  # best guess after max_iter
