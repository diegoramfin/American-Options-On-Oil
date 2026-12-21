"""Longstaff-Schwartz least-squares Monte Carlo (LSM) for American options.

Assumptions: the Black-Scholes model. Paths follow risk-neutral GBM, simulated exactly:
    S(t + dt) = S(t) exp((r - q - sigma^2 / 2) dt + sigma sqrt(dt) Z),   Z ~ N(0, 1)
Exercise is allowed on n_steps equally spaced dates (dt = T / n_steps), so the price is a
Bermudan approximation of the American price that improves as n_steps grows.

Backward induction (Longstaff and Schwartz, 2001), from the last exercise date to the first:
    - In-the-money paths regress their realised discounted future cash flow on the basis
      (1, x, x^2, x^3) with x = S / K. The fitted value is the continuation value C.
    - Holding an American option is worth at least the European option over the remaining
      life (Hull), so C is floored at the Black-Scholes price. Without the floor, regression
      noise triggers exercises that cost more than a small early-exercise premium is worth
      (a futures call priced below its own European value).
    - A path exercises when the payoff now exceeds C; its later cash flows are dropped.
    - The price is the mean of all cash flows discounted to today.
The regression is fitted on one half of the simulated paths and the exercise rule it gives is
applied to the other half, which alone is priced. Fitted and priced on the same paths, the
rule would see their future and bias the price up. Out of sample, the estimated rule can only be
worse than the optimal one, so the price is a low-biased (conservative) estimate.

Early exercise needs a reason (Hull): a call gives up the dividend yield q by waiting, a put
the interest r on the strike. A call with q = 0 or a put with r = 0 is never exercised early,
so those skip the regression and spurious exercise on regression noise.

Black-Scholes control variate: on the same paths, the discounted European payoff Y has a
known mean, the Black-Scholes price. With X the discounted LSM cash flow per path,
    price = mean(X - beta (Y - BS)),   beta = cov(X, Y) / var(Y),
which roughly halves the standard error at no extra simulation cost.
"""

from typing import NamedTuple

import numpy as np

from aoo.bs import bs_price

MIN_REGRESSION_PATHS = 4  # a cubic fit needs more points than coefficients


class LsmResult(NamedTuple):
    price: float
    stderr: float
    early_exercise: float  # share of priced paths exercised before expiry


def simulate_paths(S, T, r, sigma, q=0.0, n_steps=50, n_paths=100_000, seed=0):
    """Risk-neutral GBM paths at times dt, 2dt, ..., T. Shape (n_paths, n_steps)."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    shocks = rng.standard_normal((n_paths, n_steps))
    log_steps = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    return S * np.exp(np.cumsum(log_steps, axis=1))


def lsm_price(
    S, K, T, r, sigma, q=0.0, n_steps=50, n_paths=100_000, kind="put", seed=0
) -> LsmResult:
    """Price on n_paths paths with n_steps exercise dates (and as many again to fit on)."""
    paths = simulate_paths(S, T, r, sigma, q, n_steps, 2 * n_paths, seed)
    return lsm_on_paths(paths, S, K, T, r, sigma, q, kind)


def lsm_on_paths(paths, S, K, T, r, sigma, q=0.0, kind="put") -> LsmResult:
    """Price on pre-simulated paths, so all strikes of one expiry can share them. The first
    half of the paths fits the exercise rule; the second half is priced with it."""
    half = len(paths) // 2
    fit, paths = paths[:half], paths[half:]
    n_paths, n_steps = paths.shape
    sign = 1.0 if kind == "call" else -1.0
    dt = T / n_steps
    disc = np.exp(-r * dt)
    early_exercise = q > 0 if kind == "call" else r > 0

    def payoff(prices):
        return np.maximum(sign * (prices - K), 0.0)

    fit_cash = payoff(fit[:, -1])  # value at expiry
    cash = payoff(paths[:, -1])
    european = np.exp(-r * T) * cash  # control: discounted European payoff
    exercised_early = np.zeros(n_paths, dtype=bool)
    for t in range(n_steps - 2, -1, -1):
        fit_cash *= disc  # now valued at exercise date t
        cash *= disc
        itm = payoff(fit[:, t]) > 0
        if not early_exercise or itm.sum() <= MIN_REGRESSION_PATHS:
            continue
        coef = np.polyfit(fit[itm, t] / K, fit_cash[itm], 3)
        remaining = T - (t + 1) * dt  # paths[:, t] is at time (t + 1) dt
        for prices, flows in ((fit[:, t], fit_cash), (paths[:, t], cash)):
            exercise = payoff(prices)
            in_money = np.flatnonzero(exercise > 0)
            S_t = prices[in_money]
            hold = np.maximum(
                np.polyval(coef, S_t / K), bs_price(S_t, K, remaining, r, sigma, q, kind)
            )
            now = in_money[exercise[in_money] > hold]
            flows[now] = exercise[now]
            if flows is cash:
                exercised_early[now] = True
    cash *= disc  # from the first exercise date back to today

    control_var = european.var(ddof=1)
    beta = np.cov(cash, european)[0, 1] / control_var if control_var > 0 else 0.0
    adjusted = cash - beta * (european - bs_price(S, K, T, r, sigma, q, kind))
    price = max(adjusted.mean(), max(sign * (S - K), 0.0))  # or exercise immediately
    stderr = adjusted.std(ddof=1) / np.sqrt(n_paths)
    return LsmResult(float(price), float(stderr), float(exercised_early.mean()))
