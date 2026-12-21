"""Option Greeks: from the binomial tree (American) and in closed form (European).

Units, here and in every caller's arithmetic:
    delta  dV/dS                 per 1 unit of the underlying
    gamma  d2V/dS2               per 1 unit of the underlying, squared
    theta  dV/dt                 per year of time passing (T counts trading days
                                 / 252, so one trading day is theta / 252)
    vega   dV/dsigma             per 1.00 of volatility (per vol point: vega / 100)
    rho    dV/dr                 per 1.00 of rate (per 1%: rho / 100)

Tree Greeks (Hull, ch. 21): delta, gamma and theta come from the nodes of the tree that
prices the option, so they include early exercise. With j up-moves after i steps,
    delta = (V11 - V10) / (S11 - S10)
    gamma = [(V22 - V21) / (S22 - S21) - (V21 - V20) / (S21 - S20)] / [(S22 - S20) / 2]
    theta = (V21 - V00) / (2 dt)          (S21 = S00 because u d = 1)
Vega and rho reprice the tree with sigma or r bumped up and down (central differences).

Options on futures are priced with q = r (zero risk-neutral drift). A change in r then moves
q too, so rho bumps both (q_follows_r). In closed form that gives Black-76 rho = -T V.
"""

import math
from typing import NamedTuple

from scipy.stats import norm

from aoo.tree import tree_lattice, tree_price

VOL_BUMP = 0.01  # one vol point
RATE_BUMP = 0.001  # ten basis points


class Greeks(NamedTuple):
    delta: float
    gamma: float
    theta: float
    vega: float
    rho: float


def tree_greeks(
    S, K, T, r, sigma, q=0.0, n=100, kind="call", american=True, q_follows_r=False
) -> Greeks:
    """Greeks of the n-step CRR tree price (n >= 2)."""
    if n < 2:
        raise ValueError("tree Greeks need at least 2 time steps")
    layers = tree_lattice(S, K, T, r, sigma, q, n, kind, american)
    (_, v0, _), (s1, v1, _), (s2, v2, _) = layers[:3]
    dt = T / n
    delta = (v1[1] - v1[0]) / (s1[1] - s1[0])
    gamma = ((v2[2] - v2[1]) / (s2[2] - s2[1]) - (v2[1] - v2[0]) / (s2[1] - s2[0])) / (
        (s2[2] - s2[0]) / 2
    )
    theta = (v2[1] - v0[0]) / (2 * dt)

    def price(sigma_=sigma, r_=r, q_=q):
        return tree_price(S, K, T, r_, sigma_, q_, n, kind, american)

    h = min(VOL_BUMP, sigma / 2)
    vega = (price(sigma_=sigma + h) - price(sigma_=sigma - h)) / (2 * h)
    hr = RATE_BUMP
    if q_follows_r:
        up, down = price(r_=r + hr, q_=q + hr), price(r_=r - hr, q_=q - hr)
    else:
        up, down = price(r_=r + hr), price(r_=r - hr)
    rho = (up - down) / (2 * hr)
    return Greeks(float(delta), float(gamma), float(theta), float(vega), float(rho))


def bs_greeks(S, K, T, r, sigma, q=0.0, kind="call", q_follows_r=False) -> Greeks:
    """Closed-form Black-Scholes-Merton Greeks of a European option (Black-76 when q = r)."""
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    disc_q, disc_r, pdf = math.exp(-q * T), math.exp(-r * T), norm.pdf(d1)
    gamma = disc_q * pdf / (S * sigma * sqrt_T)
    vega = S * disc_q * pdf * sqrt_T
    decay = -S * disc_q * pdf * sigma / (2 * sqrt_T)
    if kind == "call":
        delta = disc_q * norm.cdf(d1)
        theta = decay - r * K * disc_r * norm.cdf(d2) + q * S * disc_q * norm.cdf(d1)
        rho = K * T * disc_r * norm.cdf(d2)
        rho_q = -T * S * disc_q * norm.cdf(d1)
    else:
        delta = -disc_q * norm.cdf(-d1)
        theta = decay + r * K * disc_r * norm.cdf(-d2) - q * S * disc_q * norm.cdf(-d1)
        rho = -K * T * disc_r * norm.cdf(-d2)
        rho_q = T * S * disc_q * norm.cdf(-d1)
    if q_follows_r:
        rho += rho_q
    return Greeks(*(float(x) for x in (delta, gamma, theta, vega, rho)))
