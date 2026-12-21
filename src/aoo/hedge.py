"""Delta-hedge backtest of short at-the-money option positions over a history window.

Position: on the first day of the window, for each expiry of a product, sell one option of
each kind in `legs` at the strike nearest the underlying (among strikes whose legs all have a
valid market price on every day of the window). Hold to the last day. With the default
("call", "put") the position is a short straddle; with ("put",) a single short put.

Hedge: at each daily close, hold h = m (sum of long-leg deltas) units of the option's own
underlying — the offsetting side of the short option position, so h < 0 is a short futures
position for a short put. h is reset to the current delta every close (daily rebalancing;
the output's "hedgeTrade" is the day's adjustment), where m is the contract multiplier: the
ETF for USO and BNO, the futures contract the options deliver into for WTI and Brent. Trades
are at the close with no costs. A short option is short gamma and short vega and earns theta:
delta hedging neutralises direction only, so the hedged P&L is roughly gamma + vega + theta.

Cash: the premium is received on day one and earns the risk-free rate (USGG3M, act/365).
ETF shares are bought and sold out of cash; a futures position costs nothing to enter and
its daily gain or loss settles into cash. Futures-style margined options (ICE Brent) pay no
premium either: the option's daily change in value settles into cash like a futures
position. The portfolio is self-financing:
    P&L(t-1 -> t) = option P&L + hedge P&L + interest
    option P&L    = -m [V(t) - V(t-1)]           (market prices, both days; V = sum of legs)
    hedge P&L     = h(t-1) [S(t) - S(t-1)]
    interest      = cash(t-1) [exp(r(t-1) days / 365) - 1]

Two hedge ratios, from the American tree with the same model r and q as the pricing (r = q = 0
for futures-style options):
    implied     each option's implied vol, solved on the tree from that day's market price
    historical  the 3m historical vol of the underlying (the sigma the pricing models use)

Attribution, with the Greeks of day t-1 and dS = S(t) - S(t-1), for the short position:
    delta  -m delta dS                (offset by the hedge P&L when the hedge uses these Greeks)
    gamma  -1/2 m gamma dS^2
    theta  -m theta (trading days / 252)
    vega   -m sum over legs of vega (implied vol(t) - implied vol(t-1))
    residual = P&L - all of the above (higher-order terms, vol of the other kind, tree noise)
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from aoo.dates import trading_years
from aoo.greeks import tree_greeks
from aoo.pricing import (
    BASE_WINDOW,
    model_rates,
    rate_on,
    trailing_dividend_yield,
    tree_steps,
    valid_quotes,
)
from aoo.tree import implied_vol
from aoo.vol import TRADING_DAYS, WINDOWS, hist_vol

VOL_MODES = {
    "implied": "each option's implied vol (tree, from that day's market price)",
    "historical": f"{BASE_WINDOW} historical vol of the underlying, as in the pricing",
}
LEGS = ("call", "put")
PNL_COLUMNS = [
    "optionPnl", "hedgePnl", "interest", "hedgedPnl", "deltaPnl", "gammaPnl", "thetaPnl",
    "vegaPnl", "residualPnl", "unhedgedPnl",
]  # fmt: skip


@dataclass
class HedgeResult:
    """One product's backtest. daily: one row per vol mode, expiry and date. summary: one row
    per vol mode and expiry plus a Total row per vol mode. legs: the option kinds hedged."""

    straddles: pd.DataFrame
    daily: pd.DataFrame
    summary: pd.DataFrame
    legs: tuple = LEGS


def pick_straddles(
    frame: pd.DataFrame, closes: dict, underlying_kind: str, legs=LEGS
) -> pd.DataFrame:
    """ATM position per underlying and expiry on the first day, among strikes whose every leg
    has a valid market price on every day of the window."""
    quotes = valid_quotes(frame, underlying_kind)
    n_days = frame["date"].nunique()
    days_quoted = quotes.groupby("contractSymbol")["date"].nunique()
    always = set(days_quoted[days_quoted == n_days].index)
    first = frame["date"].min()
    rows = []
    for (security, expiry), group in frame[frame["date"] == first].groupby(
        ["underlyingSecurity", "expiry"], sort=True
    ):
        spot = float(closes[security].loc[first])
        group = group[group["contractSymbol"].isin(always)]
        quoted = {k: group[group["kind"] == k].set_index("strike") for k in legs}
        strikes = set(quoted[legs[0]].index)
        for k in legs[1:]:
            strikes &= set(quoted[k].index)
        strikes = sorted(strikes)
        if not strikes:
            continue
        listed = np.sort(frame.loc[frame["expiry"] == expiry, "strike"].unique())
        strike = min(strikes, key=lambda k: (abs(k - spot), k))
        rows.append(
            {
                "expiry": pd.Timestamp(expiry),
                "underlyingSecurity": security,
                "strike": float(strike),
                "listedAtmStrike": float(listed[np.abs(listed - spot).argmin()]),
                "spot": spot,
                **{k: quoted[k].loc[strike, "contractSymbol"] for k in legs},
                "multiplier": float(quoted[legs[0]].loc[strike, "multiplier"]),
            }
        )
    return pd.DataFrame(rows)


def _market_state(
    straddle,
    marks,
    close,
    rates,
    underlying_kind,
    distributions,
    dates,
    holidays,
    futures_style,
    legs=LEGS,
):
    """Per date: S, T, r (for cash), the model r and q, historical sigma, and each leg's price
    and implied vol."""
    rows, last_iv = [], {}
    for date in dates:
        S = float(close.loc[date])
        T = trading_years(date, straddle.expiry, holidays)
        r = rate_on(rates, date)
        cash_yield = (
            trailing_dividend_yield(distributions, date, S) if underlying_kind == "etf" else 0.0
        )
        model_r, q = model_rates(underlying_kind, r, cash_yield, futures_style)
        n = tree_steps(T)
        row = {"date": date, "S": S, "T": T, "r": r, "modelR": model_r, "q": q, "n": n}
        row["histSigma"] = hist_vol(close.loc[:date], WINDOWS[BASE_WINDOW])[0]
        for leg in legs:
            price = float(marks.loc[date, getattr(straddle, leg)])
            iv = implied_vol(price, S, straddle.strike, T, model_r, q, n, leg)
            row[f"{leg}IvSolved"] = not np.isnan(iv)
            if np.isnan(iv):  # price at or below intrinsic: carry the last implied vol
                iv = last_iv.get(leg, row["histSigma"])
            last_iv[leg] = iv
            row[f"{leg}Price"], row[f"{leg}IV"] = price, iv
        rows.append(row)
    return rows


def _run(straddle, state, underlying_kind, vol_mode, futures_style=False, legs=LEGS):
    """Self-financing short position, hedged or not, over the market state rows."""
    m, K = straddle.multiplier, straddle.strike
    future = underlying_kind == "future"
    out = []
    for i, s in enumerate(state):
        row = dict(s)
        for name in ("delta", "gamma", "theta", "vega", "rho"):
            row[name] = 0.0
        for leg in legs:
            sigma = s[f"{leg}IV"] if vol_mode == "implied" else s["histSigma"]
            g = tree_greeks(s["S"], K, s["T"], s["modelR"], sigma, s["q"], s["n"], leg,
                            q_follows_r=future)  # fmt: skip
            if futures_style:
                g = g._replace(rho=0.0)  # nothing is discounted
            row[f"{leg}Sigma"], row[f"{leg}Delta"], row[f"{leg}Vega"] = (
                sigma,
                g.delta,
                g.vega,
            )
            for name, value in g._asdict().items():
                row[name] += value
        value = m * sum(s[f"{leg}Price"] for leg in legs)
        row["hedgeUnits"] = m * row["delta"]  # h < 0 = short underlying; reset each close
        if i == 0:
            premium = 0.0 if futures_style else value
            cash = premium - (0.0 if future else row["hedgeUnits"] * s["S"])
            cash_unhedged = premium
            row.update({c: 0.0 for c in PNL_COLUMNS})
            row["hedgeTrade"] = row["hedgeUnits"]
        else:
            p = out[-1]
            growth = np.exp(p["r"] * (s["date"] - p["date"]).days / 365) - 1
            dS = s["S"] - p["S"]
            row["interest"] = cash * growth
            cash += row["interest"]
            unhedged_interest = cash_unhedged * growth
            cash_unhedged += unhedged_interest
            row["optionPnl"] = -(value - p["value"])
            row["hedgePnl"] = p["hedgeUnits"] * dS
            row["hedgedPnl"] = row["optionPnl"] + row["hedgePnl"] + row["interest"]
            row["unhedgedPnl"] = row["optionPnl"] + unhedged_interest
            row["deltaPnl"] = -m * p["delta"] * dS
            row["gammaPnl"] = -0.5 * m * p["gamma"] * dS**2
            row["thetaPnl"] = -m * p["theta"] * (p["T"] - s["T"])  # trading years elapsed
            row["vegaPnl"] = -m * sum(
                p[f"{leg}Vega"] * (s[f"{leg}IV"] - p[f"{leg}IV"]) for leg in legs
            )
            explained = (
                "deltaPnl",
                "hedgePnl",
                "gammaPnl",
                "thetaPnl",
                "vegaPnl",
                "interest",
            )
            row["residualPnl"] = row["hedgedPnl"] - sum(row[c] for c in explained)
            row["hedgeTrade"] = row["hedgeUnits"] - p["hedgeUnits"]
            if future:  # variation margin settles into cash
                cash += row["hedgePnl"]
            else:  # shares are bought and sold out of cash
                cash -= row["hedgeTrade"] * s["S"]
            if futures_style:  # and so does the option's
                cash += row["optionPnl"]
                cash_unhedged += row["optionPnl"]
        row["value"], row["cash"] = value, cash
        out.append(row)
    return out


def backtest(
    frame: pd.DataFrame,
    closes: dict,
    rates: pd.Series,
    underlying_kind: str,
    distributions: pd.DataFrame | None = None,
    holidays=(),
    futures_style: bool = False,
    legs=LEGS,
) -> HedgeResult:
    """Short ATM positions from the first to the last date of frame, hedged daily with each
    vol mode. frame: one product's option rows (with underlyingSecurity) over the window.
    holidays: the exchange's, left out of T. futures_style: the options are marked to market
    daily (no premium); see the module docstring."""
    straddles = pick_straddles(frame, closes, underlying_kind, legs)
    quotes = valid_quotes(frame, underlying_kind)
    marks = quotes.pivot_table(index="date", columns="contractSymbol",
                               values="marketReferencePrice")  # fmt: skip
    dates = sorted(frame["date"].unique())
    daily = []
    for straddle in straddles.itertuples(index=False):
        close = closes[straddle.underlyingSecurity]
        state = _market_state(
            straddle, marks, close, rates, underlying_kind, distributions,
            map(pd.Timestamp, dates), holidays, futures_style, legs,
        )  # fmt: skip
        for mode in VOL_MODES:
            rows = pd.DataFrame(_run(straddle, state, underlying_kind, mode, futures_style, legs))
            rows.insert(0, "volMode", mode)
            rows.insert(1, "expiry", straddle.expiry)
            rows.insert(2, "underlyingSecurity", straddle.underlyingSecurity)
            daily.append(rows)
    daily = pd.concat(daily, ignore_index=True) if daily else pd.DataFrame()
    return HedgeResult(straddles, daily, summarize(daily, straddles, legs), legs)


def realized_vol(close: pd.Series) -> float:
    """Annualised volatility of the daily log returns in close (all of them)."""
    returns = np.log(close).diff().dropna()
    return float(np.sqrt(TRADING_DAYS) * returns.std(ddof=1)) if len(returns) > 1 else np.nan


def summarize(daily: pd.DataFrame, straddles: pd.DataFrame, legs=LEGS) -> pd.DataFrame:
    """Window totals per vol mode and expiry, with realised and average implied vol."""
    rows = []
    for (mode, expiry), group in daily.groupby(["volMode", "expiry"], sort=False):
        first = group.iloc[0]
        rows.append(
            {
                "volMode": mode,
                "expiry": expiry,
                "underlyingSecurity": first["underlyingSecurity"],
                "premium": first["value"],
                "realizedVol": realized_vol(group.set_index("date")["S"]),
                "avgImpliedVol": float(group[[f"{leg}IV" for leg in legs]].mean(axis=1).mean()),
                "avgHedgeVol": float(group[[f"{leg}Sigma" for leg in legs]].mean(axis=1).mean()),
                **{c: float(group[c].sum()) for c in PNL_COLUMNS},
            }
        )
    summary = pd.DataFrame(rows)
    totals = []
    for mode, group in summary.groupby("volMode", sort=False):
        total = {"volMode": mode, "expiry": pd.NaT, "underlyingSecurity": "Total",
                 "premium": group["premium"].sum()}  # fmt: skip
        total.update({c: group[c].sum() for c in PNL_COLUMNS})
        totals.append(total)
    return pd.concat([summary, pd.DataFrame(totals)], ignore_index=True)
