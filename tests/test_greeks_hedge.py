"""Greeks against closed form and textbook values; the delta-hedge backtest on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from aoo.bs import bs_price
from aoo.greeks import bs_greeks, tree_greeks
from aoo.hedge import backtest, pick_straddles
from aoo.pricing import model_rates, tree_steps
from aoo.tree import implied_vol, tree_price_cv
from aoo.validation import DUMMY, HULL_GREEKS, HULL_GREEKS_CALL, greek_checks
from aoo.vol import TRADING_DAYS

# ---------------------------------------------------------------- Greeks


@pytest.mark.parametrize("greek", list(HULL_GREEKS))
def test_closed_form_greeks_match_hull_to_the_printed_digits(greek):
    printed, decimals = HULL_GREEKS[greek]
    model = getattr(bs_greeks(**HULL_GREEKS_CALL, kind="call"), greek)
    assert model == pytest.approx(printed, abs=0.5 * 10**-decimals + 1e-9)


@pytest.mark.parametrize("label, closed_form, tree", greek_checks())
def test_tree_greeks_converge_to_closed_form(label, closed_form, tree):
    assert tree == pytest.approx(closed_form, rel=2e-3, abs=2e-3), label


def test_futures_rho_is_minus_T_times_price():
    rho = bs_greeks(**DUMMY, q=DUMMY["r"], kind="put", q_follows_r=True).rho
    assert rho == pytest.approx(-DUMMY["T"] * bs_price(**DUMMY, q=DUMMY["r"], kind="put"))


def test_american_put_greeks_have_the_right_signs_and_exceed_european_gamma():
    american = tree_greeks(**DUMMY, n=500, kind="put")
    european = bs_greeks(**DUMMY, kind="put")
    assert -1 < american.delta < european.delta < 0  # early exercise: more negative
    assert american.gamma > european.gamma > 0
    assert american.vega > 0 and american.rho < 0


def test_implied_vol_recovers_sigma_when_r_differs_from_q():
    # ETF case: r = 4%, q = 0. At sigma = 0.1% the CRR probability exceeds 1, so the search
    # must start above it.
    S, K, T, r = 67.12, 67.0, 43 / TRADING_DAYS, 0.04
    n = tree_steps(T)
    price = tree_price_cv(S, K, T, r, 0.47, 0.0, n, "call")
    assert implied_vol(price, S, K, T, r, 0.0, n, "call") == pytest.approx(0.47, abs=1e-6)


# ---------------------------------------------------------------- hedge backtest

DATES = pd.bdate_range("2026-10-19", "2026-10-23")
SIGMA, RATE = 0.30, 0.04


def _market(path, kind, security, multiplier, strikes=(95.0, 100.0, 105.0), unquoted=(),
            futures_style=False):  # fmt: skip
    """Option rows priced on the tree at SIGMA along path, bid/ask 1 cent around it."""
    expiry = pd.Timestamp("2026-12-18")
    r, q = model_rates(kind, RATE, 0.0, futures_style)
    rows = []
    for date, S in zip(DATES, path):
        T = np.busday_count(date.date(), expiry.date()) / TRADING_DAYS
        for K in strikes:
            for leg in ("call", "put"):
                symbol = f"{leg[0].upper()}{K:g}"
                price = tree_price_cv(S, K, T, r, SIGMA, q, tree_steps(T), leg)
                quoted = (symbol, date) not in unquoted
                rows.append(
                    {"date": date, "contractSymbol": symbol, "expiry": expiry, "strike": K,
                     "kind": leg, "exerciseType": "American", "multiplier": multiplier,
                     "underlyingTicker": security.split()[0], "underlyingSecurity": security,
                     "PX_BID": price - 0.01 if quoted else np.nan,
                     "PX_ASK": price + 0.01 if quoted else np.nan,
                     "PX_LAST": price if quoted else np.nan, "IVOL_MID": np.nan,
                     "VOLUME": np.nan, "OPEN_INT": np.nan}
                )  # fmt: skip
    # A long history before the window so the 3m historical vol exists.
    history = pd.Series(
        100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.02, 100))),
        index=pd.bdate_range(end="2026-10-16", periods=100),
    )
    close = pd.concat([history, pd.Series(path, index=DATES)])
    rates = pd.Series(RATE * 100, index=close.index)
    return pd.DataFrame(rows), {security: close}, rates


@pytest.mark.parametrize("kind", ["etf", "future"])
@pytest.mark.parametrize(
    "daily_move, hedged_sign", [(0.01, 1), (0.04, -1)], ids=["calm", "wild"]
)  # implied vol 30% prices a daily move of about 1.9%
def test_hedged_short_straddle_earns_theta_unless_moves_beat_implied(kind, daily_move, hedged_sign):
    security = "TEST US Equity" if kind == "etf" else "CLF7 Comdty"
    path = 100.0 * (1 + daily_move) ** np.arange(len(DATES))  # steady rally
    frame, closes, rates = _market(path, kind, security, 100.0)
    result = backtest(frame, closes, rates, kind, pd.DataFrame())
    total = result.summary.set_index("volMode").query("underlyingSecurity == 'Total'")
    implied = total.loc["implied"]

    assert result.straddles["strike"].tolist() == [100.0]
    assert np.sign(implied["hedgedPnl"]) == hedged_sign
    assert implied["unhedgedPnl"] < 0  # unhedged, the rally costs the short straddle
    if daily_move > 0.02:
        assert abs(implied["hedgedPnl"]) < 0.25 * abs(implied["unhedgedPnl"])
    # Marks are tree prices at a constant sigma: implied vol is flat, so vega explains nothing
    # and gamma and theta explain almost all of the hedged P&L.
    assert abs(implied["vegaPnl"]) < 1e-3
    assert abs(implied["residualPnl"]) < 0.1 * (abs(implied["gammaPnl"]) + implied["thetaPnl"])
    daily = result.daily[result.daily["volMode"] == "implied"]
    assert daily["callIV"].to_numpy() == pytest.approx(SIGMA, abs=1e-4)


@pytest.mark.parametrize("kind", ["etf", "future"])
def test_hedged_portfolio_is_self_financing(kind):
    security = "TEST US Equity" if kind == "etf" else "CLF7 Comdty"
    path = np.array([100.0, 98.5, 101.0, 99.0, 103.0])
    frame, closes, rates = _market(path, kind, security, 100.0)
    daily = backtest(frame, closes, rates, kind, pd.DataFrame()).daily
    for _, run in daily.groupby("volMode"):
        last = run.iloc[-1]
        shares = 0.0 if kind == "future" else last["hedgeUnits"] * last["S"]
        value = -last["value"] + shares + last["cash"]  # started at zero
        assert value == pytest.approx(run["hedgedPnl"].sum(), abs=1e-6)
        assert run["hedgeUnits"].to_numpy() == pytest.approx(100.0 * run["delta"].to_numpy())


def test_futures_style_hedge_pays_no_premium_and_is_self_financing():
    # The options are marked to market daily, like the futures hedge: cash starts at zero and
    # collects both variation margins, so the hedged portfolio is worth its cash.
    path = np.array([100.0, 98.5, 101.0, 99.0, 103.0])
    frame, closes, rates = _market(path, "future", "COG7 Comdty", 1000.0, futures_style=True)
    daily = backtest(frame, closes, rates, "future", futures_style=True).daily
    for _, run in daily.groupby("volMode"):
        assert run["cash"].iloc[0] == 0.0
        assert run["cash"].iloc[-1] == pytest.approx(run["hedgedPnl"].sum(), abs=1e-6)
    implied = daily[daily["volMode"] == "implied"]
    assert implied["callIV"].to_numpy() == pytest.approx(SIGMA, abs=1e-4)
    assert (implied["rho"] == 0.0).all()


def test_straddle_skips_strikes_not_quoted_every_day():
    path = np.array([100.0, 101.0, 102.0, 103.0, 104.0])
    frame, closes, _ = _market(path, "etf", "TEST US Equity", 100.0,
                               unquoted={("P100", DATES[2])})  # fmt: skip
    straddles = pick_straddles(frame, closes, "etf")
    assert straddles["strike"].tolist() == [95.0]  # 105 is as far; ties go to the lower
    assert straddles["listedAtmStrike"].tolist() == [100.0]


def test_single_leg_hedge_is_just_the_put():
    # legs=("put",): the position, value, Greeks and self-financing identity use the put alone.
    path = np.array([100.0, 98.5, 101.0, 99.0, 103.0])
    frame, closes, rates = _market(path, "future", "CLF7 Comdty", 100.0)
    result = backtest(frame, closes, rates, "future", pd.DataFrame(), legs=("put",))
    daily = result.daily[result.daily["volMode"] == "implied"]

    assert "put" in result.straddles.columns and "call" not in result.straddles.columns
    assert "putIV" in daily.columns and "callIV" not in daily.columns
    assert daily["value"].to_numpy() == pytest.approx(100.0 * daily["putPrice"].to_numpy())
    assert daily["hedgedPnl"].to_numpy() == pytest.approx(
        (daily["optionPnl"] + daily["hedgePnl"] + daily["interest"]).to_numpy()
    )
