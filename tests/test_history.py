import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from aoo.bbg import (
    OPTION_HIST_FIELDS,
    close_history_rows,
    contracts_in,
    in_expiry_months,
    near_atm,
    option_history_rows,
)
from aoo.data import folder_name, history_folders, load_history
from aoo.dates import exchange_holidays, trading_years
from aoo.pricing import (
    model_rates,
    parity_summary,
    price_group,
    trailing_dividend_yield,
    valid_quotes,
)
from scripts.price_history import surface_fit_overlap


def test_near_atm_keeps_four_strikes_each_side_for_calls_and_puts():
    rows = [
        {
            "underlyingTicker": "CLF7",
            "expiry": "2026-12-16",
            "underlyingPrice": 100,
            "strike": strike,
            "kind": kind,
        }
        for strike in range(90, 111)
        for kind in ("call", "put")
    ]
    selected = near_atm(pd.DataFrame(rows), n_strikes=4)

    assert sorted(selected["strike"].unique()) == list(range(96, 105))
    assert len(selected) == 18


def test_price_group_rejects_european_options():
    quotes = pd.DataFrame(
        [{"contractSymbol": "CLF7C 100 Comdty", "exerciseType": "European"}]
    )
    with pytest.raises(ValueError, match="You are valuing an European product!"):
        price_group(
            quotes,
            spot=100.0,
            rate=0.04,
            model_q=0.04,
            sigma=0.30,
            expiry=pd.Timestamp("2026-12-16"),
            date=pd.Timestamp("2026-10-19"),
            seed=0,
        )


def test_futures_use_zero_drift_underlying_and_etfs_use_dividend_yield():
    assert model_rates("future", rate=0.045, dividend_yield=0.0) == (0.045, 0.045)
    assert model_rates("etf", rate=0.045, dividend_yield=0.012) == (0.045, 0.012)


def test_futures_style_options_are_not_discounted():
    assert model_rates("future", 0.045, 0.0, futures_style=True) == (0.0, 0.0)
    with pytest.raises(ValueError):
        model_rates("etf", 0.045, 0.0, futures_style=True)


def test_time_to_expiry_counts_trading_days_only():
    # 2026-10-19 to 2026-12-16: 42 weekdays, less Thanksgiving (26 Nov) on the US exchanges.
    us = exchange_holidays("US", "2026-10-19", "2027-01-31")
    assert trading_years("2026-10-19", "2026-12-16", us) * 252 == pytest.approx(41)
    # To 2027-01-14 Christmas Day and New Year's Day (both Fridays) go too.
    assert trading_years("2026-10-19", "2027-01-14", us) * 252 == pytest.approx(60)
    # ICE Brent trades on US Thanksgiving and on Boxing Day (28 Dec in 2026), not on 25 Dec
    # or 1 Jan: 71 weekdays to 2027-01-26, less 2.
    ice = exchange_holidays("ICE", "2026-10-19", "2027-01-31")
    assert trading_years("2026-10-19", "2027-01-26", ice) * 252 == pytest.approx(69)


def _quote(bid, ask, last):
    return {"PX_BID": bid, "PX_ASK": ask, "PX_LAST": last, "IVOL_MID": 20, "VOLUME": 100,
            "OPEN_INT": 200}  # fmt: skip


def test_futures_settlement_prices_do_not_require_historical_bid_ask():
    result = valid_quotes(pd.DataFrame([_quote(None, None, 7.05)]), "future")

    assert len(result) == 1
    assert result.iloc[0]["marketReferencePrice"] == 7.05
    assert result.iloc[0]["marketReferenceSource"] == "PX_LAST"


def test_etf_quote_filter_uses_mid_and_caps_spread():
    result = valid_quotes(
        pd.DataFrame([_quote(9.0, 11.0, 10.0), _quote(5.0, 15.0, 10.0)]), "etf"
    )

    assert len(result) == 1
    assert result.iloc[0]["marketReferencePrice"] == 10.0
    assert result.iloc[0]["marketReferenceSource"] == "BID_ASK_MID"


def test_trailing_dividend_yield_excludes_splits_and_future_events():
    distributions = pd.DataFrame(
        [
            {"Ex-Date": "2026-01-15", "Declared Date": "2026-01-05", "Dividend Amount": 0.50,
             "Dividend Type": "Cash"},
            {"Ex-Date": "2026-09-10", "Declared Date": "2026-09-01", "Dividend Amount": 0.25,
             "Dividend Type": "Cash"},
            {"Ex-Date": "2026-10-22", "Declared Date": "2026-10-01", "Dividend Amount": 2.00,
             "Dividend Type": "Stock Split"},
            {"Ex-Date": "2026-11-15", "Declared Date": "2026-11-01", "Dividend Amount": 1.00,
             "Dividend Type": "Cash"},
        ]
    )  # fmt: skip

    assert trailing_dividend_yield(distributions, "2026-10-23", 100) == pytest.approx(
        0.0075
    )


def test_parity_bounds_with_q_equal_r_are_the_futures_option_bounds():
    # F = K = 100, r = 5%, T = 1: futures bounds are -4.88 < C - P < 4.88. C - P = -2 is inside
    # them but below the non-dividend lower bound S - K = 0.
    pair = pd.DataFrame(
        [
            {
                "expiry": "2027-01-15",
                "T": 1.0,
                "strike": 100.0,
                "kind": "call",
                "mid": 3.0,
            },
            {
                "expiry": "2027-01-15",
                "T": 1.0,
                "strike": 100.0,
                "kind": "put",
                "mid": 5.0,
            },
        ]
    )
    assert parity_summary(pair, 100.0, 0.05, q=0.05)["passed"].iloc[0] == 1
    assert parity_summary(pair, 100.0, 0.05)["passed"].iloc[0] == 0


@pytest.mark.parametrize("call, passed", [(7.0, 1), (7.01, 1), (7.03, 0)])
def test_futures_style_parity_is_an_equality_within_a_tick(call, passed):
    # r = q = 0: C - P = F - K = 2 exactly, up to price rounding.
    pair = pd.DataFrame(
        [
            {
                "expiry": "2027-01-15",
                "T": 0.25,
                "strike": 100.0,
                "kind": "call",
                "mid": call,
            },
            {
                "expiry": "2027-01-15",
                "T": 0.25,
                "strike": 100.0,
                "kind": "put",
                "mid": 5.0,
            },
        ]
    )
    assert parity_summary(pair, 102.0, 0.0, q=0.0)["passed"].iloc[0] == passed


def _smile(expiry, spot, strikes):
    return pd.DataFrame(
        {
            "expiry": pd.Timestamp(expiry),
            "strike": strikes,
            "underlyingPrice": spot,
            "modelIV": [0.30 + 0.01 * i for i in range(len(strikes))],
        }
    )


def test_surface_fit_uses_only_the_moneyness_range_every_expiry_covers():
    smiles = pd.concat(
        [
            _smile("2026-12-16", 100.0, [90, 95, 100, 105, 110]),
            _smile("2027-01-14", 50.0, [47.5, 50, 55, 60]),
        ]
    )
    fit = surface_fit_overlap(smiles, points=5)

    assert fit.index[0] == pytest.approx(0.95) and fit.index[-1] == pytest.approx(1.10)
    assert list(fit.columns) == sorted(smiles["expiry"].unique())
    assert fit.iloc[0, 0] == pytest.approx(
        0.31
    )  # K/S 0.95 on the first expiry: strike 95

    disjoint = pd.concat(
        [_smile("2026-12-16", 100.0, [90, 95]), _smile("2027-01-14", 100.0, [105, 110])]
    )
    assert surface_fit_overlap(disjoint).empty
    assert surface_fit_overlap(_smile("2026-12-16", 100.0, [90, 95, 100])).empty


# ---------------------------------------------------------------- pull transforms


def _contracts():
    return pd.DataFrame(
        [
            {"contractSymbol": f"CLF7{k} 80 Comdty", "expiry": "2026-12-16", "strike": 80.0,
             "kind": kind, "exerciseType": "American", "multiplier": 1000.0,
             "underlyingTicker": "CLF7", "contractSize": "REGULAR", "currency": "USD"}
            for k, kind in (("C", "call"), ("P", "put"))
        ]
    )  # fmt: skip


def test_option_history_rows_keep_every_contract_on_every_business_day():
    dates = pd.DatetimeIndex(["2026-10-19", "2026-10-21"], name="Date")
    histories = {
        "CLF7C 80 Comdty": pd.DataFrame({"PX_LAST": [5.0, 5.5]}, index=dates),
    }
    rows = option_history_rows(_contracts(), histories, "2026-10-19", "2026-10-23")

    assert list(rows.columns[:2]) == ["date", "contractSymbol"]
    assert list(rows.columns[-len(OPTION_HIST_FIELDS) :]) == OPTION_HIST_FIELDS
    assert len(rows) == 2 * 5  # two contracts x five business days
    call = rows[rows["kind"] == "call"].set_index("date")["PX_LAST"]
    assert call["2026-10-19"] == 5.0 and np.isnan(call["2026-10-20"])
    assert rows.loc[rows["kind"] == "put", OPTION_HIST_FIELDS].isna().all().all()


def test_contracts_in_recovers_the_contracts_a_saved_options_file_covers():
    rows = option_history_rows(_contracts(), {}, "2026-10-19", "2026-10-23")
    pd.testing.assert_frame_equal(contracts_in(rows), _contracts())


def test_close_history_rows_put_date_and_security_first():
    dates = pd.DatetimeIndex(["2026-10-19", "2026-10-20"], name="Date")
    histories = {
        "CLG7 Comdty": pd.DataFrame(
            {"PX_LAST": [71.0, 72.0], "OPEN_INT": [1, 2]}, index=dates
        ),
        "CLF7 Comdty": pd.DataFrame(
            {"PX_LAST": [70.0, 71.0], "OPEN_INT": [3, 4]}, index=dates
        ),
    }
    rows = close_history_rows(histories)

    assert list(rows.columns) == ["Date", "security", "PX_LAST", "OPEN_INT"]
    assert rows["security"].tolist() == ["CLF7 Comdty"] * 2 + ["CLG7 Comdty"] * 2


def test_in_expiry_months_filters_on_year_and_month():
    chain = pd.DataFrame(
        {"expiry": ["2026-11-17", "2026-12-16", "2027-01-14", "2027-02-17"]}
    )
    kept = in_expiry_months(chain, ["2026-12", "2027-01"])
    assert kept["expiry"].tolist() == ["2026-12-16", "2027-01-14"]


# ---------------------------------------------------------------- folder layout


def _write_folder(root, name):
    folder = root / name
    for sub in ("options", "history", "dividends"):
        (folder / sub).mkdir(parents=True)
    (folder / "meta.json").write_text(
        json.dumps({"start": "2026-10-19", "end": "2026-10-20"})
    )
    pd.DataFrame(
        {"Date": ["2026-10-19", "2026-10-20"] * 2,
         "security": ["CLF7 Comdty"] * 2 + ["CLG7 Comdty"] * 2,
         "PX_LAST": [70.0, 71.0, 72.0, None]}
    ).to_csv(folder / "history" / "WTI.csv", index=False)  # fmt: skip
    pd.DataFrame({"Date": ["2026-10-20", "2026-10-19"], "Close": [4.1, 4.0]}).to_csv(
        folder / "rate.csv", index=False
    )
    option_history_rows(_contracts(), {}, "2026-10-19", "2026-10-20").to_csv(
        folder / "options" / "WTI.csv", index=False
    )
    pd.DataFrame(columns=["Ex-Date", "Dividend Amount", "Dividend Type"]).to_csv(
        folder / "dividends" / "USO.csv", index=False
    )


def test_load_history_reads_the_latest_folder_by_default(tmp_path):
    assert (
        folder_name("2026-10-19", pd.Timestamp("2026-10-23")) == "2026-10-19_2026-10-23"
    )
    _write_folder(tmp_path, "2026-09-14_2026-09-18")
    _write_folder(tmp_path, "2026-10-19_2026-10-23")
    (tmp_path / "scratch").mkdir()
    assert history_folders(tmp_path) == [
        "2026-09-14_2026-09-18",
        "2026-10-19_2026-10-23",
    ]

    data = load_history(root=tmp_path)

    assert data["folder"].name == "2026-10-19_2026-10-23"
    assert set(data["closes"]) == {"CLF7 Comdty", "CLG7 Comdty"}
    assert data["closes"]["CLG7 Comdty"].tolist() == [72.0]  # missing close dropped
    assert data["rate"].index.is_monotonic_increasing
    assert pd.api.types.is_datetime64_any_dtype(data["options"]["WTI"]["expiry"])
    assert data["dividends"]["USO"].empty


# ---------------------------------------------------------------- workbook


def _history_run(val_date="2026-10-19", illustrative_date=None, with_hedge=True):
    """A small HistoryRun: two quotes on CLF7 on val_date, and a five-day hedge."""
    from aoo.report import DayRun, HistoryRun, Underlying
    from aoo.tree import tree_lattice
    from aoo.validation import dividend_call_lattice, validation_sections

    expiry, security = pd.Timestamp("2026-12-16"), "CLF7 Comdty"
    quotes = pd.DataFrame(
        [
            {"expiry": expiry, "underlyingSecurity": security, "underlyingPrice": 100.0,
             "T": 0.15, "kind": kind, "strike": strike, "bid": np.nan, "ask": np.nan,
             "marketReferencePrice": 5.0, "marketReferenceSource": "PX_LAST", "lsm": 5.0,
             "lsmSE": 0.02, "treeAmerican": 5.01, "europeanBenchmark": 4.99, "modelIV": 0.3,
             "marketIV": np.nan, "otm": otm, "delta": 0.5, "gamma": 0.03, "theta": -10.0,
             "vega": 15.0, "rho": -0.7}
            for kind, strike, otm in (("call", 100.0, True), ("put", 100.0, False))
        ]
    )  # fmt: skip
    day = DayRun(
        val_date=pd.Timestamp(val_date), rate=0.04, model_rate=0.04, cash_yield=0.0, q=0.04,
        underlyings=[Underlying(security, [expiry], 100.0,
                                {"6m": None, "3m": (0.3, 0.02), "1m": (0.25, 0.04)},
                                pd.Timestamp("2026-06-22"))],
        n_rows=10, n_near_atm=2, quotes=quotes, smile_quotes=quotes[quotes["otm"]],
        surface_fit=pd.DataFrame(),
        parity=pd.DataFrame({"expiry": [expiry], "pairs": [1], "passed": [1]}),
    )  # fmt: skip
    run = HistoryRun(
        product="WTI", description="test", kind="future", model="test",
        pulled_utc=pd.Timestamp("2026-12-01T20:00Z"), start=pd.Timestamp("2026-10-19"),
        end=pd.Timestamp("2026-10-23"), base_window="3m",
        window_days={"6m": 126, "3m": 63, "1m": 21}, n_strikes=4, lsm_paths=100,
        max_exercise_dates=50, n_steps=100, confirm_tolerance=0.01, max_spread=0.5,
        day=day, validation=validation_sections(), dividend_lattice=dividend_call_lattice(),
        illustrative_date=pd.Timestamp(illustrative_date or val_date),
        underlying_name="CLF7", contract="test", strike=100.0,
        lattice=tree_lattice(100, 100, 0.15, 0.04, 0.3, 0.04, 3, "put"),
        convergence=pd.DataFrame({"n": [10, 20], "tree_am_put": [5.0, 5.0],
                                  "tree_eu_call": [5.0, 5.0], "bs_call": [5.0, 5.0]}),
        benchmarks=[("Tree", 5.0), ("Black-76", 4.9)],
        lsm=pd.DataFrame({"paths": [100], "price": [5.0], "stderr": [0.1]}),
        exercise_dates=2, sample_paths=pd.DataFrame({1: [100.0, 101.0, 99.0]}, index=[0, 0.1, 0.15]),
    )  # fmt: skip
    if with_hedge:
        from test_greeks_hedge import _market

        from aoo.hedge import backtest

        frame, closes, rates = _market(np.array([100.0, 99.0, 101.0, 102.0, 100.5]), "future",
                                       security, 1000.0)  # fmt: skip
        run.hedge = backtest(frame, closes, rates, "future", legs=("put",))
    return run


def _inputs_row(ws, label):
    return next(r for r in range(1, ws.max_row + 1) if ws.cell(r, 2).value == label)


def test_workbook_prices_one_date_and_hedges_the_window(tmp_path):
    import re

    from openpyxl import load_workbook

    from aoo.report import SHEETS, write_report

    path = tmp_path / "wti.xlsx"
    write_report(path, _history_run())
    wb = load_workbook(path)

    (axis,) = (
        chart.x_axis.scaling
        for chart in wb["Monte Carlo"]._charts
        if chart.x_axis.scaling.logBase == 10
    )
    assert axis.min == 100

    assert wb.sheetnames == [
        "Inputs", "Quotes", "Smile", "Surface", "Hedge", "Tree", "Monte Carlo", "Validation",
    ]  # fmt: skip
    assert wb.sheetnames == SHEETS

    # One valuation date, shown on Inputs and linked from Quotes, Tree and Monte Carlo.
    inputs = wb["Inputs"]
    val_row = _inputs_row(inputs, "Valuation date")
    assert inputs.cell(val_row, 4).value == pd.Timestamp("2026-10-19")
    assert inputs.cell(
        _inputs_row(inputs, "Hedge backtest end"), 4
    ).value == pd.Timestamp("2026-10-23")
    assert (
        "2026-10-19 only" in inputs["B3"].value and "2026-10-23" in inputs["B3"].value
    )
    assert "2026-10-19" in wb["Quotes"]["B1"].value
    for name in ("Tree", "Monte Carlo"):
        assert wb[name]["C3"].value == f"='Inputs'!$D${val_row}"
    assert wb["Quotes"]["D5"].value.startswith("='Inputs'!")
    assert wb["Quotes"]["AA4"].value == "Rho (per 1%)"

    # Futures named by delivery month, not by the option's expiry month (Dec 2026).
    assert wb["Quotes"]["C5"].value == "CLF7 (Jan 2027 futures)"
    assert any(
        str(c.value).startswith("Underlying: CLF7 Comdty (Jan 2027 futures)")
        for c in inputs["B"]
    )

    # The Hedge sheet spans the whole window: one row per day and hedge vol.
    hedge_dates = {
        c.value for row in wb["Hedge"].iter_rows(min_col=4, max_col=4) for c in row
        if isinstance(c.value, datetime)
    }  # fmt: skip
    assert len(hedge_dates) == 5
    formulas = [c.value for row in wb["Hedge"].iter_rows() for c in row
                if isinstance(c.value, str) and c.value.startswith("=V")]  # fmt: skip
    assert formulas  # residual = hedged P&L minus the attribution, live in the sheet

    # Every cross-sheet reference names a sheet in the workbook; no #REF!.
    for ws in wb:
        for row in ws.iter_rows():
            for c in row:
                if isinstance(c.value, str) and c.value.startswith("="):
                    assert "#REF!" not in c.value
                    for sheet in re.findall(r"'([^']+)'!", c.value):
                        assert sheet in wb.sheetnames, (ws.title, c.coordinate, c.value)


def test_write_report_rejects_an_illustrative_put_on_another_date(tmp_path):
    from aoo.report import write_report

    run = _history_run("2026-10-19", illustrative_date="2026-10-23", with_hedge=False)
    with pytest.raises(
        ValueError, match="Tree and Monte Carlo must use the valuation date"
    ):
        write_report(tmp_path / "wti.xlsx", run)


@pytest.mark.parametrize(
    "security, near, label",
    [
        ("CLF7 Comdty", "2026-10-19", "CLF7 (Jan 2027 futures)"),
        ("CLG7 Comdty", "2026-10-19", "CLG7 (Feb 2027 futures)"),
        ("COF7 Comdty", "2026-10-19", "COF7 (Jan 2027 futures)"),
        ("CLZ6 Comdty", "2026-10-19", "CLZ6 (Dec 2026 futures)"),
        ("CLF0 Comdty", "2029-11-02", "CLF0 (Jan 2030 futures)"),
        ("BNO US Equity", "2026-10-19", "BNO"),
    ],
)
def test_futures_contracts_are_labelled_by_delivery_month(security, near, label):
    from aoo.report import contract_label

    assert contract_label(security, pd.Timestamp(near)) == label


def test_valuation_date_defaults_to_the_first_trading_date_and_must_have_quotes():
    from scripts.price_history import valuation_date

    frame = pd.DataFrame(
        {"date": pd.to_datetime(["2026-10-21", "2026-10-19", "2026-10-20"])}
    )
    assert valuation_date(frame, "WTI", None) == pd.Timestamp("2026-10-19")
    assert valuation_date(frame, "WTI", pd.Timestamp("2026-10-20")) == pd.Timestamp(
        "2026-10-20"
    )
    with pytest.raises(ValueError, match="2026-10-24 is not in WTI's option data"):
        valuation_date(frame, "WTI", pd.Timestamp("2026-10-24"))
