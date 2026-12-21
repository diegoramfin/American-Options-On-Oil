"""Excel workbook for one product: one day of pricing, and a hedge over the whole window.

Laid out like a bank pricing model, eight sheets in this order:

    Inputs, Quotes, Smile, Surface   priced on the single valuation date (val_date)
    Hedge                            delta hedge of a short ATM put, window start to end
    Tree, Monte Carlo                illustrative ATM put on the same val_date
    Validation                       reference cases, and checks on val_date's quotes

Each expiry has its own underlying: the ETF for USO and BNO, the futures contract the option
delivers into for WTI and Brent. K / S is always taken against that row's own underlying.
Futures contracts are labelled by their delivery month (CLF7 = Jan 2027 futures), which is
not the month the option on them expires.

Colour code, applied automatically by _value: blue = hard-coded input or value computed in
Python, black = formula, green = formula that links to another sheet. Grey = comment.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference, ScatterChart, Series, SurfaceChart3D
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from aoo.vol import TRADING_DAYS

NAVY, BLUE, BLACK, GREEN, GREY = "1F3864", "0000FF", "000000", "008000", "595959"
EXERCISE_FILL = PatternFill("solid", fgColor="F8CBAD")
PRICE = '#,##0.00;(#,##0.00);"-"'
PRECISE = "0.0000"
DIFF = '0.0000;(0.0000);"-"'
PCT = "0.00%"
RATIO = "0.000"
DATE = "yyyy-mm-dd"
COUNT = "#,##0"

HEADER_ROW = 4
SMILE_EXPIRIES = 3


@dataclass
class Underlying:
    """One underlying on one valuation date."""

    security: str  # e.g. "CLF7 Comdty" or "BNO US Equity"
    expiries: list[pd.Timestamp]  # option expiries written on it
    spot: float
    vols: dict[
        str, tuple[float, float] | None
    ]  # window -> (sigma, s.e.); None = too short
    history_start: pd.Timestamp


@dataclass
class DayRun:
    """Everything the Inputs, Quotes, Smile and Surface sheets show for the valuation date."""

    val_date: pd.Timestamp
    rate: float  # risk-free rate (the hedge's cash earns it)
    model_rate: (
        float  # rate in the pricers: the risk-free rate, or 0 if futures-style margined
    )
    cash_yield: float
    q: float
    underlyings: list[Underlying]
    n_rows: int  # option rows on this date in the target expiries
    n_near_atm: int  # rows within ATM +/- n strikes
    # expiry, underlyingSecurity, T, kind, strike, bid, ask, marketReferencePrice,
    # marketReferenceSource, lsm, lsmSE, treeAmerican, europeanBenchmark, modelIV, marketIV, otm
    quotes: pd.DataFrame
    smile_quotes: (
        pd.DataFrame
    )  # OTM quotes with an implied vol, sorted by expiry and strike
    surface_fit: (
        pd.DataFrame
    )  # implied vol, index K/S grid, columns expiries (may be empty)
    parity: pd.DataFrame  # expiry, pairs, passed


@dataclass
class HistoryRun:
    """One product: its pricing on one valuation date (day), the illustrative ATM put on that
    same date (Tree and Monte Carlo sheets), the hedge backtest over the whole window (start to
    end) and the validation cases."""

    product: str
    description: str  # e.g. "NYMEX WTI crude futures options"
    kind: str  # "future" or "etf"
    model: str  # e.g. "American LSM/CRR; Black-76 control"
    pulled_utc: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp
    base_window: str
    window_days: dict[str, int]
    n_strikes: int
    lsm_paths: int
    max_exercise_dates: int
    n_steps: int
    confirm_tolerance: float
    max_spread: float
    day: DayRun  # the valuation date's pricing
    validation: list
    dividend_lattice: list
    # Illustrative at-the-money put; must be on day.val_date.
    illustrative_date: pd.Timestamp
    underlying_name: str
    contract: str
    strike: float
    lattice: list
    convergence: pd.DataFrame
    benchmarks: list[tuple[str, float]]
    lsm: pd.DataFrame
    exercise_dates: int
    sample_paths: pd.DataFrame
    sources: dict[str, str] = field(default_factory=dict)  # input -> where it came from
    hedge: object = None  # aoo.hedge.HedgeResult; adds the Hedge sheet
    futures_style: bool = (
        False  # options marked to market daily, no premium (ICE Brent)
    )


INPUTS, QUOTES, SMILE, SURFACE = "Inputs", "Quotes", "Smile", "Surface"
HEDGE, TREE, MONTE_CARLO, VALIDATION = "Hedge", "Tree", "Monte Carlo", "Validation"
SHEETS = [INPUTS, QUOTES, SMILE, SURFACE, HEDGE, TREE, MONTE_CARLO, VALIDATION]


def write_report(path: Path, run: HistoryRun) -> None:
    """Write the eight sheets of SHEETS (Hedge only when run.hedge is set)."""
    day = run.day
    if pd.Timestamp(run.illustrative_date) != pd.Timestamp(day.val_date):
        raise ValueError(
            f"Illustrative put is on {run.illustrative_date:%Y-%m-%d} but the quotes are on "
            f"{day.val_date:%Y-%m-%d}; Tree and Monte Carlo must use the valuation date"
        )
    wb = Workbook()
    wb.remove(wb.active)
    refs = _inputs_sheet(wb, run, day)
    _quotes_sheet(wb, run, day, refs)
    _smile_sheet(wb, run, day, refs)
    _surface_sheet(wb, run, day, refs)
    if run.hedge is not None:
        _hedge_sheet(wb, run)
    _tree_sheet(wb, run, refs)
    _monte_carlo_sheet(wb, run, refs)
    _validation_sheet(wb, run)
    wb.save(path)


# ---------------------------------------------------------------- cell and chart helpers


def _sheet(wb, name, title, subtitle):
    ws = wb.create_sheet(name)
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 2
    _cell(ws, 1, 2, title).font = Font(bold=True, size=14)
    _cell(ws, 2, 2, subtitle).font = Font(italic=True, color=GREY)
    return ws


def _header(ws, row, col, labels):
    for i, label in enumerate(labels):
        cell = ws.cell(row, col + i, label)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor=NAVY)
        cell.alignment = Alignment(
            horizontal="left" if i == 0 else "center", wrap_text=True
        )


def _cell(ws, row, col, value, fmt=None, color=BLACK, bold=False):
    cell = ws.cell(row, col, value)
    cell.font = Font(color=color, bold=bold)
    if fmt:
        cell.number_format = fmt
    return cell


def _value(ws, row, col, value, fmt=None, bold=False):
    """A data cell, coloured by the model convention."""
    if isinstance(value, str) and value.startswith("="):
        color = GREEN if "!" in value else BLACK
    else:
        color = BLUE
    return _cell(ws, row, col, value, fmt, color, bold)


def _note(ws, row, text):
    _cell(ws, row, 2, text, color=GREY)


def _widths(ws, widths):
    for col, width in widths.items():
        ws.column_dimensions[col].width = width


def _scatter(title, x_title, y_title, x_format="General", y_format="General"):
    chart = ScatterChart()
    chart.title = title
    chart.x_axis.title, chart.y_axis.title = x_title, y_title
    chart.x_axis.number_format, chart.y_axis.number_format = x_format, y_format
    chart.x_axis.delete = chart.y_axis.delete = False
    chart.width, chart.height = 20, 11
    return chart


def _add_series(
    chart, ws, x_col, y_col, first, last, title, marker="circle", dash=None
):
    x = Reference(ws, min_col=x_col, min_row=first, max_row=last)
    y = Reference(ws, min_col=y_col, min_row=first, max_row=last)
    series = Series(y, x, title=title)
    series.marker.symbol = marker
    if dash:
        series.graphicalProperties.line.dashStyle = dash
    chart.series.append(series)
    return series


def _ref(sheet: str, cell: str) -> str:
    return f"'{sheet}'!{cell}"


def _short(security: str) -> str:
    return security.replace(" Comdty", "").replace(" US Equity", "")


FUTURES_MONTHS = dict(zip("FGHJKMNQUVXZ", range(1, 13)))
_FUTURES_TICKER = re.compile(r"^([A-Z]{1,3}?)([FGHJKMNQUVXZ])(\d{1,2})$")


def delivery_month(security: str, near: pd.Timestamp) -> pd.Timestamp | None:
    """Delivery month of a futures contract ('CLF7 Comdty' → 2027-01-01), or None for anything
    else. A one-digit year is the first year ending in that digit from a year before `near`."""
    if not security.endswith(" Comdty"):
        return None
    match = _FUTURES_TICKER.match(_short(security))
    if match is None:
        return None
    _, code, digits = match.groups()
    near = pd.Timestamp(near)
    if len(digits) == 2:
        year = 2000 + int(digits)
    else:
        year = near.year - near.year % 10 + int(digits)
        if year < near.year - 1:
            year += 10
    return pd.Timestamp(year=year, month=FUTURES_MONTHS[code], day=1)


def contract_label(security: str, near: pd.Timestamp) -> str:
    """'CLF7 (Jan 2027 futures)' for a futures contract; the bare ticker for an ETF."""
    month = delivery_month(security, near)
    short = _short(security)
    return short if month is None else f"{short} ({month:%b %Y} futures)"


# ---------------------------------------------------------------- per-day sheets


def _inputs_sheet(wb, run, day) -> dict[str, str]:
    """Write the Inputs sheet. Return absolute references other sheets use."""
    name = INPUTS
    ws = _sheet(
        wb,
        name,
        f"{run.product} American Option Pricing | {day.val_date:%Y-%m-%d}",
        f"{run.description} | Bloomberg daily history {run.start:%Y-%m-%d} to "
        f"{run.end:%Y-%m-%d} | {run.model} | U.S. Dollars",
    )
    _note(
        ws,
        3,
        f"Main pricing is on the valuation date {day.val_date:%Y-%m-%d} only (Inputs, Quotes, "
        f"Smile, Surface, Tree, Monte Carlo); the Hedge sheet spans {run.start:%Y-%m-%d} to "
        f"{run.end:%Y-%m-%d}.",
    )
    future = run.kind == "future"
    if run.futures_style:
        model_rows = [
            (
                "model_rate",
                "Rate used in the models",
                "r",
                day.model_rate,
                "0.000%",
                "Futures-style margining (ICE): no premium is paid and the option is marked to "
                "market daily, so nothing is discounted; the hedge's cash still earns the rate",
            ),
            (
                "q",
                "Model dividend yield",
                "q",
                "={model_rate}",
                "0.000%",
                "q = r = 0: the futures price is driftless; the European control is Black-76 "
                "without discounting",
            ),
        ]
    elif future:
        model_rows = [
            (
                "q",
                "Model dividend yield",
                "q",
                "={rate}",
                "0.000%",
                "q = r makes the futures price driftless; the European control is Black-76",
            )
        ]
    else:
        model_rows = [("q", "Model dividend yield", "q", "={cash_yield}", "0.000%",
                       "q = trailing 12-month cash distributions / spot")]  # fmt: skip
    sections = {
        "Report Scope": [
            ("val_date", "Valuation date", "t₀", day.val_date.to_pydatetime(), DATE,
             "Daily close; Inputs, Quotes, Smile, Surface, Tree and Monte Carlo price this "
             "day's quotes only"),
            ("hedge_start", "Hedge backtest start", "", run.start.to_pydatetime(), DATE,
             "Hedge sheet: the short ATM put is sold at this close"),
            ("hedge_end", "Hedge backtest end", "", run.end.to_pydatetime(), DATE,
             "Hedge sheet: delta rebalanced at every close up to this one"),
        ],
        "Market Inputs": [
            ("pulled", "Market data pulled", "", f"{run.pulled_utc:%Y-%m-%d %H:%M} UTC", None,
             "Bloomberg Desktop API pull of the daily history"),
            ("rate", "Risk-free rate", "r", day.rate, "0.000%",
             run.sources.get("rate", "USGG3M Index / 100, Bloomberg")),
            ("cash_yield", "Cash distribution yield", "", day.cash_yield, "0.000%",
             "Futures pay no distributions" if future
             else run.sources.get("dividends", "Bloomberg DVD_HIST_ALL; splits excluded")),
            *model_rows,
        ],
    }  # fmt: skip
    for u in day.underlyings:
        key = u.security
        expiries = ", ".join(f"{e:%Y-%m-%d}" for e in u.expiries)
        label = contract_label(key, day.val_date)
        rows = [
            (f"spot|{key}", f"{label} close", "S", u.spot, PRICE,
             f"{key} PX_LAST, Bloomberg; options expiring {expiries}"),
        ]  # fmt: skip
        for w, value in u.vols.items():
            n = run.window_days[w]
            if value is None:
                rows.append((f"vol_{w}|{key}", f"Volatility, {w} lookback", "σ", "n/a", None,
                             f"Needs {n} returns; history starts {u.history_start:%Y-%m-%d}"))  # fmt: skip
            else:
                sigma, err = value
                rows.append((f"vol_{w}|{key}", f"Volatility, {w} lookback", "σ", sigma, PCT,
                             f"± {err:.2%}; {n} daily log returns"))  # fmt: skip
        rows.append(
            (f"sigma|{key}", "Volatility used in the models", "σ",
             f"={{vol_{run.base_window}|{key}}}", PCT, f"{run.base_window} lookback")
        )  # fmt: skip
        month = delivery_month(key, day.val_date)
        heading = f"Underlying: {key}" + (
            f" ({month:%b %Y} futures)" if month is not None else ""
        )
        sections[heading] = rows
    last_quote = HEADER_ROW + len(day.quotes)
    sections["Model Settings"] = [
        ("lsm_paths", "LSM paths per expiry", "", run.lsm_paths, COUNT,
         "Main pricer: priced paths, shared by all strikes of an expiry; as many again fit "
         "the exercise rule"),
        ("max_dates", "LSM max exercise dates", "", run.max_exercise_dates, COUNT,
         "Daily exercise up to this cap; longer expiries are priced as Bermudan"),
        ("n_steps", "Tree time steps, minimum", "n", run.n_steps, COUNT,
         "One step per trading day, at least this many"),
        ("tolerance", "Confirmation tolerance", "", run.confirm_tolerance, PRICE,
         "Tree confirms LSM when |LSM − tree| ≤ 2 s.e. + this"),
        ("n_strikes", "Strikes kept each side of ATM", "", run.n_strikes, COUNT,
         "ATM = listed strike nearest the underlying, per expiry; calls and puts"),
        ("max_spread", "Max bid-ask spread kept", "", run.max_spread, "0%",
         "Futures options: daily settlement (PX_LAST), no bid/ask in history" if future
         else "Quotes with (ask − bid) / mid above this are dropped"),
    ]  # fmt: skip
    sections["Data Summary"] = [
        ("n_rows", "Option rows on this date", "", day.n_rows, COUNT,
         "Target expiries, contracts in the source chain"),
        ("n_near", f"Within ATM ±{run.n_strikes} strikes", "", day.n_near_atm, COUNT,
         "Before the quote filter"),
        ("n_used", "Quotes priced", "",
         f"=COUNT({_ref(QUOTES, f'G{HEADER_ROW + 1}:G{last_quote}')})", COUNT,
         "After the quote filter; see the Quotes sheet"),
    ]  # fmt: skip

    refs: dict[str, str] = {}
    row = HEADER_ROW
    for section, items in sections.items():
        _header(ws, row, 2, [section, "Symbol", "Value", "Source / Comment"])
        for key, label, symbol, value, fmt, comment in items:
            row += 1
            if isinstance(value, str) and value.startswith("="):
                value = value.format_map(refs)
            _cell(ws, row, 2, label)
            _cell(ws, row, 3, symbol).alignment = Alignment(horizontal="center")
            _value(ws, row, 4, value, fmt)
            _cell(ws, row, 5, comment, color="595959")
            refs[key] = f"$D${row}"
        row += 2
    _widths(ws, {"B": 38, "C": 8, "D": 14, "E": 66})
    # Local references for formulas on this sheet; sheet-qualified ones for the others.
    return {key: _ref(name, cell) for key, cell in refs.items()}


QUOTE_COLUMNS = [
    "Expiry", "Underlying", "S", "T (years)", "Type", "Strike", "K / S", "Bid", "Ask",
    "Market price", "Price source", "LSM (American)", "LSM s.e.", "Tree (American)",
    "European (BS / Black-76)", "LSM − Market", "LSM − Tree", "Tree confirms", "Implied Vol",
    "Bloomberg IV", "OTM", "Delta", "Gamma", "Vega (per vol pt)", "Theta (per day)",
    "Rho (per 1%)",
]  # fmt: skip


def _num(value):
    return None if pd.isna(value) else float(value)


def _quotes_sheet(wb, run, day, refs):
    ws = _sheet(
        wb,
        QUOTES,
        f"Option Quotes and Model Prices | {day.val_date:%Y-%m-%d}",
        f"{run.product} options within ATM ±{run.n_strikes} strikes | σ = {run.base_window} "
        "historical | main price: LSM; confirmation: tree with Black-Scholes control variate, "
        "confirmed within 2 s.e. + tolerance | "
        "implied vol on the tree | OTM = used in Smile and Surface | Greeks: tree at the model σ",
    )
    _header(ws, HEADER_ROW, 2, QUOTE_COLUMNS)
    for i, q in enumerate(day.quotes.itertuples(index=False)):
        r = HEADER_ROW + 1 + i
        has_mid = q.marketReferenceSource == "BID_ASK_MID"
        row = [  # columns B..AA, in QUOTE_COLUMNS order
            (q.expiry.to_pydatetime(), DATE),
            (contract_label(q.underlyingSecurity, day.val_date), None),
            (f"={refs[f'spot|{q.underlyingSecurity}']}", PRICE),
            (q.T, RATIO),
            (q.kind.capitalize(), None),
            (q.strike, PRICE),
            (f"=G{r}/D{r}", RATIO),
            (_num(q.bid), PRICE),
            (_num(q.ask), PRICE),
            (f"=(I{r}+J{r})/2" if has_mid else q.marketReferencePrice, PRICE),
            ("Bid/ask mid" if has_mid else "Settlement (PX_LAST)", None),
            (q.lsm, PRICE),
            (q.lsmSE, PRECISE),
            (q.treeAmerican, PRICE),
            (q.europeanBenchmark, PRICE),
            (f"=M{r}-K{r}", PRICE),
            (f"=M{r}-O{r}", PRICE),
            (f'=IF(ABS(R{r})<=2*N{r}+{refs["tolerance"]},"Yes","No")', None),
            (_num(q.modelIV), PCT),
            (_num(q.marketIV), PCT),
            (f'=IF(F{r}="Call",G{r}>=D{r},G{r}<D{r})', None),
            (q.delta, PRECISE),
            (q.gamma, PRECISE),
            (q.vega / 100, PRECISE),
            (q.theta / TRADING_DAYS, PRECISE),
            (q.rho / 100, PRECISE),
        ]
        for j, (value, fmt) in enumerate(row):
            _value(ws, r, 2 + j, value, fmt)
    last = HEADER_ROW + max(len(day.quotes), 1)
    ws.freeze_panes = f"C{HEADER_ROW + 1}"
    ws.auto_filter.ref = f"B{HEADER_ROW}:AA{last}"
    ws.row_dimensions[HEADER_ROW].height = 30
    _widths(
        ws,
        {get_column_letter(c): 12 for c in range(2, 28)} | {"C": 24, "L": 18, "P": 14},
    )


def _smile_sheet(wb, run, day, refs):
    ws = _sheet(
        wb,
        SMILE,
        f"Implied Volatility Smile | {day.val_date:%Y-%m-%d}",
        "OTM options (puts below the underlying, calls above) | K / S against each expiry's own "
        "underlying | dashed line = historical σ used in the models",
    )
    smile_quotes = day.smile_quotes
    if smile_quotes.empty:
        _note(
            ws, HEADER_ROW, "No out-of-the-money quote has an implied vol on this date."
        )
        return
    chart = _scatter(
        f"{run.product} implied vol smile, {day.val_date:%Y-%m-%d}",
        "K / S",
        "Implied vol",
        "0.00",
        "0%",
    )
    expiries = sorted(smile_quotes["expiry"].unique())[:SMILE_EXPIRIES]
    col, first = 2, HEADER_ROW + 2
    for expiry in expiries:
        smile = smile_quotes[smile_quotes["expiry"] == expiry]
        security = smile["underlyingSecurity"].iloc[0]
        label = f"{pd.Timestamp(expiry):%Y-%m-%d}"
        name = contract_label(security, day.val_date)
        _cell(ws, HEADER_ROW, col, f"Expiry {label} ({name})", bold=True)
        _header(ws, HEADER_ROW + 1, col, ["Strike", "K / S", "Implied Vol"])
        spot = refs[f"spot|{security}"]
        for i, (strike, iv) in enumerate(zip(smile["strike"], smile["modelIV"])):
            r = first + i
            _value(ws, r, col, strike, PRICE)
            _value(ws, r, col + 1, f"={get_column_letter(col)}{r}/{spot}", RATIO)
            _value(ws, r, col + 2, iv, PCT)
        _add_series(chart, ws, col + 1, col + 2, first, first + len(smile) - 1, label)
        col += 4

    # Historical sigma of each plotted underlying, flat across the plotted moneyness range.
    plotted = smile_quotes[smile_quotes["expiry"].isin(expiries)]
    moneyness = plotted["strike"] / plotted["underlyingPrice"]
    for security in plotted["underlyingSecurity"].unique():
        _cell(ws, HEADER_ROW, col, f"Reference {_short(security)}", bold=True)
        _header(ws, HEADER_ROW + 1, col, ["K / S", "Historical σ"])
        for i, x in enumerate((moneyness.min(), moneyness.max())):
            _value(ws, first + i, col, float(x), RATIO)
            _value(ws, first + i, col + 1, f"={refs[f'sigma|{security}']}", PCT)
        title = f"Historical σ {_short(security)} ({run.base_window})"
        _add_series(
            chart, ws, col, col + 1, first, first + 1, title, marker="none", dash="dash"
        )
        col += 3

    ws.add_chart(chart, f"{get_column_letter(col)}{HEADER_ROW}")
    _widths(ws, {get_column_letter(c): 11 for c in range(2, col)})


def _surface_sheet(wb, run, day, refs):
    ws = _sheet(
        wb,
        SURFACE,
        f"Implied Volatility Surface | {day.val_date:%Y-%m-%d}",
        "Left: OTM implied vol by strike and expiry, blank = no clean quote, green = low, "
        "red = high | Right: the same vols on a common K/S grid (the range every expiry covers)",
    )
    if day.smile_quotes.empty:
        _note(
            ws, HEADER_ROW, "No out-of-the-money quote has an implied vol on this date."
        )
        return
    grid = day.smile_quotes.pivot_table(
        index="strike", columns="expiry", values="modelIV"
    )
    maturities = day.quotes.groupby("expiry")["T"].first()
    securities = day.quotes.groupby("expiry")["underlyingSecurity"].first()
    _header(ws, HEADER_ROW, 2, ["Strike"] + [f"{e:%Y-%m-%d}" for e in grid.columns])
    _cell(ws, HEADER_ROW + 1, 2, "T (years)", bold=True)
    _cell(ws, HEADER_ROW + 2, 2, "Underlying S", bold=True)
    for j, expiry in enumerate(grid.columns):
        _value(ws, HEADER_ROW + 1, 3 + j, maturities[expiry], RATIO)
        _value(
            ws, HEADER_ROW + 2, 3 + j, f"={refs[f'spot|{securities[expiry]}']}", PRICE
        )

    first = HEADER_ROW + 3
    for i, (strike, ivs) in enumerate(grid.iterrows()):
        r = first + i
        _value(ws, r, 2, strike, PRICE)
        for j, iv in enumerate(ivs):
            if pd.notna(iv):
                _value(ws, r, 3 + j, iv, PCT)
    last_col = get_column_letter(2 + len(grid.columns))
    scale = ColorScaleRule(
        start_type="percentile", start_value=5, start_color="63BE7B",
        mid_type="percentile", mid_value=50, mid_color="FFEB84",
        end_type="percentile", end_value=95, end_color="F8696B",
    )  # fmt: skip
    ws.conditional_formatting.add(f"C{first}:{last_col}{first + len(grid) - 1}", scale)
    ws.freeze_panes = f"C{first}"
    _widths(ws, {get_column_letter(c): 11 for c in range(2, 3 + len(grid.columns))})

    fit = day.surface_fit
    col = 5 + len(grid.columns)
    if fit.empty or len(fit.columns) < 2:
        _note_at(ws, HEADER_ROW, col, "No K/S range is covered by two or more expiries; "
                 "no fitted surface on this date.")  # fmt: skip
        return
    # The chart reads the header row as series titles, so the fitted rows start right under it.
    _header(ws, HEADER_ROW, col, ["K / S"] + [f"{e:%Y-%m-%d}" for e in fit.columns])
    for i, (moneyness, ivs) in enumerate(fit.iterrows()):
        _value(ws, HEADER_ROW + 1 + i, col, moneyness, RATIO)
        for j, iv in enumerate(ivs):
            _value(ws, HEADER_ROW + 1 + i, col + 1 + j, iv, PCT)
    last = HEADER_ROW + len(fit)
    chart = SurfaceChart3D()
    chart.title = f"{run.product} implied vol surface, {day.val_date:%Y-%m-%d}"
    data = Reference(ws, min_col=col + 1, max_col=col + len(fit.columns), min_row=HEADER_ROW,
                     max_row=last)  # fmt: skip
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(
        Reference(ws, min_col=col, min_row=HEADER_ROW + 1, max_row=last)
    )
    chart.x_axis.title, chart.y_axis.title, chart.z_axis.title = (
        "K / S",
        "Implied vol",
        "Expiry",
    )
    chart.y_axis.number_format = "0%"
    chart.width, chart.height = 24, 14
    ws.add_chart(chart, f"{get_column_letter(col)}{last + 3}")
    _widths(
        ws, {get_column_letter(c): 11 for c in range(col, col + 1 + len(fit.columns))}
    )


def _note_at(ws, row, col, text):
    _cell(ws, row, col, text, color="595959")


# ---------------------------------------------------------------- hedge backtest

HEDGE_VOL_LABELS = {"implied": "Implied vol", "historical": "Historical σ"}
SUMMARY_COLUMNS = [
    ("Hedge vol", None), ("Expiry", DATE), ("Underlying", None), ("Premium received", PRICE),
    ("Realised vol", PCT), ("Avg implied vol", PCT), ("Avg hedge vol", PCT),
    ("Unhedged P&L", PRICE), ("Hedged P&L", PRICE), ("Option delta", PRICE), ("Hedge", PRICE),
    ("Gamma", PRICE), ("Theta", PRICE), ("Vega", PRICE), ("Interest", PRICE),
    ("Residual", PRICE),
]  # fmt: skip
SUMMARY_FIELDS = [
    "volMode", "expiry", "underlyingSecurity", "premium", "realizedVol", "avgImpliedVol",
    "avgHedgeVol", "unhedgedPnl", "hedgedPnl", "deltaPnl", "hedgePnl", "gammaPnl", "thetaPnl",
    "vegaPnl", "interest", "residualPnl",
]  # fmt: skip


def _hedge_sheet(wb, run):
    """Short ATM positions hedged daily: position, summary with attribution, chart, detail."""
    hedge = run.hedge
    legs = list(hedge.legs)
    position = "straddle" if legs == ["call", "put"] else legs[0]
    ws = _sheet(
        wb,
        HEDGE,
        f"Delta Hedge Backtest, Short ATM {position.title()}",
        f"{run.product} | sell 1 {' + '.join(legs)} at the {run.start:%Y-%m-%d} "
        f"close, hold to {run.end:%Y-%m-%d} | hedge daily at the close with the option's own "
        f"underlying, h = m × {position} delta | no trading costs; cash at the USGG3M rate | "
        f"USD per {position}"
        + (" | futures-style margined: no premium is paid, the options' daily change in value "
           "settles into cash" if run.futures_style else ""),
    )  # fmt: skip
    premium_label = "Option value at entry" if run.futures_style else "Premium received"
    row = HEADER_ROW
    _header(ws, row, 2, ["Expiry", "Underlying", "Strike", "Listed ATM strike", "S at entry",
                         *[leg.title() for leg in legs], "Multiplier m", premium_label])  # fmt: skip
    multiplier = {}
    for s in hedge.straddles.itertuples(index=False):
        row += 1
        premium = hedge.daily.loc[
            (hedge.daily["expiry"] == s.expiry) & (hedge.daily["volMode"] == "implied"),
            "value",
        ].iloc[0]
        values = [
            (s.expiry.to_pydatetime(), DATE),
            (contract_label(s.underlyingSecurity, run.start), None),
            (s.strike, PRICE), (s.listedAtmStrike, PRICE), (s.spot, PRICE),
            *[(getattr(s, leg), None) for leg in legs],
            (s.multiplier, COUNT), (premium, PRICE),
        ]  # fmt: skip
        for j, (value, fmt) in enumerate(values):
            _value(ws, row, 2 + j, value, fmt)
        multiplier[s.expiry] = f"${get_column_letter(7 + len(legs))}${row}"
    moved = hedge.straddles[
        hedge.straddles["strike"] != hedge.straddles["listedAtmStrike"]
    ]
    note = (
        "Strike = listed strike nearest S on entry among those with a valid market price on "
        "every day; "
        + (
            "differs from the listed ATM strike for "
            + ", ".join(f"{e:%Y-%m-%d}" for e in moved["expiry"])
            if len(moved)
            else "equal to the listed ATM strike for every expiry"
        )
        + "."
    )
    _note(ws, row + 1, note)
    delta_expr = " + ".join(f"{leg} delta" for leg in legs)
    direction = {
        ("put",): "a short put is long delta, so h = m × put delta is negative — the hedge "
        "is SHORT the underlying",
        ("call",): "a short call is short delta, so h = m × call delta is positive — the "
        "hedge is LONG the underlying",
    }.get(tuple(legs), f"h = m × ({delta_expr}); h < 0 is short, h > 0 is long")  # fmt: skip
    instrument = ", ".join(
        sorted(
            {
                contract_label(s.underlyingSecurity, run.start)
                for s in hedge.straddles.itertuples()
            }
        )  # fmt: skip
    )
    settle = (
        "the futures contract the option delivers into: it costs no cash to enter and its "
        "daily gain or loss settles into the cash account"
        if run.kind == "future"
        else "the ETF shares: bought and sold out of the cash account"
    )
    _note(
        ws,
        row + 2,
        f"How it works: {direction}. The hedge trades the option's own underlying, "
        f"{instrument} — {settle}. h is reset to the current delta at every close — daily "
        "rebalancing, not held fixed — and 'Hedge trade' is the day's adjustment. A short "
        "option is short gamma and short vega and earns theta, so the hedged P&L is "
        "approximately gamma + vega + theta.",
    )

    # Summary per hedge vol and expiry, with a total per hedge vol.
    row += 4
    top = row
    _header(ws, row, 2, [premium_label if label == "Premium received" else label
                         for label, _ in SUMMARY_COLUMNS])  # fmt: skip
    for s in hedge.summary.itertuples(index=False):
        row += 1
        total = s.underlyingSecurity == "Total"
        for j, (field_name, (_, fmt)) in enumerate(
            zip(SUMMARY_FIELDS, SUMMARY_COLUMNS)
        ):
            value = getattr(s, field_name)
            if field_name == "volMode":
                value = HEDGE_VOL_LABELS[value]
            elif field_name == "expiry":
                value = None if pd.isna(value) else value.to_pydatetime()
            elif field_name == "underlyingSecurity":
                value = "Total" if total else contract_label(value, run.start)
            elif isinstance(value, float) and pd.isna(value):
                value = None
            _value(ws, row, 2 + j, value, fmt, bold=total)
    ws.row_dimensions[top].height = 30
    _note(
        ws,
        row + 1,
        "Hedged P&L = option delta + hedge + gamma + theta + vega + interest + residual. Greeks "
        "of the previous close, at the hedge vol; vega uses the change in each leg's implied vol.",
    )
    _note(
        ws,
        row + 2,
        "Implied vol: hedge with each option's own implied vol (tree, from its market price). "
        f"Historical σ: hedge with the {run.base_window} historical vol the pricing models use.",
    )
    unsolved_cols = [f"{leg}IvSolved" for leg in legs]
    unsolved = (~hedge.daily[unsolved_cols]).to_numpy().sum() // len(legs)
    if unsolved:
        _note(ws, row + 3, f"{unsolved} leg-day(s) had no implied vol (price at or below what "
                           "the tree gives at any σ); the previous day's implied vol is used.")  # fmt: skip

    # Cumulative P&L of all expiries together, and the chart.
    row += 5
    chart_top = row
    _header(
        ws, row, 2, ["Date", "Unhedged", "Hedged, implied vol", "Hedged, historical σ"]
    )
    by_mode = {
        mode: group.groupby("date")[["hedgedPnl", "unhedgedPnl"]].sum().cumsum()
        for mode, group in hedge.daily.groupby("volMode")
    }
    dates = by_mode["implied"].index
    for i, date in enumerate(dates):
        r = row + 1 + i
        _value(ws, r, 2, pd.Timestamp(date).to_pydatetime(), DATE)
        _value(ws, r, 3, by_mode["implied"].loc[date, "unhedgedPnl"], PRICE)
        _value(ws, r, 4, by_mode["implied"].loc[date, "hedgedPnl"], PRICE)
        _value(ws, r, 5, by_mode["historical"].loc[date, "hedgedPnl"], PRICE)
    last = row + len(dates)
    chart = LineChart()
    chart.title = f"{run.product}: cumulative P&L of the short {position}"
    chart.y_axis.title, chart.x_axis.title = "USD", "Date"
    chart.y_axis.number_format = "#,##0"
    chart.x_axis.number_format = "mm-dd"
    chart.x_axis.delete = chart.y_axis.delete = False
    chart.add_data(Reference(ws, min_col=3, max_col=5, min_row=row, max_row=last),
                   titles_from_data=True)  # fmt: skip
    chart.set_categories(Reference(ws, min_col=2, min_row=row + 1, max_row=last))
    chart.width, chart.height = 20, 10
    ws.add_chart(chart, f"G{chart_top}")

    # Daily detail: one block per hedge vol and expiry. P&L over (previous close, this close].
    detail_cols = (
        ["Hedge vol", "Expiry", "Date", "S"]
        + [f"{leg.title()} {suffix}" for leg in legs
           for suffix in ("price", "implied vol", "σ used")]
        + ["Delta", "Gamma", "Theta (per day)", "Vega (per vol pt)", "Hedge h (units)",
           "Hedge trade", "Cash", "Option P&L", "Hedge P&L", "Interest", "Hedged P&L",
           "Cumulative hedged", "Unhedged P&L", "Cumulative unhedged", "Option delta P&L",
           "Gamma P&L", "Theta P&L", "Vega P&L", "Residual"]
    )  # fmt: skip
    col = {name: get_column_letter(2 + i) for i, name in enumerate(detail_cols)}
    cS, cHedge, cDelta, cGamma = (col[n] for n in
                                ("S", "Hedge h (units)", "Delta", "Gamma"))  # fmt: skip
    cOpt, cHedgePnl, cInt = (col[n] for n in ("Option P&L", "Hedge P&L", "Interest"))
    cHedged, cCumH = col["Hedged P&L"], col["Cumulative hedged"]
    cUnhedged, cCumU = col["Unhedged P&L"], col["Cumulative unhedged"]
    cDeltaPnl, cGammaPnl = col["Option delta P&L"], col["Gamma P&L"]
    cThetaPnl, cVegaPnl = col["Theta P&L"], col["Vega P&L"]
    price_cols = [col[f"{leg.title()} price"] for leg in legs]
    row = max(last, chart_top + 20) + 2
    _header(ws, row, 2, detail_cols)
    ws.row_dimensions[row].height = 30
    for (mode, expiry), block in hedge.daily.groupby(["volMode", "expiry"], sort=False):
        m = multiplier[expiry]
        for i, d in enumerate(block.itertuples(index=False)):
            row += 1
            r, p = row, row - 1
            first = i == 0
            now = "+".join(f"{c}{r}" for c in price_cols)
            prev = "+".join(f"{c}{p}" for c in price_cols)
            values = [
                (HEDGE_VOL_LABELS[mode], None), (expiry.to_pydatetime(), DATE),
                (d.date.to_pydatetime(), DATE), (d.S, PRICE),
                *[(getattr(d, f"{leg}{attr}"), fmt) for leg in legs
                  for attr, fmt in (("Price", PRICE), ("IV", PCT), ("Sigma", PCT))],
                (d.delta, PRECISE), (d.gamma, PRECISE),
                (d.theta / TRADING_DAYS, PRECISE), (d.vega / 100, PRECISE),
                (d.hedgeUnits, PRICE),
                (f"={cHedge}{r}" if first else f"={cHedge}{r}-{cHedge}{p}", PRICE),
                (d.cash, PRICE),
                (None if first else f"=-{m}*(({now})-({prev}))", PRICE),
                (None if first else f"={cHedge}{p}*({cS}{r}-{cS}{p})", PRICE),
                (None if first else d.interest, PRICE),
                (None if first else f"={cOpt}{r}+{cHedgePnl}{r}+{cInt}{r}", PRICE),
                (0.0 if first else f"={cCumH}{p}+{cHedged}{r}", PRICE),
                (None if first else d.unhedgedPnl, PRICE),
                (0.0 if first else f"={cCumU}{p}+{cUnhedged}{r}", PRICE),
                (None if first else f"=-{m}*{cDelta}{p}*({cS}{r}-{cS}{p})", PRICE),
                (None if first else f"=-0.5*{m}*{cGamma}{p}*({cS}{r}-{cS}{p})^2", PRICE),
                (None if first else d.thetaPnl, PRICE),
                (None if first else d.vegaPnl, PRICE),
                (None if first else f"={cHedged}{r}-({cDeltaPnl}{r}+{cHedgePnl}{r}"
                 f"+{cGammaPnl}{r}+{cThetaPnl}{r}+{cVegaPnl}{r}+{cInt}{r})", PRICE),
            ]  # fmt: skip
            for j, (value, fmt) in enumerate(values):
                _value(ws, r, 2 + j, value, fmt)
    _widths(ws, {get_column_letter(c): 13 for c in range(2, 2 + len(detail_cols))}
            | {get_column_letter(7 + i): 20 for i in range(len(legs))})  # fmt: skip


# ---------------------------------------------------------------- illustrative and shared sheets


def _valuation_date_note(ws, refs):
    """Row 3: the valuation date, linked to Inputs, so Tree and Monte Carlo show the date
    the Quotes sheet is priced on."""
    _cell(ws, 3, 2, "Valuation date", color=GREY)
    _value(ws, 3, 3, f"={refs['val_date']}", DATE)
    _cell(ws, 3, 4, "same date as Inputs and Quotes", color=GREY)


def _tree_sheet(wb, run, refs):
    n = len(run.lattice) - 1
    ws = _sheet(
        wb,
        TREE,
        "Binomial Tree (CRR), American Put",
        f"{run.contract} | lattice drawn with n = {n} time steps (Δt = T / n); shaded = early "
        "exercise is optimal | "
        f"quotes use one time step per trading day, at least {run.n_steps}",
    )
    _valuation_date_note(ws, refs)
    top = _lattice(ws, HEADER_ROW, run.lattice, "American put value")

    # Convergence in the number of steps.
    _header(
        ws,
        top,
        2,
        [
            "Time steps n (Δt = T / n)",
            "Tree American put",
            "Tree European call",
            "Black-Scholes call",
        ],
    )
    first = top + 1
    for i, (steps, am_put, eu_call, bs_call) in enumerate(
        run.convergence.itertuples(index=False)
    ):
        _value(ws, first + i, 2, steps, COUNT).alignment = Alignment(horizontal="left")
        _value(ws, first + i, 3, am_put, PRECISE)
        _value(ws, first + i, 4, eu_call, PRECISE)
        _value(ws, first + i, 5, bs_call, PRECISE)
    last = first + len(run.convergence) - 1
    chart = _scatter(
        "Tree price vs number of time steps n", "Time steps n", "Price", "0", "0.000"
    )
    _add_series(chart, ws, 2, 3, first, last, "Tree American put", marker="none")
    _add_series(chart, ws, 2, 4, first, last, "Tree European call", marker="none")
    _add_series(
        chart, ws, 2, 5, first, last, "Black-Scholes call", marker="none", dash="dash"
    )
    ws.add_chart(chart, f"G{top}")
    _widths(ws, {"B": 20} | {get_column_letter(c): 12 for c in range(3, 4 + n)})


def _monte_carlo_sheet(wb, run, refs):
    ws = _sheet(
        wb,
        MONTE_CARLO,
        "Longstaff-Schwartz Monte Carlo, American Put",
        f"{run.contract} | {run.exercise_dates} exercise dates | regression of discounted cash "
        "flow on 1, x, x², x³ with x = S / K, in-the-money paths only, fitted on as many "
        "separate paths; continuation at least the European value | Black-Scholes control "
        "variate",
    )
    _valuation_date_note(ws, refs)
    best = run.lsm.iloc[-1]
    row = HEADER_ROW
    _header(ws, row, 2, ["Method", "Price", "Std error", "Comment"])
    lsm_row = row + 1
    _cell(ws, lsm_row, 2, "Longstaff-Schwartz")
    _value(ws, lsm_row, 3, best["price"], PRECISE)
    _value(ws, lsm_row, 4, best["stderr"], PRECISE)
    _cell(ws, lsm_row, 5, f"{int(best['paths']):,} priced paths", color=GREY)
    for i, (label, price) in enumerate(run.benchmarks):
        _cell(ws, lsm_row + 1 + i, 2, label)
        _value(ws, lsm_row + 1 + i, 3, price, PRECISE)
    tree_row, bs_row = lsm_row + 1, lsm_row + 2
    _cell(ws, bs_row + 1, 2, "LSM − tree")
    _value(ws, bs_row + 1, 3, f"=C{lsm_row}-C{tree_row}", DIFF)
    agree = f'=IF(ABS(C{bs_row + 1})<=2*D{lsm_row},"Agree (within 2 s.e.)","Check")'
    _value(ws, bs_row + 1, 5, agree)
    _cell(ws, bs_row + 2, 2, "Early-exercise premium (tree − BS)")
    _value(ws, bs_row + 2, 3, f"=C{tree_row}-C{bs_row}", DIFF)

    # Convergence in the number of paths, with a ±2 standard error band.
    top = bs_row + 5
    _header(
        ws, top, 2, ["Paths", "LSM price", "Std error", "−2 s.e.", "+2 s.e.", "Tree"]
    )
    first = top + 1
    for i, (paths, price, stderr) in enumerate(run.lsm.itertuples(index=False)):
        r = first + i
        _value(ws, r, 2, paths, COUNT).alignment = Alignment(horizontal="left")
        _value(ws, r, 3, price, PRECISE)
        _value(ws, r, 4, stderr, PRECISE)
        _value(ws, r, 5, f"=C{r}-2*D{r}", PRECISE)
        _value(ws, r, 6, f"=C{r}+2*D{r}", PRECISE)
        _value(ws, r, 7, f"=$C${tree_row}", PRECISE)
    last = first + len(run.lsm) - 1
    chart = _scatter(
        "LSM price vs number of paths", "Paths (log scale)", "Price", "#,##0", "0.000"
    )
    chart.x_axis.scaling.logBase = 10
    chart.x_axis.scaling.min = run.lsm["paths"].min()
    _add_series(chart, ws, 2, 3, first, last, "LSM price")
    _add_series(chart, ws, 2, 5, first, last, "−2 s.e.", marker="none", dash="dash")
    _add_series(chart, ws, 2, 6, first, last, "+2 s.e.", marker="none", dash="dash")
    _add_series(chart, ws, 2, 7, first, last, "Tree", marker="none")
    ws.add_chart(chart, f"J{HEADER_ROW}")

    # Sample paths: chart first, data underneath.
    paths = run.sample_paths
    chart_row = last + 3
    data_top = chart_row + 24
    _header(
        ws,
        data_top,
        2,
        ["Time (years)"] + [f"Path {c}" for c in paths.columns] + ["Strike"],
    )
    for i, (t, values) in enumerate(paths.iterrows()):
        r = data_top + 1 + i
        _value(ws, r, 2, t, RATIO)
        for j, s in enumerate(values):
            _value(ws, r, 3 + j, s, PRICE)
        _value(ws, r, 3 + len(paths.columns), run.strike, PRICE)
    first, last = data_top + 1, data_top + len(paths)
    chart = _scatter(
        f"{len(paths.columns)} simulated {run.underlying_name} paths (risk-neutral GBM)",
        "Time (years)",
        run.underlying_name,
        "0.00",
    )
    for j in range(len(paths.columns)):
        _add_series(chart, ws, 2, 3 + j, first, last, f"Path {j + 1}", marker="none")
    _add_series(
        chart, ws, 2, 3 + len(paths.columns), first, last, "Strike", "none", "dash"
    )
    chart.legend = None
    ws.add_chart(chart, f"B{chart_row}")
    _widths(ws, {"B": 34, "C": 12, "D": 12, "E": 20, "F": 12, "G": 12})


def _validation_sheet(wb, run):
    ws = _sheet(
        wb,
        VALIDATION,
        "Model Validation",
        "Dummy data and textbook values (no market data), then LSM vs tree and put-call bounds "
        "on the valuation date's quotes | Difference = model − reference",
    )
    row = HEADER_ROW - 3
    for title, rows, note in run.validation:
        row += 3
        _header(ws, row, 2, [title, "Reference", "Model", "Difference"])
        for label, reference, model in rows:
            row += 1
            _cell(ws, row, 2, label)
            _value(ws, row, 3, reference, PRECISE)
            _value(ws, row, 4, model, PRECISE)
            _value(ws, row, 5, f"=D{row}-C{row}", DIFF)
        _note(ws, row + 1, note)

    row = _lattice(ws, row + 3, run.dividend_lattice, "American call value (dividend)")

    # LSM confirmed by the tree, counted live from the Quotes sheet.
    day = run.day
    last = HEADER_ROW + max(len(day.quotes), 1)
    expiries = _ref(QUOTES, f"$B${HEADER_ROW + 1}:$B${last}")
    confirms = _ref(QUOTES, f"$S${HEADER_ROW + 1}:$S${last}")
    rows = [
        (
            day.val_date,
            expiry,
            f"=COUNTIF({expiries},C{{row}})",
            f'=COUNTIFS({expiries},C{{row}},{confirms},"Yes")',
        )
        for expiry in sorted(day.quotes["expiry"].unique())
    ]
    title = "LSM confirmed by tree (2 s.e. + tolerance)"
    row = _pass_rate_table(ws, row, title, "Quotes", rows)
    _note(
        ws,
        row + 1,
        "Expect about 95% at 2 s.e. Strikes of one expiry share paths, so misses cluster "
        f"by expiry. Long expiries use at most {run.max_exercise_dates} exercise dates.",
    )

    rows = [
        (day.val_date, p.expiry, int(p.pairs), int(p.passed))
        for p in day.parity.itertuples(index=False)
    ]
    row = _pass_rate_table(
        ws, row + 3, "Put-call bounds on market prices", "Pairs", rows
    )
    _note(
        ws,
        row + 1,
        "Bounds: S·e^(−qT) − K ≤ C − P ≤ S − K·e^(−rT) (Hull), widened by one tick for "
        "price rounding; with q = r these are the futures-option bounds, and with r = q = 0 "
        "(futures-style) C − P = F − K. Failures usually mean stale or non-synchronous quotes.",
    )
    _widths(
        ws, {"B": 52, "C": 14, "D": 14, "E": 14, "F": 12, "G": 12, "H": 12, "I": 12}
    )


def _pass_rate_table(ws, row, title, count_label, rows):
    """Rows of (date, expiry, count, passed) with a pass-rate formula and a total row.
    Count and passed may be formulas containing {row}. Return the total row."""
    _header(ws, row, 2, [title, "Expiry", count_label, "Passed", "Pass rate"])
    first = row + 1
    for date, expiry, count, passed in rows:
        row += 1
        _value(
            ws, row, 2, pd.Timestamp(date).to_pydatetime(), DATE
        ).alignment = Alignment(horizontal="left")
        _value(ws, row, 3, pd.Timestamp(expiry).to_pydatetime(), DATE)
        for col, value in ((4, count), (5, passed)):
            _value(
                ws,
                row,
                col,
                value.format(row=row) if isinstance(value, str) else value,
                COUNT,
            )
        _value(ws, row, 6, f"=IF(D{row}=0,0,E{row}/D{row})", PCT)
    row += 1
    _cell(ws, row, 2, "Total", bold=True)
    _value(ws, row, 4, f"=SUM(D{first}:D{row - 1})", COUNT, bold=True)
    _value(ws, row, 5, f"=SUM(E{first}:E{row - 1})", COUNT, bold=True)
    _value(ws, row, 6, f"=IF(D{row}=0,0,E{row}/D{row})", PCT, bold=True)
    return row


def _lattice(ws, top, lattice, value_title):
    """Stock and option lattices, early-exercise nodes shaded. Return the row after them."""
    n = len(lattice) - 1
    for title, layer_index in (("Stock price", 0), (value_title, 1)):
        _header(ws, top, 2, [title] + [f"Step {i}" for i in range(n + 1)])
        for i, (_, _, exercised) in enumerate(lattice):
            for j, value in enumerate(lattice[i][layer_index]):
                # Up-moves go up the page: all-up node on the first row, all-down on the last.
                cell = _value(ws, top + 1 + n + i - 2 * j, 3 + i, value, PRICE)
                if layer_index == 1 and exercised[j]:
                    cell.fill = EXERCISE_FILL
        top += 2 * n + 3
    return top
