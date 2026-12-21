"""Thin Bloomberg Desktop API (blpapi) client and the tables scripts/bloomberg_pull.py writes.

Needs a machine logged in to a Bloomberg Terminal (the Desktop API listens on localhost:8194)
and the blpapi package, which is not on PyPI:

    python -m pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi

blpapi is imported lazily so the rest of the project (and the tests) run without it.

Three request types, named after their Excel equivalents:
    bdh  HistoricalDataRequest: daily history, one table per security
    bdp  ReferenceDataRequest: current scalar fields, one row per security
    bds  ReferenceDataRequest: a bulk field (a table), e.g. OPT_CHAIN or DVD_HIST_ALL
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REFDATA = "//blp/refdata"
CHUNK = 200  # securities per ReferenceDataRequest; keeps each response a manageable size

# What we pull for each underlying. Generic futures (CL1, CO1) roll to the next contract at
# expiry; their history is the front-month series, not one contract. calendar: the exchange
# holidays left out of time to expiry (aoo.dates). futures_style: the options are marked to
# market daily and no premium is paid (ICE Brent product spec), so pricing does not discount.
# IMPORTANT TO NOTE THE KIND AS IT WILL DETERMINE THE PRICING APPROACH/CONVENTION

UNDERLYINGS = {
    "WTI": {"ticker": "CL1 Comdty", "kind": "future", "desc": "NYMEX WTI crude, front month",
            "calendar": "US", "futures_style": False},
    "BRENT": {"ticker": "CO1 Comdty", "kind": "future", "desc": "ICE Brent crude, front month",
              "calendar": "ICE", "futures_style": True},
    "USO": {"ticker": "USO US Equity", "kind": "etf", "desc": "United States Oil Fund (WTI)",
            "calendar": "US", "futures_style": False},
    "BNO": {"ticker": "BNO US Equity", "kind": "etf", "desc": "United States Brent Oil Fund",
            "calendar": "US", "futures_style": False},
}  # fmt: skip
RATE_TICKER = "USGG3M Index"  # 3-month Treasury yield, percent

HIST_FIELDS = ["PX_OPEN", "PX_HIGH", "PX_LOW", "PX_LAST", "PX_VOLUME"]
FUT_HIST_FIELDS = HIST_FIELDS + ["OPEN_INT"]

OPTION_FIELDS = [
    "OPT_PUT_CALL",
    "OPT_STRIKE_PX",
    "OPT_EXPIRE_DT",
    "OPT_EXER_TYP",  # American / European: check it before pricing as American Raises Val Error to Halt Pricing EU
    "OPT_CONT_SIZE",
    "OPT_UNDL_TICKER",
    "OPT_UNDL_PX",
    "PX_BID",
    "PX_ASK",
    "PX_LAST",
    "VOLUME",
    "OPEN_INT",
    "IVOL_MID",  # percent
]
OPTION_HIST_FIELDS = ["PX_BID", "PX_ASK", "PX_LAST", "IVOL_MID", "VOLUME", "OPEN_INT"]

# Option chain columns (the Yahoo Finance layout); bloomberg_pull.py picks contracts from them.
YAHOO_CHAIN_COLUMNS = [
    "contractSymbol",
    "lastTradeDate",
    "strike",
    "lastPrice",
    "bid",
    "ask",
    "change",
    "percentChange",
    "volume",
    "openInterest",
    "impliedVolatility",
    "inTheMoney",
    "contractSize",
    "currency",
    "expiry",
    "kind",
]


@dataclass
class FieldErrors:
    """Securities or fields Bloomberg refused. Logged into meta.json instead of failing the pull."""

    securities: dict[str, str] = field(default_factory=dict)
    fields: list[tuple[str, str, str]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "securities": self.securities,
            "fields": [{"security": s, "field": f, "message": m} for s, f, m in self.fields],
        }


def _bbg_date(d: dt.date | str) -> str:
    return pd.Timestamp(d).strftime("%Y%m%d")


def _element_value(element):
    """Python value of a blpapi element: scalars as-is, bulk (array) fields as list of dicts."""
    if element.isArray():
        rows = []
        for i in range(element.numValues()):
            row = element.getValueAsElement(i)
            rows.append({str(sub.name()): _element_value(sub) for sub in row.elements()})
        return rows
    if element.isNull():
        return None
    return element.getValue()


class Bloomberg:
    """One Desktop API session. Use as a context manager so the session always stops."""

    def __init__(self, host: str = "localhost", port: int = 8194, timeout_ms: int = 30_000):
        try:
            import blpapi
        except ImportError as exc:
            raise ImportError(
                "blpapi is not installed. On the Bloomberg machine run:\n  python -m pip install "
                "--index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi"
            ) from exc
        self._blpapi = blpapi
        self.timeout_ms = timeout_ms
        self.errors = FieldErrors()
        options = blpapi.SessionOptions()
        options.setServerHost(host)
        options.setServerPort(port)
        self._session = blpapi.Session(options)

    def __enter__(self) -> "Bloomberg":
        if not self._session.start():
            raise ConnectionError(
                "Could not start a Bloomberg session. Is the Terminal running and logged in on "
                "this machine (Desktop API on localhost:8194)?"
            )
        if not self._session.openService(REFDATA):
            raise ConnectionError(f"Could not open {REFDATA}")
        self._service = self._session.getService(REFDATA)
        return self

    def __exit__(self, *exc) -> None:
        self._session.stop()

    # ── plumbing ────────────────────────────────────────────────────────────────────────────
    def _send(self, request):
        """Send a request and yield every response message (partial and final)."""
        blpapi = self._blpapi
        self._session.sendRequest(request)
        while True:
            event = self._session.nextEvent(self.timeout_ms)
            kind = event.eventType()
            if kind == blpapi.Event.TIMEOUT:
                raise TimeoutError(f"No Bloomberg response within {self.timeout_ms / 1000:.0f} s")
            for msg in event:
                if msg.hasElement("responseError"):
                    raise RuntimeError(
                        f"Bloomberg request failed: {msg.getElement('responseError')}"
                    )
                if kind in (blpapi.Event.PARTIAL_RESPONSE, blpapi.Event.RESPONSE):
                    yield msg
            if kind == blpapi.Event.RESPONSE:
                return

    def _note_errors(self, sec_data, security: str) -> bool:
        """Record securityError / fieldExceptions. Returns False if the security failed."""
        if sec_data.hasElement("securityError"):
            err = sec_data.getElement("securityError")
            self.errors.securities[security] = err.getElementAsString("message")
            return False
        if sec_data.hasElement("fieldExceptions"):
            exc = sec_data.getElement("fieldExceptions")
            for i in range(exc.numValues()):
                e = exc.getValueAsElement(i)
                info = e.getElement("errorInfo")
                self.errors.fields.append(
                    (security, e.getElementAsString("fieldId"), info.getElementAsString("message"))
                )
        return True

    # ── requests ────────────────────────────────────────────────────────────────────────────
    def bdh(
        self, securities: list[str], fields: list[str], start, end=None
    ) -> dict[str, pd.DataFrame]:
        """Daily history. Prices are split-adjusted only (no dividend adjustment) and ignore
        the Terminal user's DPDF settings."""
        request = self._service.createRequest("HistoricalDataRequest")
        for s in securities:
            request.getElement("securities").appendValue(s)
        for f in fields:
            request.getElement("fields").appendValue(f)
        request.set("startDate", _bbg_date(start))
        request.set("endDate", _bbg_date(end or dt.date.today()))
        request.set("periodicitySelection", "DAILY")
        request.set("adjustmentFollowDPDF", False)
        request.set("adjustmentSplit", True)
        request.set("adjustmentNormal", False)
        request.set("adjustmentAbnormal", False)

        out: dict[str, list[dict]] = {}
        for msg in self._send(request):
            sec_data = msg.getElement("securityData")
            security = sec_data.getElementAsString("security")
            if not self._note_errors(sec_data, security):
                continue
            rows = _element_value(sec_data.getElement("fieldData"))
            out.setdefault(security, []).extend(rows)
        return {s: history_frame(rows, fields) for s, rows in out.items()}

    def bdp(self, securities: list[str], fields: list[str], overrides=None) -> pd.DataFrame:
        """Current values, one row per security (index), one column per field."""
        records = {}
        for start in range(0, len(securities), CHUNK):
            for security, values in self._reference(
                securities[start : start + CHUNK], fields, overrides
            ):
                records[security] = values
        return pd.DataFrame.from_dict(records, orient="index").reindex(columns=fields)

    def bds(self, security: str, bulk_field: str, overrides=None) -> pd.DataFrame:
        """One bulk field of one security as a table (empty if Bloomberg returns nothing)."""
        for _, values in self._reference([security], [bulk_field], overrides):
            return pd.DataFrame(values.get(bulk_field) or [])
        return pd.DataFrame()

    def _reference(self, securities, fields, overrides):
        request = self._service.createRequest("ReferenceDataRequest")
        for s in securities:
            request.getElement("securities").appendValue(s)
        for f in fields:
            request.getElement("fields").appendValue(f)
        for name, value in (overrides or {}).items():
            o = request.getElement("overrides").appendElement()
            o.setElement("fieldId", name)
            o.setElement("value", str(value))
        for msg in self._send(request):
            array = msg.getElement("securityData")
            for i in range(array.numValues()):
                sec_data = array.getValueAsElement(i)
                security = sec_data.getElementAsString("security")
                if not self._note_errors(sec_data, security):
                    continue
                fd = sec_data.getElement("fieldData")
                yield security, {str(e.name()): _element_value(e) for e in fd.elements()}


# ── pure transforms (no Bloomberg needed; covered by tests) ───────────────────────────────────
def history_frame(rows: list[dict], fields: list[str]) -> pd.DataFrame:
    """bdh rows [{'date': date, field: value, ...}] → DataFrame indexed by Date."""
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=fields, index=pd.DatetimeIndex([], name="Date"))
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").rename_axis("Date").sort_index().reindex(columns=fields)


def chain_tickers(chain: pd.DataFrame) -> list[str]:
    """OPT_CHAIN returns one column ('Security Description') of tickers like
    'BNO US 12/19/26 C30 Equity'. Take the first column whatever its exact name."""
    if chain.empty:
        return []
    return [t for t in chain.iloc[:, 0].astype(str) if t.strip()]


def to_yahoo_chain(options: pd.DataFrame, spot: float | None = None) -> pd.DataFrame:
    """bdp output on OPTION_FIELDS (index = option ticker) → Yahoo chains.csv columns, plus
    Bloomberg extras (exercise type, underlying ticker/price) on the right."""
    o = options.copy()
    kind = o["OPT_PUT_CALL"].astype(str).str.lower().str[0].map({"c": "call", "p": "put"})
    strike = pd.to_numeric(o["OPT_STRIKE_PX"], errors="coerce")
    undl = pd.to_numeric(o["OPT_UNDL_PX"], errors="coerce")
    if spot is not None:
        undl = undl.fillna(spot)
    itm = ((kind == "call") & (strike < undl)) | ((kind == "put") & (strike > undl))
    out = pd.DataFrame(
        {
            "contractSymbol": o.index.astype(str),
            "lastTradeDate": pd.NaT,
            "strike": strike,
            "lastPrice": pd.to_numeric(o["PX_LAST"], errors="coerce"),
            "bid": pd.to_numeric(o["PX_BID"], errors="coerce").fillna(0.0),
            "ask": pd.to_numeric(o["PX_ASK"], errors="coerce").fillna(0.0),
            "change": pd.NA,
            "percentChange": pd.NA,
            "volume": pd.to_numeric(o["VOLUME"], errors="coerce"),
            "openInterest": pd.to_numeric(o["OPEN_INT"], errors="coerce"),
            "impliedVolatility": pd.to_numeric(o["IVOL_MID"], errors="coerce") / 100,
            "inTheMoney": itm.to_numpy(),
            "contractSize": "REGULAR",
            "currency": "USD",
            "expiry": pd.to_datetime(o["OPT_EXPIRE_DT"]).dt.strftime("%Y-%m-%d"),
            "kind": kind,
            "exerciseType": o["OPT_EXER_TYP"],
            "multiplier": pd.to_numeric(o["OPT_CONT_SIZE"], errors="coerce"),
            "underlyingTicker": o["OPT_UNDL_TICKER"],
            "underlyingPrice": undl,
        }
    )
    out = out[out["kind"].notna() & out["strike"].notna()]
    return out.sort_values(["expiry", "kind", "strike"]).reset_index(drop=True)


OPTION_ID_COLUMNS = [
    "contractSymbol",
    "expiry",
    "strike",
    "kind",
    "exerciseType",
    "multiplier",
    "underlyingTicker",
    "contractSize",
    "currency",
]


def in_expiry_months(chain: pd.DataFrame, months: list[str]) -> pd.DataFrame:
    """Chain rows whose expiry falls in one of months ('YYYY-MM')."""
    return chain[pd.to_datetime(chain["expiry"]).dt.strftime("%Y-%m").isin(months)]


def option_history_rows(
    contracts: pd.DataFrame, histories: dict[str, pd.DataFrame], start, end
) -> pd.DataFrame:
    """bdh output per option ticker → one row per contract and business day in [start, end].

    Contracts with no Bloomberg row on a day keep that day with empty quote fields, so every
    requested contract appears for every day (the layout of options/<NAME>.csv).
    """
    days = pd.bdate_range(start, end, name="date")
    frames = []
    for contract in contracts.itertuples(index=False):
        quotes = histories.get(contract.contractSymbol)
        if quotes is None:
            quotes = pd.DataFrame(columns=OPTION_HIST_FIELDS, index=days)
        quotes = quotes.reindex(index=days, columns=OPTION_HIST_FIELDS)
        ids = {c: getattr(contract, c) for c in OPTION_ID_COLUMNS}
        frames.append(quotes.rename_axis("date").reset_index().assign(**ids))
    columns = ["date", *OPTION_ID_COLUMNS, *OPTION_HIST_FIELDS]
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)[columns]


def contracts_in(options: pd.DataFrame) -> pd.DataFrame:
    """The contracts an options/<NAME>.csv covers: one row each, OPTION_ID_COLUMNS only."""
    return options[OPTION_ID_COLUMNS].drop_duplicates("contractSymbol").reset_index(drop=True)


def close_history_rows(histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """bdh output per underlying security → history/<NAME>.csv rows (Date, security, fields)."""
    frames = [
        frame.reset_index().assign(security=security)
        for security, frame in sorted(histories.items())
    ]
    if not frames:
        return pd.DataFrame(columns=["Date", "security", "PX_LAST"])
    out = pd.concat(frames, ignore_index=True)
    return out[["Date", "security", *[c for c in out.columns if c not in ("Date", "security")]]]


def near_atm(chain: pd.DataFrame, n_strikes: int = 4) -> pd.DataFrame:
    """Options within n_strikes listed strikes of the at-the-money strike, per expiry.

    ATM is the listed strike closest to the underlying price. For each underlying contract and
    expiry this keeps up to 2 * n_strikes + 1 strikes (ATM, n below, n above), calls and puts
    both. Strikes are counted in that expiry's own strike list, so spacing can differ by expiry.
    Groups with no underlying price are dropped (ATM is undefined).
    """
    keep = []
    for _, group in chain.groupby(["underlyingTicker", "expiry"], dropna=False):
        spot = group["underlyingPrice"].dropna()
        if spot.empty:
            continue
        strikes = np.sort(group["strike"].unique())
        atm = int(np.abs(strikes - spot.iloc[0]).argmin())
        lo, hi = max(0, atm - n_strikes), min(len(strikes), atm + n_strikes + 1)
        keep.append(group[group["strike"].isin(strikes[lo:hi])])
    if not keep:
        return chain.iloc[0:0]
    return pd.concat(keep).sort_values(["expiry", "kind", "strike"])
