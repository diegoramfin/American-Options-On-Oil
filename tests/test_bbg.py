"""Bloomberg puller, tested offline against a fake blpapi (no Terminal needed).

The fake answers HistoricalDataRequest / ReferenceDataRequest with the message shapes the
real Desktop API sends, so the parsing, the Yahoo-compatible chain and the dated history folder
that scripts/bloomberg_pull.py writes are checked end to end. It cannot catch a wrong field mnemonic; the first real run will.
"""

import datetime as dt
import importlib
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from aoo.bbg import chain_tickers, history_frame, near_atm, to_yahoo_chain


# ── a minimal fake of the blpapi element / session API ────────────────────────────────────────
class El:
    def __init__(self, name, value):
        self._name, self._v = name, value

    def name(self):
        return self._name

    def isArray(self):
        return isinstance(self._v, list)

    def isNull(self):
        return self._v is None

    def numValues(self):
        return len(self._v)

    def getValueAsElement(self, i):
        return El(None, self._v[i])

    def getValue(self):
        return self._v

    def elements(self):
        return [El(k, v) for k, v in self._v.items()]

    def hasElement(self, k):
        return isinstance(self._v, dict) and k in self._v

    def getElement(self, k):
        return El(k, self._v[k])

    def getElementAsString(self, k):
        return str(self._v[k])


class Req:
    def __init__(self, kind):
        self.kind, self.params = kind, {}
        self.securities, self.fields, self.overrides = [], [], []

    def getElement(self, k):
        target = {"securities": self.securities, "fields": self.fields}.get(k)
        if target is not None:
            return types.SimpleNamespace(appendValue=target.append)
        return types.SimpleNamespace(appendElement=lambda: self._override())

    def _override(self):
        o = {}
        self.overrides.append(o)
        return types.SimpleNamespace(setElement=o.__setitem__)

    def set(self, k, v):
        self.params[k] = v


EXPIRY = dt.date(2027, 1, 15)
OPTIONS = {
    "BNO US 01/15/27 C30 Equity": ("Call", 30.0, 1.10, 1.20),
    "BNO US 01/15/27 P30 Equity": ("Put", 30.0, 0.90, 1.00),
    "BNO US 01/15/27 C35 Equity": ("Call", 35.0, 0.10, 0.15),
}


def history_rows(security, fields):
    days = pd.bdate_range("2026-08-03", "2026-12-01")
    base = 4.0 if security == "USGG3M Index" else 30.0
    return [{"date": d.date(), **{f: base + 0.01 * i for f in fields}} for i, d in enumerate(days)]


def reference(security, field):
    if field == "OPT_CHAIN":
        root = security.split()[0]
        if root == "BNO":
            return [{"Security Description": t} for t in OPTIONS]
        return [{"Security Description": f"{root} 01/15/27 C1 Comdty"}]
    if field == "FUT_CUR_GEN_TICKER":
        return security.replace("1 Comdty", "F7").replace("2 Comdty", "G7")
    if field == "DVD_HIST_ALL":
        return []
    if security in OPTIONS:
        pc, k, bid, ask = OPTIONS[security]
        return {"OPT_PUT_CALL": pc, "OPT_STRIKE_PX": k, "OPT_EXPIRE_DT": EXPIRY,
                "OPT_EXER_TYP": "American", "OPT_CONT_SIZE": 100.0,
                "OPT_UNDL_TICKER": "BNO", "OPT_UNDL_PX": 31.0, "PX_BID": bid, "PX_ASK": ask,
                "PX_LAST": (bid + ask) / 2, "VOLUME": 10.0, "OPEN_INT": 100.0,
                "IVOL_MID": 35.0}.get(field)  # fmt: skip
    return {"OPT_PUT_CALL": "Call", "OPT_STRIKE_PX": 70.0, "OPT_EXPIRE_DT": EXPIRY,
            "OPT_EXER_TYP": "American", "OPT_CONT_SIZE": 1000.0,
            "OPT_UNDL_TICKER": security.split()[0], "OPT_UNDL_PX": 68.0,
            "PX_BID": 1.0, "PX_ASK": 1.1}.get(field)  # fmt: skip


class Session:
    requests = []

    def __init__(self, options):
        self._queue = []

    def start(self):
        return True

    def openService(self, _):
        return True

    def getService(self, _):
        return types.SimpleNamespace(createRequest=Req)

    def stop(self):
        pass

    def sendRequest(self, req):
        Session.requests.append(req)
        if req.kind == "HistoricalDataRequest":  # one partial message per security
            msgs = [{"securityData": {"security": s, "fieldData": history_rows(s, req.fields)}}
                    for s in req.securities]  # fmt: skip
        else:
            data = []
            for s in req.securities:
                fd = {f: v for f in req.fields if (v := reference(s, f)) is not None}
                data.append({"security": s, "fieldData": fd})
            msgs = [{"securityData": data}]
        self._queue = [("PARTIAL", m) for m in msgs[:-1]] + [("RESPONSE", msgs[-1])]

    def nextEvent(self, _timeout):
        kind, msg = self._queue.pop(0)
        if self._queue:
            kind = "PARTIAL"
        return _Event(kind, El(None, msg))


class _Event:
    def __init__(self, kind, msg):
        self.kind, self.msg = kind, msg

    def eventType(self):
        return self.kind

    def __iter__(self):
        return iter([self.msg])


@pytest.fixture
def fake_blpapi(monkeypatch):
    mod = types.ModuleType("blpapi")
    mod.SessionOptions = lambda: types.SimpleNamespace(setServerHost=id, setServerPort=id)
    mod.Session = Session
    mod.Event = types.SimpleNamespace(
        TIMEOUT="TIMEOUT", PARTIAL_RESPONSE="PARTIAL", RESPONSE="RESPONSE"
    )
    monkeypatch.setitem(sys.modules, "blpapi", mod)
    Session.requests = []
    return mod


# ── tests ────────────────────────────────────────────────────────────────────────────────────
def test_pure_transforms():
    frame = history_frame([{"date": dt.date(2026, 1, 2), "PX_LAST": 1.0}], ["PX_LAST", "PX_VOLUME"])
    assert list(frame.columns) == ["PX_LAST", "PX_VOLUME"] and frame.index.name == "Date"
    assert chain_tickers(pd.DataFrame({"Security Description": ["A", " ", "B"]})) == ["A", "B"]
    assert chain_tickers(pd.DataFrame()) == []


def test_near_atm_counts_listed_strikes_per_expiry():
    rows = []
    for expiry, strikes in (("2027-01-15", range(20, 41)), ("2027-03-19", range(20, 41, 5))):
        for k in strikes:
            for kind in ("call", "put"):
                rows.append({"underlyingTicker": "BNO", "underlyingPrice": 30.4,
                             "expiry": expiry, "kind": kind, "strike": float(k)})  # fmt: skip
    rows.append({"underlyingTicker": "X", "underlyingPrice": None, "expiry": "2027-01-15",
                 "kind": "call", "strike": 30.0})  # fmt: skip
    kept = near_atm(pd.DataFrame(rows), 4)
    by_expiry = kept.groupby("expiry")["strike"].unique()
    assert sorted(by_expiry["2027-01-15"]) == list(range(26, 35))  # ATM 30, 26..34
    assert sorted(by_expiry["2027-03-19"]) == [20, 25, 30, 35, 40]  # only 2 listed on each side
    assert len(kept) == 2 * (9 + 5) and "X" not in set(kept["underlyingTicker"])


def test_bdh_and_bdp_parse(fake_blpapi):
    from aoo.bbg import Bloomberg

    with Bloomberg() as bbg:
        hist = bbg.bdh(["BNO US Equity", "USO US Equity"], ["PX_LAST"], "2026-08-01")
        ref = bbg.bdp(list(OPTIONS), ["PX_BID", "PX_ASK"])
    assert set(hist) == {"BNO US Equity", "USO US Equity"}
    assert hist["BNO US Equity"].index.is_monotonic_increasing
    assert ref.loc["BNO US 01/15/27 P30 Equity", "PX_ASK"] == 1.00
    req = Session.requests[0].params
    assert req["adjustmentSplit"] is True and req["adjustmentNormal"] is False


def test_chain_matches_yahoo_schema(fake_blpapi):
    from aoo.bbg import OPTION_FIELDS, YAHOO_CHAIN_COLUMNS, Bloomberg

    with Bloomberg() as bbg:
        chain = to_yahoo_chain(bbg.bdp(list(OPTIONS), OPTION_FIELDS))
    assert list(chain.columns[: len(YAHOO_CHAIN_COLUMNS)]) == YAHOO_CHAIN_COLUMNS
    assert set(chain["kind"]) == {"call", "put"}
    assert chain["impliedVolatility"].eq(0.35).all()
    itm = chain.set_index("contractSymbol")["inTheMoney"]
    assert itm["BNO US 01/15/27 C30 Equity"] and not itm["BNO US 01/15/27 C35 Equity"]


def test_full_pull_writes_loadable_history_folder(fake_blpapi, tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    pull = importlib.import_module("bloomberg_pull")
    from aoo.data import load_history

    monkeypatch.setattr(pull, "DATA_DIR", tmp_path)
    window = ["--start", "2026-11-02", "--end", "2026-11-06", "--expiry-months", "2027-01"]
    monkeypatch.setattr(sys, "argv", ["bloomberg_pull.py", *window])
    pull.main()

    out = tmp_path / "2026-11-02_2026-11-06"
    assert (out / "meta.json").exists() and (out / "rate.csv").exists()
    assert not out.with_name(out.name + ".partial").exists()
    for name in ("WTI", "BRENT", "USO", "BNO"):
        assert (out / "options" / f"{name}.csv").exists()
        assert (out / "history" / f"{name}.csv").exists()
    assert (out / "dividends" / "BNO.csv").exists()

    hist = load_history(root=tmp_path)  # latest folder = the one just written
    assert hist["folder"] == out
    assert hist["meta"]["expiry_months"] == ["2027-01"]

    wti = hist["options"]["WTI"]
    assert set(wti["contractSymbol"].str[:4]) == {"CLF7", "CLG7"}  # two futures months
    assert {"CLF7 Comdty", "CLG7 Comdty"} <= set(hist["closes"])  # closes per futures contract

    bno = hist["options"]["BNO"]
    days = pd.bdate_range("2026-11-02", "2026-11-06")
    assert set(bno["contractSymbol"]) == set(OPTIONS)
    assert len(bno) == len(OPTIONS) * len(days)  # every contract on every business day
    assert set(bno["date"]) == set(days)
    assert hist["closes"]["BNO US Equity"].index.is_monotonic_increasing
    assert hist["rate"].iloc[-1] > 0

    # Re-pull the saved contracts over the existing folder.
    redo = [*window, "--contracts-from", out.name, "--force"]
    monkeypatch.setattr(sys, "argv", ["bloomberg_pull.py", *redo])
    pull.main()
    again = load_history(root=tmp_path)
    assert again["meta"]["contracts_from"] == out.name
    assert set(again["options"]["BNO"]["contractSymbol"]) == set(OPTIONS)
    assert not out.with_name(out.name + ".old").exists()
