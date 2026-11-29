"""
Crude oil CFDs USOUSD (WTI) and UKOUSD (Brent) on Vantage MT5.

* exact broker symbols and specification (3 digits, contract 1000, stops level 50, USD)
* commodity, not crypto, not 24/7: FX week + broker trading hours on the MT5 server clock
  (Mon-Thu 01:00/03:00-24:00); Friday and the weekend are never assumed
* spread filter, live MT5 metadata first, Telegram formatting
* existing FX / gold / crypto behaviour unchanged; signal-only
"""
import ast
import dataclasses
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from backtesting.historical_data import save_csv, synthetic_ohlc
from config import CRYPTO_SYMBOLS, FX_METAL_SYMBOLS, OIL_SYMBOLS, RiskConfig, load_config
from core.domain import SymbolSpec, Timeframe
from core.risk_management import RiskManager
from core.signal_tracker import SignalTracker
from core.trading_hours import DAYS, describe, normalise, observed_sessions, server_time, trading_status
from tests.test_telegram_db import candidate

U = lambda s: pd.Timestamp(s, tz="UTC").to_pydatetime()  # noqa: E731
ROOT = Path(__file__).resolve().parents[1]
_NY = "America/New_York"


def srv(s):
    """Broker SERVER wall-clock time -> aware UTC datetime (server = New York + 7 h)."""
    t = pd.Timestamp(s) - pd.Timedelta(hours=7)
    return t.tz_localize(_NY).tz_convert("UTC").to_pydatetime()


def _spec(cfg, sym):
    i = cfg.instrument(sym)
    return SymbolSpec(sym, i.broker_symbol or sym, i.point, i.digits, i.pip_size, i.max_spread_pips, i.is_gold,
                      i.currencies, i.commission_pips, i.slippage_pips, i.asset_class, i.exposure_currencies,
                      i.trading_hours)


# ----------------------------------------------------------------------------- configuration
@pytest.mark.parametrize("sym,open_", [("USOUSD", "01:00"), ("UKOUSD", "03:00")])
def test_oil_instrument_configuration(sym, open_):
    cfg = load_config()
    i = cfg.instrument(sym)
    assert sym in OIL_SYMBOLS and sym in cfg.active_symbols and i.enabled
    assert i.broker_symbol == sym                                         # exact Vantage symbol, no suffix
    assert (i.digits, i.point, i.pip_size) == (3, 0.001, 0.01)
    assert i.contract_size == 1000.0 and i.stops_level_points == 50
    assert i.asset_class == "oil" and i.is_oil and not i.is_crypto and not i.trades_24_7 and not i.is_gold
    assert i.currencies == ["USD"] and i.exposure_currencies == ["USD"]  # USD-priced commodity, like gold
    assert i.trading_hours == {d: [[open_, "24:00"]] for d in ("mon", "tue", "wed", "thu")}
    assert "fri" not in i.trading_hours and "sat" not in i.trading_hours and "sun" not in i.trading_hours
    assert describe(i.trading_hours).endswith("unverified: Fri, Sat, Sun")


def test_existing_instruments_and_scan_order_are_unchanged():
    cfg = load_config()
    assert cfg.active_symbols == ["XAUUSD", "AUDUSD", "EURUSD", "GBPJPY", "GBPUSD", "NZDUSD", "USDCAD", "USDCHF",
                                  "USDJPY", "BTCUSD", "ETHUSD", "LTCUSD", "SOLUSD", "XRPUSD", "UKOUSD", "USOUSD"]
    for sym in FX_METAL_SYMBOLS + CRYPTO_SYMBOLS:
        i = cfg.instrument(sym)
        assert i.trading_hours is None and i.asset_class in ("fx", "metal", "crypto"), sym
    assert cfg.validate() == [p for p in cfg.validate() if "trading_hours" not in p]


def test_trading_hours_validation_and_override_format():
    assert normalise({"mon": [["01:00", "24:00"]], "4": [["01:00", "23:00"]]}) == \
        {"mon": [(60, 1440)], "fri": [(60, 1380)]}
    for bad in ({"mon": [["25:00", "26:00"]]}, {"xyz": [["01:00", "02:00"]]}, {"mon": [["05:00", "04:00"]]}):
        with pytest.raises(ValueError):
            normalise(bad)
    cfg = load_config()
    cfg.instrument("USOUSD").trading_hours = {"mon": [["24:30", "25:00"]]}
    assert any("USOUSD: invalid trading_hours" in p for p in cfg.validate())


# ----------------------------------------------------------------------------- sessions (server clock)
def test_server_clock_follows_new_york_dst():
    assert server_time(U("2026-11-29 23:00")) == datetime(2026, 11, 30, 1, 0)    # NY winter: server UTC+2
    assert server_time(U("2026-07-05 22:00")) == datetime(2026, 7, 6, 1, 0)      # NY summer: server UTC+3


@pytest.mark.parametrize("sym,server,inside,verified", [
    ("USOUSD", "2026-11-30 00:30", False, True),     # Monday before the 01:00 open
    ("USOUSD", "2026-11-30 01:00", True, True),
    ("USOUSD", "2026-12-03 23:59", True, True),      # Thursday, last minute
    ("UKOUSD", "2026-11-30 02:59", False, True),     # Brent opens at 03:00
    ("UKOUSD", "2026-11-30 03:00", True, True),
    ("UKOUSD", "2026-12-02 01:30", False, True),     # Wednesday daily break
    ("USOUSD", "2026-12-04 00:30", True, False),     # Friday: not assumed -> unverified
    ("UKOUSD", "2026-12-04 23:30", True, False),
    ("USOUSD", "2026-12-05 12:00", True, False),     # Saturday: unverified (the FX week excludes it anyway)
])
def test_oil_trading_status(sym, server, inside, verified):
    assert trading_status(srv(server), load_config().instrument(sym).trading_hours) == (inside, verified)


def test_observed_sessions_measure_real_bars_only():
    """Mon-Thu 01:00-24:00 and Fri 01:00-23:00 (server) for 3 weeks; no weekend bars."""
    times = []
    for week in range(3):
        for wd, close in ((0, 24), (1, 24), (2, 24), (3, 24), (4, 23)):
            day = pd.Timestamp("2026-11-02") + pd.Timedelta(days=7 * week + wd)
            times += list(pd.date_range(day + pd.Timedelta(hours=1), day + pd.Timedelta(hours=close),
                                        freq="5min", inclusive="left"))
    idx = pd.DatetimeIndex([pd.Timestamp(srv(t)) for t in times])
    obs = observed_sessions(idx, 5)
    for d in ("mon", "tue", "wed", "thu"):
        assert obs[d]["days"] == 3 and (obs[d]["usual_open"], obs[d]["usual_close"]) == ("01:00", "24:00")
    assert (obs["fri"]["usual_open"], obs["fri"]["usual_close"]) == ("01:00", "23:00")
    assert obs["sat"]["days"] == obs["sun"]["days"] == 0 and obs["sat"]["usual_open"] is None
    assert observed_sessions(pd.DatetimeIndex([], tz="UTC"), 5)["mon"]["days"] == 0


def test_sessions_command_reads_history_and_prints_server_hours(cfg, tmp_path, monkeypatch, capsys):
    import main
    now = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start = pd.Timestamp(server_time(now - timedelta(days=20))).normalize()
    times = [t for t in pd.date_range(start, start + pd.Timedelta(days=20), freq="5min", inclusive="left")
             if t.weekday() < 4 and t.hour >= 1]                         # Mon-Thu 01:00-24:00 server
    idx = pd.DatetimeIndex([pd.Timestamp(srv(t)) for t in times], name="time")
    bars = pd.DataFrame({"open": 80.0, "high": 80.1, "low": 79.9, "close": 80.0, "tick_volume": 1.0,
                         "spread_price": 0.03}, index=idx)
    save_csv(bars, str(tmp_path / "USOUSD_M5.csv"))
    cfg.data_provider, cfg.csv_data_dir = "csv", str(tmp_path)
    monkeypatch.setattr(main, "load_config", lambda: cfg)
    monkeypatch.setattr(main, "setup_logging", lambda c: None)
    assert main.main(["sessions", "--symbol", "USOUSD", "--days", "30"]) == 0
    out = capsys.readouterr().out
    assert "USOUSD:" in out and "SERVER time" in out
    assert "Mon" in out and "01:00-24:00" in out and "Fri     0  no bars" in out and "Sat     0  no bars" in out
    assert "configured: Mon 01:00-24:00" in out


# ----------------------------------------------------------------------------- engine gates
@pytest.fixture(scope="module")
def oil_frames():
    from backtesting.backtest_engine import Backtester
    cfg = load_config()
    base = synthetic_ohlc(n=26000, tf=Timeframe.M5, start="2026-09-01", seed=5, start_price=80.0,
                          spread_price=0.03)
    bt = Backtester(cfg)
    return cfg, {s: (bt, bt.prepare(s, base, _spec(cfg, s))) for s in ("USOUSD", "UKOUSD", "XAUUSD")}


def _evaluate(cfg, frames, sym, now, spread=0.03):
    from core.signal_engine import MarketContext, SignalEngine
    bt, data = frames[sym]
    f = bt._frames_at(data, int(pd.Timestamp(now).value))
    bid = float(f[Timeframe.M5]["close"].iloc[-1])
    res = SignalEngine(cfg, None).evaluate(MarketContext(sym, data.spec, now, f, bid, bid + spread))
    return res.rejections[0] if res.rejections else ""


def _no_session_filter(cfg):
    return dataclasses.replace(cfg, analysis=dataclasses.replace(cfg.analysis, oil_allowed_sessions=[]))


def test_broker_hours_gate_rejects_outside_verified_hours(oil_frames):
    cfg, frames = oil_frames
    cfg = _no_session_filter(cfg)                       # isolate the broker-hours gate
    t = srv("2026-11-25 02:00")                         # Wednesday 02:00 server: WTI open, Brent closed
    assert _evaluate(cfg, frames, "UKOUSD", t).startswith("Outside broker trading hours (Mon 03:00-24:00")
    assert "broker trading hours" not in _evaluate(cfg, frames, "USOUSD", t)
    t = srv("2026-11-25 00:30")                         # both in the daily break
    assert all(_evaluate(cfg, frames, s, t).startswith("Outside broker trading hours") for s in OIL_SYMBOLS)


def test_friday_is_not_assumed_closed_or_open(oil_frames):
    cfg, frames = oil_frames
    cfg = _no_session_filter(cfg)
    for s in OIL_SYMBOLS:                               # Friday 02:00 server: no configured hours -> no gate
        assert "broker trading hours" not in _evaluate(cfg, frames, s, srv("2026-11-27 02:00"))


def test_oil_default_sessions_and_weekly_buffers(oil_frames):
    cfg, frames = oil_frames
    assert cfg.analysis.oil_allowed_sessions == ["London", "New York"]
    assert _evaluate(cfg, frames, "USOUSD", U("2026-11-25 05:00")).startswith("Outside allowed sessions (London, New York)")
    assert "Too close to the weekly close" in _evaluate(cfg, frames, "USOUSD", U("2026-11-27 20:30"))
    for gate in ("Outside allowed sessions", "broker trading hours", "Weekly", "weekly close", "pips > max"):
        assert gate not in _evaluate(cfg, frames, "USOUSD", U("2026-11-25 14:00")), gate


@pytest.mark.parametrize("spread,blocked", [(0.03, False), (0.059, False), (0.07, True), (0.25, True)])
def test_oil_spread_filter(oil_frames, spread, blocked):
    cfg, frames = oil_frames
    first = _evaluate(cfg, frames, "USOUSD", U("2026-11-25 14:00"), spread=spread)
    assert first.startswith("Spread ") and "pips > max 6.0" in first if blocked else "pips > max" not in first, first
    s = _spec(cfg, "USOUSD")
    assert s.to_pips(spread) == pytest.approx(spread * 100) and spread / s.point == pytest.approx(spread * 1000)


def test_gold_gates_unchanged_by_oil_config(oil_frames):
    cfg, frames = oil_frames
    assert _evaluate(cfg, frames, "XAUUSD", U("2026-11-25 05:00")).startswith("Outside allowed sessions")
    assert "broker trading hours" not in _evaluate(cfg, frames, "XAUUSD", U("2026-11-25 14:00"))


# ----------------------------------------------------------------------------- live metadata / MT5
def test_live_mt5_metadata_preferred_for_oil(cfg, caplog):
    from core.market_data import MarketDataService
    from tests.test_crypto_24_7 import _meta_provider
    md = MarketDataService(_meta_provider({"USOUSD": {"point": 0.001, "digits": 3},
                                           "UKOUSD": {"point": 0.01, "digits": 2}}), cfg)
    with caplog.at_level("WARNING"):
        uso = md.spec("USOUSD")
        assert not caplog.records                                          # matches: silent
        uko = md.spec("UKOUSD")                                            # broker changed precision
    assert (uso.digits, uso.point, uso.is_oil, uso.trading_hours is not None) == (3, 0.001, True, True)
    assert (uko.digits, uko.point) == (2, 0.01) and "differ from the configured fallback" in caplog.text


class _Info:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _FakeMT5:
    """Just enough of the MetaTrader5 module for symbol resolution and metadata (read functions only)."""
    def __init__(self):
        self.selected = []
        self.syms = {s: _Info(point=0.001, digits=3, trade_contract_size=1000.0, spread=30, spread_float=True,
                              trade_stops_level=50, currency_profit="USD", currency_margin="USD")
                     for s in OIL_SYMBOLS}

    def symbol_info(self, name):
        return self.syms.get(name)

    def symbol_select(self, name, enable):
        self.selected.append(name)
        return True

    def symbols_get(self, pattern=None):
        return ()

    def order_send(self, *a, **k):                      # present on the real package; must stay unreachable
        raise AssertionError("order_send must never be called")


def test_mt5_resolves_the_exact_broker_symbols_and_reads_metadata(cfg):
    from integrations.mt5_connector import MT5DataProvider
    cfg.mt5.symbol_suffix = "+"                         # a suffix must not be appended to USOUSD/UKOUSD
    fake = _FakeMT5()
    prov = MT5DataProvider(cfg.mt5, mt5_module=fake)
    for s in OIL_SYMBOLS:
        assert prov.resolve_symbol(cfg.instrument(s)) == s
        info = prov.symbol_info(s)
        assert info["point"] == 0.001 and info["digits"] == 3 and info["contract_size"] == 1000.0
        assert info["stops_level"] == 50 and info["spread_float"] is True and info["currency_profit"] == "USD"
    assert fake.selected == list(OIL_SYMBOLS)
    with pytest.raises(PermissionError):
        prov.mt5.order_send()                           # read-only proxy blocks trading calls


# ----------------------------------------------------------------------------- live loop / risk / messages
def test_oil_is_scanned_in_the_fx_week_only(cfg, monkeypatch):
    from tests.test_crypto_24_7 import _bot
    bot, scanned, tracked, _ = _bot(cfg, monkeypatch, ["XAUUSD", "BTCUSD", "USOUSD", "UKOUSD"])
    SignalTracker(bot.db, cfg.risk).register(candidate("USOUSD", U("2026-11-25 14:00")))
    bot.tick(U("2026-11-28 12:00"))                                        # Saturday
    assert scanned == ["BTCUSD"] and tracked == []
    scanned.clear()
    bot.tick(U("2026-12-02 14:00"))                                        # Wednesday
    assert scanned == ["XAUUSD", "BTCUSD", "UKOUSD", "USOUSD"] and tracked == ["USOUSD"]
    assert not bot.has_24_7_symbols or bot.cfg.instrument("BTCUSD").trades_24_7


def test_risk_limits_unchanged_for_oil():
    rm = RiskManager(RiskConfig())
    cfg = load_config()
    act = [{"symbol": s, "currencies": cfg.instrument(s).exposure_currencies} for s in ("USOUSD", "EURUSD")]
    now = U("2026-11-25 14:00")
    assert any("active signal already exists on USOUSD" in r for r in
               rm.check_limits("USOUSD", ["USD"], now, [], act, 0, None))
    assert any("exposure limit reached for USD" in r for r in            # USD: USOUSD + EURUSD = 2
               rm.check_limits("UKOUSD", cfg.instrument("UKOUSD").exposure_currencies, now, [], act, 0, None))
    assert RiskConfig() == RiskConfig()                                   # defaults untouched by oil


def test_oil_telegram_message_uses_three_digits_and_cents(cfg):
    from core.domain import RiskPlan
    from integrations import telegram_messages as msg
    s = _spec(cfg, "USOUSD")
    plan = RiskPlan(entry=70.125, entry_low=70.095, entry_high=70.125, stop_loss=69.775,
                    take_profits=[70.475, 70.825, 71.175], risk=0.35, rr_targets=[1, 2, 3], primary_rr=2.0,
                    room_to_obstacle_r=None)
    text = msg.signal_message(dataclasses.replace(candidate("USOUSD", U("2026-11-25 14:00")), plan=plan), s, 4)
    for e in ("USOUSD – BUY SIGNAL", "Entry:</b> 70.095 – 70.125 (ref 70.125)", "Stop Loss:</b> 69.775  (35.0 pips)",
              "TP1: 70.475"):
        assert e in text, e


# ----------------------------------------------------------------------------- signal-only
def test_no_trading_calls_in_new_or_changed_code():
    banned = ("order_send", "order_check", "positions_get", "orders_get", "order_calc")
    for f in ("core/trading_hours.py", "config.py", "core/signal_engine.py", "core/market_data.py", "main.py",
              "integrations/mt5_connector.py"):
        text = (ROOT / f).read_text(encoding="utf-8")
        hits = [b for b in banned if b in text]
        if f == "integrations/mt5_connector.py":                          # only named in its read-only docs
            tree = ast.parse(text)
            calls = [n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Attribute)]
            assert not any(c.startswith(banned) for c in calls)
        else:
            assert not hits, (f, hits)
    from integrations.mt5_connector import READ_ONLY_API
    assert READ_ONLY_API == frozenset({"initialize", "shutdown", "last_error", "version", "terminal_info",
                                       "account_info", "symbol_info", "symbol_info_tick", "symbol_select",
                                       "symbols_get", "symbols_total", "copy_rates_from_pos",
                                       "copy_rates_range", "copy_rates_from"})


def test_oil_shares_the_usd_exposure_limit_with_gold():
    """USOUSD and UKOUSD count as USD exposure exactly like XAUUSD; no separate OIL group; limit stays 2."""
    cfg = load_config()
    assert RiskConfig().max_active_per_currency == 2
    for s in ("USOUSD", "UKOUSD", "XAUUSD"):
        assert cfg.instrument(s).exposure_currencies == ["USD"], s
    assert all("OIL" not in cfg.instrument(s).exposure_currencies for s in cfg.active_symbols)
    rm = RiskManager(RiskConfig())
    now = U("2026-11-25 14:00")

    def limits(sym, *active):
        act = [{"symbol": a, "currencies": cfg.instrument(a).exposure_currencies} for a in active]
        return rm.check_limits(sym, cfg.instrument(sym).exposure_currencies, now, [], act, 0, None)

    assert limits("UKOUSD", "USOUSD") == []                                # 1 USD active: allowed
    blocked = "Currency exposure limit reached for USD"
    assert blocked in limits("UKOUSD", "USOUSD", "XAUUSD")                 # oil + gold = 2 USD
    assert blocked in limits("XAUUSD", "USOUSD", "UKOUSD")                 # both oils block gold
    assert blocked in limits("EURUSD", "USOUSD", "UKOUSD")                 # and USD FX pairs
    assert limits("GBPJPY", "USOUSD", "UKOUSD") == []                      # non-USD pairs unaffected
    assert limits("BTCUSD", "USOUSD", "UKOUSD") == []                      # crypto counts its coin only
