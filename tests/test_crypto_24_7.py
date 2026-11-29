"""
Crypto (24/7) support and the removal of the global active-signal cap.

* the 9 FX/gold instruments are unchanged; BTCUSD, ETHUSD, SOLUSD, XRPUSD, LTCUSD are added
* crypto is scanned and tracked every day (weekends included); FX/gold keep the FX week
* no global and no crypto-specific active-signal count limit; one active signal per symbol, currency
  exposure, daily limits, consecutive losses and cooldown are still enforced
* weekend daily reports (when crypto is enabled) and a database backup every day
* Time Machine: weekends are real trading time for crypto; missing bars are never fabricated
"""
import ast
import dataclasses
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtesting import timemachine_odds as tm
from backtesting.historical_data import resample, synthetic_ohlc
from config import CRYPTO_SYMBOLS, FX_METAL_SYMBOLS, RiskConfig, load_config
from core.domain import Direction, SymbolSpec, Timeframe
from core.risk_management import RiskManager
from core.sessions import is_market_open, primary_session_for, session_label_for
from core.signal_tracker import SignalTracker
from database.backup import list_backups
from tests.test_telegram_db import candidate

U = lambda s: pd.Timestamp(s, tz="UTC").to_pydatetime()  # noqa: E731
SAT, SUN, WED = U("2026-11-28 10:00"), U("2026-11-29 10:00"), U("2026-11-25 10:00")
FRI_LATE = U("2026-11-27 20:30")          # 15:30 New York: inside NY session, < 120 min to the weekly close
ROOT = Path(__file__).resolve().parents[1]


def _spec(cfg, sym):
    i = cfg.instrument(sym)
    return SymbolSpec(sym, sym, i.point, i.digits, i.pip_size, i.max_spread_pips, i.is_gold, i.currencies,
                      i.commission_pips, i.slippage_pips, i.asset_class, i.exposure_currencies)


# ----------------------------------------------------------------------------- instruments
def test_fx_and_gold_instruments_are_unchanged():
    cfg = load_config()
    expected = {   # symbol: (point, digits, pip, max spread, commission, slippage, is_gold, priority)
        "XAUUSD": (0.01, 2, 0.10, 4.0, 0.7, 0.5, True, 0), "EURUSD": (0.00001, 5, 0.0001, 2.0, 0.7, 0.2, False, 1),
        "GBPUSD": (0.00001, 5, 0.0001, 2.5, 0.7, 0.2, False, 1), "USDJPY": (0.001, 3, 0.01, 2.0, 0.7, 0.2, False, 1),
        "GBPJPY": (0.001, 3, 0.01, 4.0, 0.7, 0.3, False, 1), "AUDUSD": (0.00001, 5, 0.0001, 2.0, 0.7, 0.2, False, 1),
        "NZDUSD": (0.00001, 5, 0.0001, 2.5, 0.7, 0.2, False, 1), "USDCAD": (0.00001, 5, 0.0001, 2.5, 0.7, 0.2, False, 1),
        "USDCHF": (0.00001, 5, 0.0001, 2.5, 0.7, 0.2, False, 1)}
    assert set(FX_METAL_SYMBOLS) == set(expected)
    for sym, values in expected.items():
        i = cfg.instrument(sym)
        assert (i.point, i.digits, i.pip_size, i.max_spread_pips, i.commission_pips, i.slippage_pips, i.is_gold,
                i.priority) == values, sym
        assert not i.trades_24_7 and i.asset_class == ("metal" if sym == "XAUUSD" else "fx")
        assert i.exposure_currencies == i.currencies                      # FX/gold exposure unchanged
    assert cfg.instrument("XAUUSD").currencies == ["USD"] and cfg.instrument("GBPJPY").currencies == ["GBP", "JPY"]
    assert cfg.active_symbols[:9] == ["XAUUSD", "AUDUSD", "EURUSD", "GBPJPY", "GBPUSD", "NZDUSD", "USDCAD",
                                      "USDCHF", "USDJPY"]                 # FX/gold still scanned first, same order


def test_crypto_instruments_are_added_and_trade_24_7():
    cfg = load_config()
    assert CRYPTO_SYMBOLS == ("BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD", "LTCUSD")
    assert set(CRYPTO_SYMBOLS) <= set(cfg.active_symbols)
    assert set(cfg.active_symbols) == set(FX_METAL_SYMBOLS) | set(CRYPTO_SYMBOLS) | {"USOUSD", "UKOUSD"}
    for sym in CRYPTO_SYMBOLS:
        i = cfg.instrument(sym)
        assert i.asset_class == "crypto" and i.trades_24_7 and i.enabled and not i.is_gold
        assert i.currencies == ["USD"]                    # USD news blackout still applies
        assert i.exposure_currencies == [sym[:3]]         # exposure counts the coin, not the USD quote
    assert _spec(cfg, "BTCUSD").trades_24_7 and not _spec(cfg, "EURUSD").trades_24_7


def test_crypto_specs_reach_the_live_market_data_service(cfg):
    from core.market_data import MarketDataService
    from tests.test_backtest_and_bot import ReplayProvider
    md = MarketDataService(ReplayProvider(synthetic_ohlc(n=500, tf=Timeframe.M1)), cfg)
    s = md.spec("ETHUSD")
    assert s.is_crypto and s.trades_24_7 and s.currencies == ["USD"] and s.exposure_currencies == ["ETH"]
    assert not md.spec("XAUUSD").trades_24_7 and md.spec("XAUUSD").asset_class == "metal"


# ----------------------------------------------------------------------------- risk: no global count cap
def _active(*symbols):
    cfg = load_config()
    return [{"symbol": s, "currencies": cfg.instrument(s).exposure_currencies} for s in symbols]


def _limits(rm, sym, active, todays=()):
    cfg = load_config()
    return rm.check_limits(sym, cfg.instrument(sym).exposure_currencies, WED, list(todays), active, 0, None)


def test_global_active_signal_cap_is_gone():
    assert not hasattr(RiskConfig(), "max_active_signals")
    rm = RiskManager(RiskConfig())
    # 6 active signals (the old default cap was 4): 2 FX + 4 crypto
    active = _active("EURUSD", "GBPJPY", "BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD")
    assert _limits(rm, "LTCUSD", active) == []          # 5th crypto, not blocked by the other 4 crypto
    assert _limits(rm, "USDCHF", active) == []          # FX is not blocked by the number of crypto signals
    assert _limits(rm, "XAUUSD", active) == []


def test_many_fx_and_crypto_symbols_active_at_once():
    rm = RiskManager(RiskConfig(max_active_per_currency=20))
    symbols = list(FX_METAL_SYMBOLS) + list(CRYPTO_SYMBOLS)
    for n in range(1, len(symbols)):
        assert _limits(rm, symbols[n], _active(*symbols[:n])) == [], (n, symbols[n])   # up to 13 active, no cap


def test_kept_rules_one_per_symbol_exposure_daily_losses_cooldown():
    rm = RiskManager(RiskConfig(max_signals_per_day=3, max_signals_per_symbol_per_day=1, max_consecutive_losses=2,
                                max_active_per_currency=2, symbol_cooldown_minutes=90))
    active = _active("EURUSD", "AUDUSD", "BTCUSD")
    assert any("active signal already exists on BTCUSD" in r for r in _limits(rm, "BTCUSD", active))
    assert any("active signal already exists on EURUSD" in r for r in _limits(rm, "EURUSD", active))
    assert any("exposure limit reached for USD" in r for r in _limits(rm, "NZDUSD", active))   # 2 USD already
    assert _limits(rm, "ETHUSD", active) == []          # the crypto's USD quote is not counted as exposure
    todays = [{"symbol": "ETHUSD"}, {"symbol": "EURUSD"}, {"symbol": "AUDUSD"}]
    assert any("Daily signal limit" in r for r in _limits(rm, "SOLUSD", [], todays))
    assert any("Daily limit for ETHUSD" in r for r in _limits(rm, "ETHUSD", [], todays[:1]))
    cfg = load_config()
    out = rm.check_limits("SOLUSD", cfg.instrument("SOLUSD").exposure_currencies, WED, [], [], 2,
                          WED - timedelta(minutes=10))
    assert any("consecutive losses" in r for r in out) and any("cooldown" in r for r in out)


def test_orchestrator_portfolio_limits_with_many_open_signals(cfg):
    from core.orchestrator import SignalBot
    from integrations.economic_calendar import EconomicCalendar, NullCalendar
    from integrations.news_provider import NullNewsProvider
    from tests.test_backtest_and_bot import ReplayProvider
    bot = SignalBot(cfg, provider=ReplayProvider(synthetic_ohlc(n=500, tf=Timeframe.M1)),
                    calendar=EconomicCalendar(NullCalendar()), news=NullNewsProvider())
    tr = SignalTracker(bot.db, cfg.risk)
    for k, sym in enumerate(["EURUSD", "GBPJPY", "BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD"]):   # opened yesterday
        assert tr.register(candidate(sym, WED - timedelta(days=1, minutes=k))) is not None
    assert len(bot.db.open_signals()) == 6
    assert bot.portfolio_rejections("LTCUSD", WED) == []
    assert bot.portfolio_rejections("USDCHF", WED) == []
    assert any("active signal already exists on SOLUSD" in r for r in bot.portfolio_rejections("SOLUSD", WED))
    tr.register(candidate("AUDUSD", WED - timedelta(days=1, minutes=30)))
    assert any("exposure limit reached for USD" in r for r in bot.portfolio_rejections("NZDUSD", WED))


# ----------------------------------------------------------------------------- sessions / engine gates
def test_session_helpers():
    assert is_market_open(SAT, trades_24_7=True) and not is_market_open(SAT)
    assert is_market_open(WED) and is_market_open(WED, trades_24_7=True)
    assert session_label_for(SAT, True) == "Weekend" and primary_session_for(SUN, True) == "Weekend"
    assert session_label_for(WED, True) == session_label_for(WED) == "London"
    assert primary_session_for(SAT) == "Off-session"                    # FX labels unchanged


@pytest.fixture(scope="module")
def crypto_frames():
    from backtesting.backtest_engine import Backtester
    cfg = load_config()
    base = synthetic_ohlc(n=26000, tf=Timeframe.M5, start="2026-09-01", weekends=True, seed=11)
    bt = Backtester(cfg)
    out = {}
    for sym in ("BTCUSD", "XAUUSD", "EURUSD"):
        data = bt.prepare(sym, base, _spec(cfg, sym))
        out[sym] = (bt, data)
    return cfg, out


def _first_rejection(cfg, frames, sym, now):
    from core.signal_engine import MarketContext, SignalEngine
    bt, data = frames[sym]
    ctx_frames = bt._frames_at(data, int(pd.Timestamp(now).value))
    bid = float(ctx_frames[Timeframe.M5]["close"].iloc[-1])
    res = SignalEngine(cfg, None).evaluate(MarketContext(sym, data.spec, now, ctx_frames, bid, bid + 0.1))
    return res, (res.rejections[0] if res.rejections else "")


@pytest.mark.parametrize("now", [SAT, SUN, FRI_LATE, U("2026-11-29 23:00")])
def test_crypto_passes_session_and_weekly_gates(crypto_frames, now):
    cfg, frames = crypto_frames
    res, first = _first_rejection(cfg, frames, "BTCUSD", now)
    assert len(frames["BTCUSD"][0]._frames_at(frames["BTCUSD"][1], int(pd.Timestamp(now).value))[Timeframe.M5]) >= 220
    for gate in ("Outside allowed sessions", "Weekly open buffer", "weekly close", "Insufficient"):
        assert gate not in first, first


def test_fx_and_gold_weekend_gates_are_unchanged(crypto_frames):
    cfg, frames = crypto_frames
    assert _first_rejection(cfg, frames, "EURUSD", SAT)[1].startswith("Outside allowed sessions")
    assert _first_rejection(cfg, frames, "XAUUSD", SUN)[1].startswith("Outside allowed sessions")
    assert "Too close to the weekly close" in _first_rejection(cfg, frames, "XAUUSD", FRI_LATE)[1]


def test_crypto_sessions_can_still_be_restricted(crypto_frames):
    cfg, frames = crypto_frames
    cfg2 = dataclasses.replace(cfg, analysis=dataclasses.replace(cfg.analysis, crypto_allowed_sessions=["London"]))
    assert _first_rejection(cfg2, frames, "BTCUSD", SAT)[1].startswith("Outside allowed sessions (London)")


# ----------------------------------------------------------------------------- live loop on a weekend
def _bot(cfg, monkeypatch, symbols):
    from core.orchestrator import SignalBot
    from integrations.economic_calendar import EconomicCalendar, NullCalendar
    from integrations.news_provider import NullNewsProvider
    from tests.test_backtest_and_bot import ReplayProvider
    cfg.instruments = {s: cfg.instrument(s) for s in symbols}
    cfg.news.calendar_provider = "none"
    bot = SignalBot(cfg, provider=ReplayProvider(synthetic_ohlc(n=500, tf=Timeframe.M1)),
                    calendar=EconomicCalendar(NullCalendar()), news=NullNewsProvider())
    scanned, tracked, sent = [], [], []
    monkeypatch.setattr(bot, "scan_symbol", lambda sym, now: scanned.append(sym))
    monkeypatch.setattr(bot, "_update_signal", lambda rec, now: tracked.append(rec.symbol))
    monkeypatch.setattr(bot.notifier, "send", lambda text, kind="info", key=None: sent.append((kind, key, text)) or True)
    return bot, scanned, tracked, sent


def test_weekend_tick_scans_and_tracks_only_crypto(cfg, monkeypatch):
    bot, scanned, tracked, _ = _bot(cfg, monkeypatch, ["XAUUSD", "EURUSD", "BTCUSD", "ETHUSD"])
    tr = SignalTracker(bot.db, cfg.risk)
    tr.register(candidate("XAUUSD", WED))
    tr.register(candidate("BTCUSD", WED))
    for now in (SAT, SUN):
        scanned.clear(), tracked.clear()
        bot.tick(now)
        assert scanned == ["BTCUSD", "ETHUSD"] and tracked == ["BTCUSD"]
    scanned.clear(), tracked.clear()
    bot.tick(WED + timedelta(days=7))
    assert scanned == bot.cfg.active_symbols == ["XAUUSD", "EURUSD", "BTCUSD", "ETHUSD"]
    assert sorted(tracked) == ["BTCUSD", "XAUUSD"]


def test_fx_only_weekend_tick_does_nothing(cfg, monkeypatch):
    bot, scanned, tracked, _ = _bot(cfg, monkeypatch, ["XAUUSD", "EURUSD"])
    SignalTracker(bot.db, cfg.risk).register(candidate("XAUUSD", WED))
    bot.tick(SAT)
    assert scanned == [] and tracked == []


def test_weekend_daily_report_and_backup_with_crypto(cfg, monkeypatch):
    bot, _, _, sent = _bot(cfg, monkeypatch, ["XAUUSD", "BTCUSD"])
    SignalTracker(bot.db, cfg.risk).register(candidate("BTCUSD", SAT))
    at = U("2026-11-28 21:20")
    bot.maybe_daily_tasks(at)
    bot.maybe_daily_tasks(at + timedelta(minutes=5))                       # once per day
    reports = [s for s in sent if s[0] == "report"]
    assert [r[1] for r in reports] == ["daily:2026-11-28"]
    assert "Signals issued today:</b> 1" in reports[0][2] and "Weekend: FX and gold are closed" in reports[0][2]
    assert len(list_backups(cfg.runtime.backup_dir)) == 1
    assert bot.db.kv_get("last_daily_report") == "2026-11-28" and bot.db.kv_get("last_daily_backup") == "2026-11-28"
    bot.maybe_daily_tasks(U("2026-11-29 21:20"))                           # Sunday as well
    assert [r[1] for r in sent if r[0] == "report"] == ["daily:2026-11-28", "daily:2026-11-29"]
    assert len(list_backups(cfg.runtime.backup_dir)) == 2


def test_fx_only_weekend_has_no_report_but_still_a_backup(cfg, monkeypatch):
    bot, _, _, sent = _bot(cfg, monkeypatch, ["XAUUSD", "EURUSD"])
    bot.maybe_daily_tasks(U("2026-11-28 21:20"))
    assert not [s for s in sent if s[0] == "report"] and bot.db.kv_get("last_daily_report") is None
    assert len(list_backups(cfg.runtime.backup_dir)) == 1


def test_weekday_report_and_backup_unchanged(cfg, monkeypatch):
    bot, _, _, sent = _bot(cfg, monkeypatch, ["XAUUSD", "BTCUSD"])
    bot.maybe_daily_tasks(U("2026-11-25 21:00"))                           # before DAILY_REPORT_UTC: nothing
    assert not sent and not list_backups(cfg.runtime.backup_dir)
    bot.maybe_daily_tasks(U("2026-11-25 21:20"))
    bot.maybe_daily_tasks(U("2026-11-25 22:00"))
    reports = [s for s in sent if s[0] == "report"]
    assert [r[1] for r in reports] == ["daily:2026-11-25"] and "Weekend" not in reports[0][2]
    assert len(list_backups(cfg.runtime.backup_dir)) == 1


def test_crypto_signal_message_shows_price_distance(cfg):
    from integrations import telegram_messages as msg
    c = candidate("BTCUSD", SAT)
    text = msg.signal_message(dataclasses.replace(c, session="Weekend"), _spec(cfg, "BTCUSD"), 3)
    assert "Stop Loss:</b> 1997.00  (3.00 in price)" in text and "pips" not in text
    assert "<b>Session:</b> Weekend" in text
    gold = msg.signal_message(candidate("XAUUSD", WED), _spec(cfg, "XAUUSD"), 3)
    assert "(30.0 pips)" in gold


@pytest.mark.slow
def test_live_loop_generates_and_tracks_crypto_signals_over_a_weekend(cfg):
    from core.orchestrator import SignalBot
    from database.models import NotificationLog, SignalRecord
    from integrations.economic_calendar import EconomicCalendar, NullCalendar
    from integrations.news_provider import NullNewsProvider
    from tests.test_backtest_and_bot import ReplayProvider
    m1 = synthetic_ohlc(n=60 * 24 * 70, tf=Timeframe.M1, seed=9, vol=0.00025, weekends=True)
    cfg.instruments = {"BTCUSD": cfg.instrument("BTCUSD")}
    cfg.scoring.min_score = 55
    cfg.news.block_if_calendar_unavailable = False
    prov = ReplayProvider(m1)
    bot = SignalBot(cfg, provider=prov, calendar=EconomicCalendar(NullCalendar()), news=NullNewsProvider())
    bot.fund.block_if_unavailable = False
    t = U("2024-03-01 12:00:01")                                           # Friday noon -> Monday noon
    assert m1.index[0] + pd.Timedelta(days=55) < pd.Timestamp(t)
    while t < U("2024-03-04 12:00"):
        prov.set_now(t)
        bot.tick(t)
        bot.tick(t)
        t += timedelta(minutes=5)
    with bot.db.session() as s:
        sigs = [(r.id, r.created_at, r.session, r.outcome) for r in s.query(SignalRecord).all()]
        keys = [n.key for n in s.query(NotificationLog).all()]
    weekend = [x for x in sigs if not tm.is_fx_market_open(pd.Timestamp(x[1], tz="UTC").to_pydatetime())]
    assert weekend, f"no crypto signal while the FX market was closed: {sigs}"
    assert all(x[2] == "Weekend" for x in weekend)
    assert len(keys) == len(set(keys))                                     # nothing sent twice
    assert any(k.startswith("event:") for k in keys)                       # tracked (TP/SL events) as well


# ----------------------------------------------------------------------------- Time Machine (24/7)
def _crypto_bars(days=10, end="2026-11-30 00:00", weekend_high=None):
    idx = pd.date_range(pd.Timestamp(end, tz="UTC") - pd.Timedelta(days=days), pd.Timestamp(end, tz="UTC"),
                        freq="5min", inclusive="left")
    hi = np.full(len(idx), 100.0)
    if weekend_high is not None:
        hi = np.where([tm._fx_weekend(t) for t in idx], weekend_high, 100.0)
    df = pd.DataFrame({"open": 100.0, "high": hi, "low": 100.0, "close": 100.0, "spread_price": 0.0}, index=idx)
    return tm.prepare_bars(df)


def _sig(created, sid=1):
    return {"id": sid, "direction": "BUY", "entry": 100.0, "stop_loss": 99.0, "tp1": 101.0, "tp2": 101.0,
            "tp3": 101.0, "spread": 0.0, "created_at": created}


def test_history_replay_uses_weekend_days_for_crypto():
    bars = _crypto_bars()
    c = tm.history_replay(bars, _sig(SUN), timedelta(hours=2), 7, always_open=True)
    assert c.n == 7 and c.neither == 7 and c.weekend_days == 2 and not c.skipped     # Sat 28 + Sun 22


def test_missing_crypto_bars_are_skipped_not_fabricated():
    bars = _crypto_bars()
    gap = (bars.index >= pd.Timestamp("2026-11-28 09:00", tz="UTC")) & (bars.index < pd.Timestamp("2026-11-28 13:00", tz="UTC"))
    holed = bars[~gap]
    before = holed.copy()
    c = tm.history_replay(holed, _sig(SUN), timedelta(hours=2), 7, always_open=True)
    assert c.n == 6 and c.skipped == {"no bar at that time (missing data, not filled)": 1}
    pd.testing.assert_frame_equal(holed, before)                            # input never modified / filled
    # actual path through a data gap: the gap is reported, no bar is invented
    act = tm.actual_path(holed, _sig(U("2026-11-28 08:00")), timedelta(hours=6), always_open=True)
    assert act.result == "neither" and act.missing_bars == 48 and act.bars == 72 - 48


def test_simulation_steps_through_the_weekend_from_weekend_bars_only():
    bars = _crypto_bars(weekend_high=101.5)          # weekend bars reach +1.5 %, weekday bars are flat
    fx = tm.simulate(bars, _sig(SUN), timedelta(hours=2), 7, replays=200, seed=1)
    assert fx.steps == fx.skipped_steps and fx.target == 0                  # FX mode: the weekend is closed
    cr = tm.simulate(bars, _sig(SUN), timedelta(hours=2), 7, replays=200, seed=1, always_open=True)
    assert cr.skipped_steps == 0 and cr.weekend_steps == cr.steps == 1      # first weekend draw hits the target
    assert cr.target == 200
    wd = tm.simulate(bars, _sig(WED), timedelta(hours=2), 7, replays=200, seed=1, always_open=True)
    assert wd.target == 0 and wd.weekend_steps == 0                         # weekday steps draw weekday bars only


def test_simulation_with_no_weekend_history_skips_instead_of_borrowing_weekdays():
    bars = _crypto_bars()
    bars = bars[[not tm._fx_weekend(t) for t in bars.index]]                # weekend data missing entirely
    sim = tm.simulate(bars, _sig(U("2026-11-28 10:00")), timedelta(hours=2), 7, replays=50, seed=1, always_open=True)
    assert sim is None or sim.target == sim.stop == 0


def test_timemachine_report_marks_crypto_data(tmp_path):
    from backtesting.historical_data import save_csv
    from tools import timemachine_report as tr
    bars = _crypto_bars()
    save_csv(bars.drop(bars.index[100:110]), str(tmp_path / "BTCUSD_M5.csv"))
    _, info = tr.read_history(tmp_path, "BTCUSD")
    assert info["market"] == "24/7" and info["missing_bars"] == 10 and info["weekend_bars"] > 0
    save_csv(bars, str(tmp_path / "XAUUSD_M5.csv"))
    _, fx = tr.read_history(tmp_path, "XAUUSD")
    assert fx["market"] == "FX week" and "missing_bars" not in fx


def test_offline_tools_stay_isolated_from_config():
    for f in ("tools/timemachine_report.py", "backtesting/timemachine_odds.py"):
        tree = ast.parse((ROOT / f).read_text(encoding="utf-8"))
        names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
                {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert "config" not in names and "core.orchestrator" not in names, f


# ----------------------------------------------------------------------------- data: DST, gaps, staleness
def test_crypto_h4_bar_in_the_ny_fall_back_hour_is_kept():
    idx = pd.date_range("2026-10-30 00:00", "2026-11-03 00:00", freq="5min", tz="UTC", inclusive="left")
    m5 = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "tick_volume": 1.0}, index=idx)
    h4 = resample(m5, Timeframe.H4)
    assert h4["tick_volume"].sum() == len(m5)                              # every real bar is in an H4 bar
    assert pd.Timestamp("2026-11-01 05:00", tz="UTC") in h4.index         # 01:00 EDT, the ambiguous hour
    fx = m5[[tm.is_fx_market_open(t.to_pydatetime()) for t in m5.index]]
    assert resample(fx, Timeframe.H4)["tick_volume"].sum() == len(fx)


def test_gap_classification_and_staleness_for_crypto():
    from core.diagnostics import classify_gaps, expected_missing_bars
    from tools.history_probe import classify_gaps as probe_gaps
    idx = pd.date_range("2026-11-26", "2026-12-01", freq="1h", tz="UTC")
    weekend = [tm._fx_weekend(t) for t in idx]
    df = pd.DataFrame({"close": 1.0}, index=idx[[not w for w in weekend]])
    assert len(classify_gaps(df, Timeframe.H1)["weekend"]) == 1
    g = classify_gaps(df, Timeframe.H1, trades_24_7=True)
    assert not g["weekend"] and len(g["other"]) == 1                       # a crypto weekend gap is a data gap
    last = U("2026-11-28 08:00")
    assert expected_missing_bars(last, U("2026-11-28 12:00"), Timeframe.H1) == 0
    assert expected_missing_bars(last, U("2026-11-28 12:00"), Timeframe.H1, trades_24_7=True) == 3
    secs = df.index.as_unit("s").asi8
    assert {x.kind for x in probe_gaps(secs, 3600, always_open=True)} == {"unexpected"}


# ----------------------------------------------------------------------------- signal-only
def test_changed_modules_contain_no_trading_calls():
    banned = ("order_send", "order_check", "positions_get", "orders_get", "order_calc")
    for f in ("config.py", "core/orchestrator.py", "core/signal_engine.py", "core/risk_management.py",
              "core/sessions.py", "core/market_data.py", "integrations/telegram_messages.py",
              "backtesting/timemachine_odds.py", "tools/timemachine_report.py", "database/backup.py"):
        text = (ROOT / f).read_text(encoding="utf-8")
        assert not any(b in text for b in banned), f


# ----------------------------------------------------------------------------- Vantage crypto metadata
VANTAGE = {"BTCUSD": (2, 0.01), "ETHUSD": (2, 0.01), "SOLUSD": (2, 0.01), "XRPUSD": (4, 0.0001), "LTCUSD": (2, 0.01)}
PIP = {"BTCUSD": 1.0, "ETHUSD": 0.1, "SOLUSD": 0.01, "XRPUSD": 0.0001, "LTCUSD": 0.01}


def test_crypto_fallback_specs_match_vantage_metadata():
    cfg = load_config()
    for sym, (digits, point) in VANTAGE.items():
        i = cfg.instrument(sym)
        assert (i.digits, i.point, i.pip_size) == (digits, point, PIP[sym]), sym
        assert point == pytest.approx(10.0 ** -digits)                     # point consistent with digits
        ratio = i.pip_size / i.point
        assert ratio >= 1 and abs(ratio - round(ratio)) < 1e-9, sym         # a pip is a whole number of points


def _meta_provider(meta):
    """ReplayProvider that reports broker symbol metadata (point/digits) like MT5DataProvider.symbol_info."""
    from tests.test_backtest_and_bot import ReplayProvider
    p = ReplayProvider(synthetic_ohlc(n=300, tf=Timeframe.M1))
    p.symbol_info = lambda bs: meta.get(bs)
    return p


def test_live_mt5_metadata_is_preferred_over_the_fallback(cfg, caplog):
    from core.market_data import MarketDataService
    meta = {s: {"point": p, "digits": d} for s, (d, p) in VANTAGE.items()}
    meta["SOLUSD"] = {"point": 0.001, "digits": 3}                         # broker changed SOL precision
    md = MarketDataService(_meta_provider(meta), cfg)
    with caplog.at_level("WARNING"):
        for sym, (d, p) in VANTAGE.items():
            if sym != "SOLUSD":
                s = md.spec(sym)
                assert (s.digits, s.point) == (d, p)
        assert not caplog.records                                          # matching metadata: no warning
        sol = md.spec("SOLUSD")
    assert (sol.digits, sol.point, sol.pip_size) == (3, 0.001, 0.01)
    assert "differ from the configured fallback" in caplog.text
    md2 = MarketDataService(_meta_provider({}), cfg)                        # no broker metadata: fallback
    assert (md2.spec("XRPUSD").digits, md2.spec("XRPUSD").point) == (4, 0.0001)


def test_broker_point_larger_than_pip_is_flagged(cfg, caplog):
    from core.market_data import MarketDataService
    md = MarketDataService(_meta_provider({"XRPUSD": {"point": 0.001, "digits": 3}}), cfg)
    with caplog.at_level("WARNING"):
        md.spec("XRPUSD")
    assert "larger than pip_size" in caplog.text


@pytest.mark.parametrize("sym,spread,pips", [("BTCUSD", 25.0, 25.0), ("ETHUSD", 2.5, 25.0), ("SOLUSD", 0.30, 30.0),
                                             ("XRPUSD", 0.0025, 25.0), ("LTCUSD", 0.45, 45.0)])
def test_crypto_spread_conversion_and_limit(sym, spread, pips):
    cfg = load_config()
    s = _spec(cfg, sym)
    assert s.to_pips(spread) == pytest.approx(pips)
    assert (s.to_pips(spread) > s.max_spread_pips) == (sym == "LTCUSD")     # 45 > 40; the others pass
    points = spread / s.point                                              # MT5 bar spread is in points
    assert points * s.point == pytest.approx(spread)


@pytest.mark.parametrize("sym,entry,risk,expect", [
    ("XRPUSD", 2.1234, 0.0150, ("Entry:</b> 2.1194 – 2.1234 (ref 2.1234)", "Stop Loss:</b> 2.1084  (0.0150 in price)",
                                "TP1: 2.1384")),
    ("SOLUSD", 187.25, 1.50, ("Entry:</b> 187.21 – 187.25 (ref 187.25)", "Stop Loss:</b> 185.75  (1.50 in price)",
                              "TP1: 188.75")),
    ("BTCUSD", 96543.21, 350.0, ("(ref 96543.21)", "Stop Loss:</b> 96193.21  (350.00 in price)", "TP1: 96893.21"))])
def test_crypto_telegram_prices_use_broker_digits(sym, entry, risk, expect):
    from core.domain import RiskPlan
    from integrations import telegram_messages as msg
    cfg = load_config()
    spec = _spec(cfg, sym)
    r = spec.round_price
    plan = RiskPlan(entry=r(entry), entry_low=r(entry - 0.0040 if sym == "XRPUSD" else entry - 0.04),
                    entry_high=r(entry), stop_loss=r(entry - risk),
                    take_profits=[r(entry + risk), r(entry + 2 * risk), r(entry + 3 * risk)], risk=risk,
                    rr_targets=[1, 2, 3], primary_rr=2.0, room_to_obstacle_r=None)
    text = msg.signal_message(dataclasses.replace(candidate(sym, SAT), plan=plan), spec, 9)
    for e in expect:
        assert e in text, (e, text)
    assert "pips" not in text


# ----------------------------------------------------------------------------- backup retry
def _failing_backup(bot, fails):
    real = bot.db.backup
    calls = []

    def backup(*a, **k):
        calls.append(1)
        if len(calls) <= fails:
            raise OSError("disk full (simulated)")
        return real(*a, **k)
    bot.db.backup = backup
    return calls


def test_failed_backup_is_not_marked_and_is_retried_on_the_next_check(cfg, monkeypatch):
    cfg.runtime.backup_retry_minutes = 0                                   # retry at every daily-task check
    bot, _, _, sent = _bot(cfg, monkeypatch, ["XAUUSD", "BTCUSD"])
    calls = _failing_backup(bot, fails=1)
    at = U("2026-11-28 21:20")
    bot.maybe_daily_tasks(at)
    assert len(calls) == 1 and bot.db.kv_get("last_daily_backup") is None  # failure: day NOT marked
    assert not list_backups(cfg.runtime.backup_dir)
    assert any("Database backup failed (will retry)" in s[2] for s in sent if s[0] == "system")
    bot.maybe_daily_tasks(at + timedelta(seconds=20))                      # next check retries
    assert len(calls) == 2 and bot.db.kv_get("last_daily_backup") == "2026-11-28"
    assert len(list_backups(cfg.runtime.backup_dir)) == 1
    bot.maybe_daily_tasks(at + timedelta(minutes=1))                       # done: no further attempts
    assert len(calls) == 2
    assert [s[1] for s in sent if s[0] == "report"] == ["daily:2026-11-28"]   # report sent once regardless


def test_failed_backup_retry_waits_for_the_retry_delay(cfg, monkeypatch):
    import core.orchestrator as orch
    clock = [1000.0]
    monkeypatch.setattr(orch.time, "monotonic", lambda: clock[0])
    bot, _, _, _ = _bot(cfg, monkeypatch, ["XAUUSD"])
    assert cfg.runtime.backup_retry_minutes == 15                          # default
    calls = _failing_backup(bot, fails=2)
    at = U("2026-11-25 21:20")
    bot.maybe_daily_tasks(at)                                              # 1st attempt fails
    clock[0] += 60
    bot.maybe_daily_tasks(at)                                              # within 15 min: no attempt
    assert len(calls) == 1 and bot.db.kv_get("last_daily_backup") is None
    clock[0] += 15 * 60
    bot.maybe_daily_tasks(at)                                              # retried, fails again
    assert len(calls) == 2 and bot.db.kv_get("last_daily_backup") is None
    clock[0] += 15 * 60
    bot.maybe_daily_tasks(at)                                              # retried, succeeds
    assert len(calls) == 3 and bot.db.kv_get("last_daily_backup") == "2026-11-25"
    assert len(list_backups(cfg.runtime.backup_dir)) == 1
