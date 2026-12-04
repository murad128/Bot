"""
Balanced multi-strategy engine: SMC/ICT (A, unchanged) + Trend Pullback (B) + Breakout Retest (C).

Unit tests of the detectors on hand-made bars, integration on synthetic bars (mechanics only - synthetic
results say nothing about profitability), conflict / duplicate handling, look-ahead, all 16 instruments,
crypto weekends, oil hours, news and spread gates, shadow-mode isolation, portfolio replay, the
strategies-report command and signal-only behaviour.
"""
import ast
import dataclasses
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtesting.historical_data import save_csv, synthetic_ohlc
from config import CRYPTO_SYMBOLS, FX_METAL_SYMBOLS, OIL_SYMBOLS, RiskConfig, StrategyConfig, load_config
from core.domain import Direction, SymbolSpec, Timeframe
from core.fundamental_analysis import FundamentalAssessment
from core.signal_engine import MarketContext, SignalEngine
from core.strategies import label_of
from core.strategies.base import ema_series, m5_trigger
from core.strategies.breakout_retest import (BreakoutRetestStrategy, breakout_bar, consolidation_breakouts,
                                             prior_day_level, retest, session_levels)
from core.strategies.trend_pullback import TrendPullbackStrategy, find_pullback, h1_trend
from core.strategy_selector import MultiStrategyEngine, live_strategies, select, shadow_strategies, strategy_of
from tests.test_telegram_db import candidate

U = lambda s: pd.Timestamp(s, tz="UTC").to_pydatetime()  # noqa: E731
ROOT = Path(__file__).resolve().parents[1]
ALL16 = list(FX_METAL_SYMBOLS) + list(CRYPTO_SYMBOLS) + list(OIL_SYMBOLS)


def spec_of(cfg, sym):
    i = cfg.instrument(sym)
    return SymbolSpec(sym, i.broker_symbol or sym, i.point, i.digits, i.pip_size, i.max_spread_pips, i.is_gold,
                      i.currencies, i.commission_pips, i.slippage_pips, i.asset_class, i.exposure_currencies,
                      i.trading_hours)


def bars(rows, start="2026-11-25 10:00", freq="15min", **cols):
    """rows: (open, high, low, close); extra columns as constant or list."""
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    for k, v in cols.items():
        df[k] = v
    return df


# ----------------------------------------------------------------------------- configuration
def test_defaults_all_three_live_and_risk_values_unchanged():
    st, r = StrategyConfig(), RiskConfig()
    assert st.trend_pullback_enabled and st.breakout_retest_enabled and not st.shadow_mode
    assert st.trend_score_threshold == 70 and st.breakout_score_threshold == 70 and st.conflict_policy == "skip"
    assert (r.max_signals_per_day, r.max_signals_per_symbol_per_day, r.max_consecutive_losses,
            r.symbol_cooldown_minutes, r.max_active_per_currency, r.min_rr) == (6, 2, 3, 90, 2, 2.0)
    assert not hasattr(r, "max_active_signals")
    cfg = load_config()
    assert live_strategies(cfg) == ["SMC_ICT", "TREND_PULLBACK", "BREAKOUT_RETEST"] and shadow_strategies(cfg) == []
    cfg.strategies.shadow_mode = True                                   # nothing to shadow while all are live
    assert shadow_strategies(cfg) == []
    cfg.strategies.breakout_retest_enabled = False                      # optional shadow of a disabled one
    assert live_strategies(cfg) == ["SMC_ICT", "TREND_PULLBACK"] and shadow_strategies(cfg) == ["BREAKOUT_RETEST"]
    cfg.strategies.shadow_mode = False
    assert shadow_strategies(cfg) == []
    cfg.strategies.conflict_policy = "random"
    assert any("STRATEGY_CONFLICT_POLICY" in p for p in cfg.validate())


# ----------------------------------------------------------------------------- shared helpers
def test_ema_series_uses_existing_columns_or_computes_causally():
    df = bars([(1, 1, 1, float(x)) for x in range(1, 61)], ema20=7.0)
    assert (ema_series(df, 20) == 7.0).all()
    e = ema_series(df, 10)
    assert np.isnan(e.iloc[8]) and not np.isnan(e.iloc[9])
    assert ema_series(df.iloc[:40], 10).iloc[-1] == pytest.approx(e.iloc[39])        # no look-ahead


def test_m5_trigger_kinds():
    base = [(10, 10.2, 9.8, 10.0)] * 5
    df = bars(base + [(10.0, 10.1, 9.9, 10.05)], freq="5min", ema20=10.02,
              bull_engulf=[False] * 5 + [True], bull_pin=False, bear_engulf=False, bear_pin=False)
    assert m5_trigger(df, 1, 1, 20) == ("bull_engulf", 0)
    assert m5_trigger(df, -1, 2, 20) is None
    rec = bars(base[:4] + [(10.0, 10.0, 9.9, 9.95), (9.95, 10.2, 9.95, 10.15)], freq="5min", ema20=10.0,
               bull_engulf=False, bull_pin=False, bear_engulf=False, bear_pin=False)
    assert m5_trigger(rec, 1, 1, 20) == ("reclaim", 0)
    strong = bars(base[:5] + [(10.0, 10.5, 9.99, 10.45)], freq="5min", ema20=11.0,
                  bull_engulf=False, bull_pin=False, bear_engulf=False, bear_pin=False)
    assert m5_trigger(strong, 1, 1, 20) is None                                     # needs a level
    assert m5_trigger(strong, 1, 1, 20, level=10.2) == ("strong_close", 0)


# ----------------------------------------------------------------------------- Strategy B detectors
def _h1(close_slope=0.05, adx=25.0, n=30, flip=False):
    c = 100 + np.arange(n) * close_slope * (-1 if flip else 1)
    df = bars([(x, x + 0.1, x - 0.1, x) for x in c], freq="1h", atr=1.0, adx=adx)
    df["ema50"] = c - (0.5 if not flip else -0.5)
    df["ema200"] = c - (2.0 if not flip else -2.0)
    return df


def test_h1_trend_requires_side_slope_and_adx():
    assert h1_trend(_h1(), 50, 200, 0.05, 18)[0] == 1
    assert h1_trend(_h1(flip=True), 50, 200, 0.05, 18)[0] == -1
    d, why = h1_trend(_h1(close_slope=0.001), 50, 200, 0.05, 18)
    assert d == 0 and "too flat" in why
    d, why = h1_trend(_h1(adx=12), 50, 200, 0.05, 18)
    assert d == 0 and "H1 sideways (ADX 12" in why
    mixed = _h1()
    mixed["ema200"] = mixed["close"] + 1                                        # price below the slow EMA
    assert h1_trend(mixed, 50, 200, 0.05, 18)[1].startswith("Trend not confirmed")


def _m15_pullback(lows, closes, ema20=100.0, ema50=99.0):
    rows = [(c, max(c, l) + 0.2, l, c) for l, c in zip(lows, closes)]
    return bars(rows, atr=1.0, ema20=ema20, ema50=ema50)


def test_find_pullback_valid_invalid_and_missing():
    ok = _m15_pullback([101, 100.6, 100.1, 100.4, 100.8, 101], [101.5, 101, 100.6, 100.9, 101.2, 101.4])
    good, why, extreme = find_pullback(ok, 1, 20, 50, 6, 0.25, 0.5)
    assert good and extreme == pytest.approx(100.1)
    far = _m15_pullback([101.5] * 6, [102] * 6)
    assert find_pullback(far, 1, 20, 50, 6, 0.25, 0.5)[1].startswith("Pullback not valid (no return")
    broken = _m15_pullback([101, 100, 98.0, 99.5, 100, 100.5], [101, 100, 98.2, 99.8, 100.5, 101])
    assert "invalidated the trend" in find_pullback(broken, 1, 20, 50, 6, 0.25, 0.5)[1]
    wrong = _m15_pullback([100] * 6, [100.5] * 6, ema20=98.0, ema50=99.0)          # fast EMA below slow
    assert "not beyond EMA 50" in find_pullback(wrong, 1, 20, 50, 6, 0.25, 0.5)[1]
    sell = _m15_pullback([99] * 6, [98.5, 99, 99.6, 99.2, 98.8, 98.6], ema20=99.5, ema50=100.5)
    sell["high"] = [99.0, 99.4, 99.8, 99.5, 99.1, 98.9]
    assert find_pullback(sell, -1, 20, 50, 6, 0.25, 0.5)[0]


# ----------------------------------------------------------------------------- Strategy C detectors
def test_breakout_needs_a_close_beyond_with_strength_and_body():
    pre = [(99.5, 99.9, 99.3, 99.7)] * 5
    m15 = bars(pre + [(99.7, 100.9, 99.6, 100.6)], atr=1.0)                     # close 0.6 beyond 100
    assert breakout_bar(m15, 100.0, 1, m15.index[0], 4, 0.25, 0.5) == 5
    wick = bars(pre + [(99.7, 101.5, 99.6, 99.9)], atr=1.0)                     # wick-only break
    assert breakout_bar(wick, 100.0, 1, wick.index[0], 4, 0.25, 0.5) is None
    weak = bars(pre + [(99.7, 100.3, 99.6, 100.1)], atr=1.0)                    # only 0.1 ATR beyond
    assert breakout_bar(weak, 100.0, 1, weak.index[0], 4, 0.25, 0.5) is None
    doji = bars(pre + [(100.2, 101.5, 99.0, 100.4)], atr=1.0)                   # body 0.2 of 2.5 range
    assert breakout_bar(doji, 100.0, 1, doji.index[0], 4, 0.25, 0.5) is None
    assert breakout_bar(m15, 100.0, 1, m15.index[-1] + pd.Timedelta(minutes=1), 4, 0.25, 0.5) is None
    sell = bars([(100.5, 100.7, 100.1, 100.3)] * 5 + [(100.3, 100.4, 99.1, 99.3)], atr=1.0)
    assert breakout_bar(sell, 100.0, -1, sell.index[0], 4, 0.25, 0.5) == 5


def _m5_after(closes, lows, start="2026-11-25 11:30"):
    rows = [(c, c + 0.1, l, c) for c, l in zip(closes, lows)]
    return bars(rows, start=start, freq="5min")


def test_retest_found_failed_missing_expired_and_late():
    after = pd.Timestamp("2026-11-25 11:30", tz="UTC")
    m5 = _m5_after([100.5, 100.3, 100.25], [100.4, 100.1, 100.05])
    t, why, ext = retest(m5, 100.0, 1, after, 1.0, 0.2, 24, 3)
    assert t == 2 and why == "" and ext == pytest.approx(100.05)
    failed = _m5_after([100.5, 99.6, 100.2], [100.4, 99.5, 100.0])
    assert retest(failed, 100.0, 1, after, 1.0, 0.2, 24, 3)[1].startswith("Breakout failed")
    assert retest(_m5_after([100.8] * 3, [100.6] * 3), 100.0, 1, after, 1.0, 0.2, 24, 3)[1] == "Retest missing"
    assert retest(_m5_after([100.8] * 25, [100.6] * 25), 100.0, 1, after, 1.0, 0.2, 24, 3)[1] == "Retest window expired"
    late = _m5_after([100.2] + [100.8] * 6, [100.1] + [100.6] * 6)
    assert retest(late, 100.0, 1, after, 1.0, 0.2, 24, 3)[1] == "Confirmation too late after the retest"
    assert retest(m5, 100.0, 1, after + pd.Timedelta(hours=1), 1.0, 0.2, 24, 3)[1].startswith("Retest missing")


def test_levels_previous_day_sessions_and_consolidation():
    d1 = bars([(1, 2, 0.5, 1.5), (1.5, 3, 1.0, 2.0)], start="2026-11-23 22:00", freq="1D")
    lv = prior_day_level(d1)[0]
    assert (lv.kind, lv.high, lv.low) == ("PD", 3.0, 1.0) and lv.formed_at == d1.index[-1] + pd.Timedelta(days=1)
    idx = pd.date_range("2026-11-25 00:00", "2026-11-25 23:45", freq="15min", tz="UTC")
    m15 = pd.DataFrame({"open": 1.0, "high": 1.0 + np.arange(len(idx)) / 1000, "low": 0.5, "close": 1.0}, index=idx)
    ls = {x.kind: x for x in session_levels(m15, U("2026-11-25 23:50"))}
    assert set(ls) == {"ASIA", "LONDON", "NY"}                                      # all ended, all complete
    assert ls["LONDON"].formed_at == pd.Timestamp("2026-11-25 17:00", tz="UTC")     # 17:00 London (winter)
    holed = m15[(m15.index < pd.Timestamp("2026-11-25 10:00", tz="UTC")) | (m15.index > pd.Timestamp("2026-11-25 15:00", tz="UTC"))]
    assert "LONDON" not in {x.kind for x in session_levels(holed, U("2026-11-25 23:50"))}   # gaps: not invented
    assert session_levels(m15, U("2026-11-28 12:00")) == []                         # Saturday: last ones > 24 h old
    flat = [(100, 100.4, 99.8, 100.1)] * 24 + [(100.1, 101.2, 100.0, 101.0)]
    cons = bars(flat, atr=1.0)
    assert consolidation_breakouts(cons, 1, 3, 24, 2.5, 0.25, 0.5) == [(24, 100.4)]
    assert consolidation_breakouts(cons, -1, 3, 24, 2.5, 0.25, 0.5) == []


# ----------------------------------------------------------------------------- conflict / duplicate resolution
def _cand(strategy, direction="BUY", score=80.0, sym="EURUSD"):
    c = candidate(sym, U("2026-11-25 10:00"))
    return dataclasses.replace(c, direction=Direction(direction), score=score,
                               context=dict(c.context, strategy=strategy))


def test_select_same_direction_highest_score_with_attribution():
    a, b, c = _cand("SMC_ICT", score=75), _cand("TREND_PULLBACK", score=82), _cand("BREAKOUT_RETEST", score=78)
    best, conflict = select([a, b, c])
    assert conflict is None and strategy_of(best) == "TREND_PULLBACK"
    assert best.context["confirmed_by"] == ["SMC_ICT", "BREAKOUT_RETEST"]
    assert best.context["confirming_scores"] == {"SMC_ICT": 75, "BREAKOUT_RETEST": 78}
    tie, _ = select([_cand("BREAKOUT_RETEST", score=80), _cand("SMC_ICT", score=80)])
    assert strategy_of(tie) == "SMC_ICT"                                            # tie -> priority order
    single, _ = select([a])
    assert single is a and "confirmed_by" not in single.context                      # untouched when alone
    assert select([]) == (None, None)


def test_select_opposite_directions_skip_or_margin():
    buy, sell = _cand("SMC_ICT", "BUY", 90), _cand("BREAKOUT_RETEST", "SELL", 72)
    best, conflict = select([buy, sell], "skip")
    assert best is None and conflict.startswith("Strategy conflict") and "no signal" in conflict
    best, conflict = select([buy, sell, _cand("TREND_PULLBACK", "BUY", 71)], "score_margin", 15)
    assert strategy_of(best) == "SMC_ICT" and best.context["confirmed_by"] == ["TREND_PULLBACK"] and conflict is None
    assert select([buy, _cand("BREAKOUT_RETEST", "SELL", 80)], "score_margin", 15)[0] is None


# ----------------------------------------------------------------------------- integration on synthetic bars
@pytest.fixture(scope="module")
def runs():
    """Evaluate A, B and C on every bar of a synthetic stretch (gold and a 24/7 crypto)."""
    from backtesting.backtest_engine import Backtester
    cfg = load_config()
    cfg.analysis.gold_allowed_sessions = []
    out = {}
    for sym, seed, kw in (("XAUUSD", 3, {}), ("ETHUSD", 8, {"weekends": True, "start_price": 900.0})):
        base = synthetic_ohlc(n=20000, seed=seed, **kw)
        spec = spec_of(cfg, sym)
        bt = Backtester(cfg)
        data = bt.prepare(sym, base, spec)
        me = MultiStrategyEngine(SignalEngine(cfg, None))
        m5, cn = data.frames[Timeframe.M5], data.close_ns[Timeframe.M5]
        lo = int(m5.index.searchsorted(m5.index[0] + pd.Timedelta(days=50)))
        recs = []
        for j in range(lo, lo + 2500):
            now = pd.Timestamp(int(cn[j]), unit="ns", tz="UTC").to_pydatetime()
            bid = float(m5["close"].iloc[j])
            sp = 0.25 if sym == "XAUUSD" else 0.05          # realistic vs ATR (shared spread/ATR check: 15%)
            ctx = MarketContext(sym, spec, now, bt._frames_at(data, int(cn[j])), bid, bid + sp)
            recs.append((j, now, {n: me.evaluate_one(n, ctx) for n in me.strategies}))
        out[sym] = (cfg, bt, data, base, me, recs)
    return out


def test_new_strategies_produce_complete_independent_signals(runs):
    for sym, (cfg, bt, data, base, me, recs) in runs.items():
        got = Counter()
        independent = 0
        for j, now, res in recs:
            for name in ("TREND_PULLBACK", "BREAKOUT_RETEST"):
                c = res[name].candidate
                if c is None:
                    assert res[name].rejections, (name, now)                       # every rejection has a reason
                    continue
                got[name] += 1
                p, d = c.plan, c.direction.sign
                assert strategy_of(c) == name and c.context["explanation"] and c.created_at == now
                assert len(p.take_profits) == 3 and (p.entry - p.stop_loss) * d > 0
                assert all((tp - p.entry) * d > 0 for tp in p.take_profits)
                assert p.primary_rr >= cfg.risk.min_rr - 1e-9
                assert c.score >= (cfg.strategies.trend_score_threshold if name == "TREND_PULLBACK"
                                   else cfg.strategies.breakout_score_threshold)
                assert c.entry_timeframe == "M5" and c.setup_type not in ("TREND_PULLBACK", "BREAKOUT_RETEST")
                if res["SMC_ICT"].candidate is None:
                    independent += 1
        assert got["TREND_PULLBACK"] > 0 and got["BREAKOUT_RETEST"] > 0, (sym, got)
        assert independent > 0                                    # B/C signal where SMC/ICT had no setup


def test_crypto_weekend_signals_are_possible(runs):
    cfg, bt, data, base, me, recs = runs["ETHUSD"]
    weekend = [(now, n) for j, now, res in recs for n, r in res.items() if now.weekday() >= 5]
    assert weekend
    for j, now, res in recs:
        if now.weekday() >= 5:
            for r in res.values():
                assert not any("Outside allowed sessions" in x or "Weekly" in x for x in r.rejections)


def test_no_look_ahead_truncated_history_gives_identical_results(runs):
    from backtesting.backtest_engine import Backtester
    cfg, bt, data, base, me, recs = runs["XAUUSD"]
    picks = [r for r in recs if any(x.candidate for x in r[2].values())][:4] + [recs[100], recs[1500]]
    for j, now, res in picks:
        cut = base[base.index <= data.frames[Timeframe.M5].index[j]]
        bt2 = Backtester(cfg)
        d2 = bt2.prepare("XAUUSD", cut, data.spec)
        ctx = MarketContext("XAUUSD", data.spec, now, bt2._frames_at(d2, int(d2.close_ns[Timeframe.M5][-1])),
                            float(cut["close"].iloc[-1]), float(cut["close"].iloc[-1]) + 0.25)
        me2 = MultiStrategyEngine(SignalEngine(cfg, None))
        for n in ("TREND_PULLBACK", "BREAKOUT_RETEST"):
            a, b = res[n], me2.evaluate_one(n, ctx)
            assert a.rejections == b.rejections
            assert (a.candidate is None) == (b.candidate is None)
            if a.candidate is not None:
                assert (a.candidate.plan, a.candidate.score) == (b.candidate.plan, b.candidate.score)


def _first_candidate_ctx(runs, name):
    cfg, bt, data, base, me, recs = runs["XAUUSD"]
    j, now, res = next(r for r in recs if r[2][name].candidate is not None)
    bid = float(data.frames[Timeframe.M5]["close"].iloc[j])
    return cfg, MarketContext("XAUUSD", data.spec, now, bt._frames_at(data, int(data.close_ns[Timeframe.M5][j])),
                              bid, bid + 0.25)


class _Blocking:
    def assess(self, spec, direction, now):
        return FundamentalAssessment(True, "News blackout: USD CPI in 10 min", 0.0)


@pytest.mark.parametrize("name", ["TREND_PULLBACK", "BREAKOUT_RETEST"])
def test_shared_gates_apply_to_new_strategies(runs, name):
    cfg, ctx = _first_candidate_ctx(runs, name)
    cls = TrendPullbackStrategy if name == "TREND_PULLBACK" else BreakoutRetestStrategy
    assert cls(SignalEngine(cfg, None)).evaluate(ctx).candidate is not None
    blocked = cls(SignalEngine(cfg, _Blocking())).evaluate(ctx)
    assert blocked.candidate is None and blocked.rejections == ["News blackout: USD CPI in 10 min"]
    wide = dataclasses.replace(ctx, ask=ctx.bid + 0.6)                                  # 6 pips > 4 (XAUUSD)
    assert cls(SignalEngine(cfg, None)).evaluate(wide).rejections[0].startswith("Spread 6.0 pips > max 4.0")
    port = dataclasses.replace(ctx, portfolio_rejections=["An active signal already exists on XAUUSD"])
    assert cls(SignalEngine(cfg, None)).evaluate(port).rejections == ["An active signal already exists on XAUUSD"]
    from core.sessions import SESSIONS, active_sessions
    closed = [s for s in SESSIONS if s not in active_sessions(ctx.now)][:1]              # a session NOT open now
    cfg2 = dataclasses.replace(cfg, analysis=dataclasses.replace(cfg.analysis, gold_allowed_sessions=closed))
    out = cls(SignalEngine(cfg2, None)).evaluate(ctx)
    assert out.candidate is None and out.rejections[0].startswith("Outside allowed sessions")


@pytest.mark.parametrize("sym", ALL16)
def test_all_16_instruments_run_through_all_strategies(sym):
    from backtesting.backtest_engine import Backtester
    cfg = load_config()
    i = cfg.instrument(sym)
    price = {"XAUUSD": 2000.0, "BTCUSD": 60000.0, "ETHUSD": 3000.0, "SOLUSD": 150.0, "XRPUSD": 0.6,
             "LTCUSD": 80.0, "USOUSD": 70.0, "UKOUSD": 74.0}.get(sym, 1.1 if "JPY" not in sym else 150.0)
    base = synthetic_ohlc(n=15000, seed=11, start="2026-09-15", start_price=price, weekends=i.trades_24_7,
                          spread_price=price * 0.00005)
    spec = spec_of(cfg, sym)
    bt = Backtester(cfg)
    data = bt.prepare(sym, base, spec)
    me = MultiStrategyEngine(SignalEngine(cfg, None))
    for when in ("2026-11-25 14:00", "2026-11-28 14:00", "2026-11-25 05:45"):     # Wed NY, Saturday, Wed early
        now = U(when)
        ns = int(pd.Timestamp(now).value)
        frames = bt._frames_at(data, ns)
        bid = float(frames[Timeframe.M5]["close"].iloc[-1])
        ctx = MarketContext(sym, spec, now, frames, bid, bid + price * 0.00005)
        res = me.evaluate(ctx, ["SMC_ICT", "TREND_PULLBACK", "BREAKOUT_RETEST"])
        for name, r in res.results.items():
            assert r.candidate is not None or r.rejections, (sym, name, when)
            first = r.rejections[0] if r.rejections else ""
            if when.startswith("2026-11-28") and not i.trades_24_7:
                assert first.startswith("Outside allowed sessions"), (sym, first)      # FX/gold/oil: weekend
            if i.trades_24_7:
                assert "Outside allowed sessions" not in first and "Weekly" not in first
            if sym in OIL_SYMBOLS and when.endswith("05:45"):
                assert first.startswith("Outside allowed sessions")                    # oil default sessions


def test_oil_broker_hours_gate_applies_to_new_strategies(runs):
    from backtesting.backtest_engine import Backtester
    cfg = load_config()
    cfg.analysis.oil_allowed_sessions = []
    base = synthetic_ohlc(n=15000, seed=12, start="2026-09-15", start_price=70.0, spread_price=0.03)
    spec = spec_of(cfg, "UKOUSD")
    bt = Backtester(cfg)
    data = bt.prepare("UKOUSD", base, spec)
    now = U("2026-11-25 00:00")                                    # 02:00 server: Brent closed until 03:00
    frames = bt._frames_at(data, int(pd.Timestamp(now).value))
    bid = float(frames[Timeframe.M5]["close"].iloc[-1])
    ctx = MarketContext("UKOUSD", spec, now, frames, bid, bid + 0.03)
    for cls in (TrendPullbackStrategy, BreakoutRetestStrategy):
        assert cls(SignalEngine(cfg, None)).evaluate(ctx).rejections[0].startswith("Outside broker trading hours")


# ----------------------------------------------------------------------------- Telegram
@pytest.mark.parametrize("strategy,label", [("SMC_ICT", "[SMC/ICT]"), ("TREND_PULLBACK", "[TREND PULLBACK]"),
                                            ("BREAKOUT_RETEST", "[BREAKOUT RETEST]")])
def test_telegram_labels_explanation_and_confirmations(strategy, label):
    from integrations import telegram_messages as tm
    cfg = load_config()
    c = _cand(strategy)
    if strategy != "SMC_ICT":
        c = dataclasses.replace(c, context=dict(c.context, explanation="M15 pulled back & held",
                                                confirmed_by=["SMC_ICT"]))
    text = tm.signal_message(c, spec_of(cfg, "EURUSD"), 5)
    assert text.startswith(f"<b>{label}</b>\n")
    assert label_of(strategy) == label.strip("[]")
    for needed in ("Entry:", "Stop Loss:", "TP1:", "TP2:", "TP3:", "Risk/Reward:", "Signal Score:", "Time:"):
        assert needed in text
    if strategy != "SMC_ICT":
        assert "<b>Why:</b> M15 pulled back &amp; held" in text and "<b>Also confirmed by:</b> SMC/ICT" in text
    else:
        assert "Why:" not in text and "Also confirmed by" not in text


# ----------------------------------------------------------------------------- live loop: selection, shadow isolation
def _bot(cfg, monkeypatch):
    from core.orchestrator import SignalBot
    from integrations.economic_calendar import EconomicCalendar, NullCalendar
    from integrations.news_provider import NullNewsProvider
    from tests.test_backtest_and_bot import ReplayProvider
    cfg.instruments = {s: cfg.instrument(s) for s in ("EURUSD", "GBPUSD", "XAUUSD", "AUDUSD", "USDJPY", "BTCUSD")}
    cfg.news.calendar_provider = "none"
    bot = SignalBot(cfg, provider=ReplayProvider(synthetic_ohlc(n=60 * 24 * 3, tf=Timeframe.M1, seed=2,
                                                                start="2026-11-23")),
                    calendar=EconomicCalendar(NullCalendar()), news=NullNewsProvider())
    bot.fund.block_if_unavailable = False
    sent = []
    monkeypatch.setattr(bot.notifier, "send", lambda text, kind="info", key=None: sent.append((kind, key, text)) or True)
    return bot, sent


def _fixed(results):
    """evaluate_one replacement returning prepared EvaluationResults per strategy."""
    from core.domain import EvaluationResult

    def fake(name, ctx):
        c = results.get(name)
        r = EvaluationResult(ctx.symbol, ctx.now, None)
        if ctx.portfolio_rejections:                   # like every real strategy (shared hard gates)
            r.rejections.extend(ctx.portfolio_rejections)
        elif c is None:
            r.rejections.append(f"{name} test rejection")
        else:
            r.candidate = dataclasses.replace(c, symbol=ctx.symbol, created_at=ctx.now)
        return r
    return fake


def _scan(bot, monkeypatch, results, when="2026-11-25 10:00:30"):
    t = U(when)
    bot.provider.set_now(t)
    monkeypatch.setattr(bot.multi, "evaluate_one", _fixed(results))
    return bot.scan_symbol("EURUSD", t)


def test_optional_shadow_mode_never_sends(cfg, monkeypatch):
    cfg.strategies.trend_pullback_enabled = cfg.strategies.breakout_retest_enabled = False
    cfg.strategies.shadow_mode = True                                   # opt-in: B and C measured, not sent
    bot, sent = _bot(cfg, monkeypatch)
    _scan(bot, monkeypatch, {"SMC_ICT": None, "TREND_PULLBACK": _cand("TREND_PULLBACK", score=85),
                             "BREAKOUT_RETEST": _cand("BREAKOUT_RETEST", "SELL", 75)})
    assert bot.db.open_signals() == [] and not [s for s in sent if s[0] == "signal"]
    shadow = bot.db.open_signals(source="shadow")
    assert sorted(strategy_of(r) for r in shadow) == ["BREAKOUT_RETEST", "TREND_PULLBACK"]   # each stored alone
    assert bot.portfolio_rejections("EURUSD", U("2026-11-25 10:05")) == []              # live sees nothing
    day = bot.diag.day("2026-11-25")
    assert day["shadow"]["TREND_PULLBACK"]["signals"] == 1 and day["live"]["SMC_ICT"]["signals"] == 0


def test_shadow_signals_never_count_in_live_limits(cfg, monkeypatch):
    bot, sent = _bot(cfg, monkeypatch)
    from core.signal_tracker import SignalTracker
    tr = SignalTracker(bot.db, cfg.risk)
    now = U("2026-11-25 12:00")
    for k, sym in enumerate(("EURUSD", "GBPUSD", "XAUUSD", "AUDUSD", "USDJPY", "BTCUSD", "NZDUSD")):
        tr.register(dataclasses.replace(_cand("TREND_PULLBACK", sym=sym), created_at=now - timedelta(minutes=30 + k)),
                    source="shadow")
    assert len(bot.db.open_signals(source="shadow")) == 7
    assert bot.portfolio_rejections("EURUSD", now) == []                     # no daily/active/exposure/cooldown
    assert any("Daily signal limit" in r for r in bot.portfolio_rejections("EURUSD", now, "shadow", "TREND_PULLBACK"))
    assert bot.portfolio_rejections("EURUSD", now, "shadow", "BREAKOUT_RETEST") == []   # per-strategy isolation
    tr.register(dataclasses.replace(_cand("SMC_ICT", sym="GBPUSD"), created_at=now - timedelta(minutes=5)))
    assert any("active signal already exists" in r for r in bot.portfolio_rejections("GBPUSD", now))
    assert not any("GBPUSD" in r for r in bot.portfolio_rejections("GBPUSD", now, "shadow", "BREAKOUT_RETEST"))


def test_shadow_tracking_is_silent_and_errors_are_isolated(cfg, monkeypatch):
    bot, sent = _bot(cfg, monkeypatch)
    from core.signal_tracker import SignalTracker
    rec = SignalTracker(bot.db, cfg.risk).register(_cand("BREAKOUT_RETEST", sym="EURUSD"), source="shadow")
    calls = []
    monkeypatch.setattr(bot, "_update_signal", lambda r, now, notify=True: calls.append((r.id, notify)))
    bot.update_open_signals(U("2026-11-25 10:00"))
    assert calls == [(rec.id, False)] and not sent
    monkeypatch.setattr(bot.multi, "evaluate_one", lambda n, c: (_ for _ in ()).throw(RuntimeError("boom")))
    assert bot.scan_shadow("EURUSD", U("2026-11-25 10:00"), MarketContext("EURUSD", None, U("2026-11-25 10:00"),
                                                                        {}, 1.0, 1.0)) == []


def test_live_multi_strategy_one_alert_with_attribution(cfg, monkeypatch):
    cfg.strategies.trend_pullback_enabled = cfg.strategies.breakout_retest_enabled = True
    bot, sent = _bot(cfg, monkeypatch)
    _scan(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", score=74), "TREND_PULLBACK": _cand("TREND_PULLBACK", score=81),
                             "BREAKOUT_RETEST": None})
    live = bot.db.open_signals()
    assert len(live) == 1 and strategy_of(live[0]) == "TREND_PULLBACK"
    assert live[0].context["confirmed_by"] == ["SMC_ICT"]
    signals = [s for s in sent if s[0] == "signal"]
    assert len(signals) == 1 and signals[0][2].startswith("<b>[TREND PULLBACK]</b>")
    assert "Also confirmed by:</b> SMC/ICT" in signals[0][2]
    assert bot.db.open_signals(source="shadow") == []                     # nothing left in shadow mode
    _scan(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", score=90)}, when="2026-11-25 10:05:30")
    assert len(bot.db.open_signals()) == 1                                # one active signal per symbol


def test_live_opposite_strategies_produce_no_signal(cfg, monkeypatch, caplog):
    cfg.strategies.breakout_retest_enabled = True
    bot, sent = _bot(cfg, monkeypatch)
    with caplog.at_level("INFO"):
        _scan(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", "BUY", 88), "BREAKOUT_RETEST": _cand("BREAKOUT_RETEST", "SELL", 77)})
    assert bot.db.open_signals() == [] and not [s for s in sent if s[0] == "signal"]
    assert "Strategy conflict" in caplog.text
    assert bot.diag.day("2026-11-25")["live"]["SMC_ICT"]["conflicts"] == 1


def test_daily_report_separates_live_and_shadow(cfg, monkeypatch):
    bot, sent = _bot(cfg, monkeypatch)
    from core.signal_tracker import SignalTracker
    tr = SignalTracker(bot.db, cfg.risk)
    tr.register(_cand("SMC_ICT"))
    tr.register(dataclasses.replace(_cand("TREND_PULLBACK", sym="GBPUSD")), source="shadow")
    bot.diag.record("2026-11-25", "shadow", "TREND_PULLBACK", None, signal=True)
    text = bot.build_daily_report(U("2026-11-25 21:20"))
    assert "<b>Strategies today</b>" in text and "[SMC/ICT] 1 sent" in text
    assert "<b>SHADOW forward test</b> <i>(not sent, not traded, no effect on live risk limits)</i>" in text
    assert "[TREND PULLBACK] today 1 hypothetical signals" in text
    assert text.index("Strategies today") < text.index("SHADOW forward test")


def test_diagnostics_persist_and_summarise(cfg):
    from core.domain import EvaluationResult
    from core.strategy_diagnostics import StrategyDiagnostics
    from database.database import Database
    db = Database(cfg.database_url)
    dg = StrategyDiagnostics(db)
    r = EvaluationResult("EURUSD", U("2026-11-25 10:00"), None, rejections=["H1 sideways (ADX 12 < 18)"])
    for _ in range(3):
        dg.record("2026-11-25", "shadow", "TREND_PULLBACK", r)
    dg.flush()
    again = StrategyDiagnostics(db)
    s = again.day("2026-11-25")["shadow"]["TREND_PULLBACK"]
    assert s["evaluations"] == 3 and s["rejections"] == {"H# sideways (ADX # < #)": 3}
    assert "shadow TREND_PULLBACK: 3 evaluations" in again.summary_lines("2026-11-25")[0]
    db.engine.dispose()


# ----------------------------------------------------------------------------- portfolio replay
def _bt(sym, minutes, outcome="WIN", hours=2.0, strategy="TREND_PULLBACK"):
    from backtesting.backtest_engine import Candidate
    t = U("2026-11-25 08:00") + timedelta(minutes=minutes)
    return Candidate(sym, t, 0, "BUY", "EMA_PULLBACK", 80, {}, 1.0, 0.99, [1.01, 1.02, 1.03], 2.0, None, "London",
                     {"strategy": strategy}, [], strategy=strategy, outcome=outcome,
                     realized_r=1.0 if outcome == "WIN" else -1.0, closed_at=t + timedelta(hours=hours))


def test_portfolio_replay_enforces_live_rules_without_global_cap():
    from backtesting.portfolio import replay_portfolio
    from core.risk_management import RiskManager
    cfg = load_config()
    exp = lambda s: cfg.instrument(s).exposure_currencies  # noqa: E731
    rm = RiskManager(cfg.risk)
    # 6 concurrent signals on currency-disjoint symbols: allowed (no global active cap); the 7th: daily limit
    syms = ["EURUSD", "GBPJPY", "BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD", "LTCUSD"]
    acc, skipped = replay_portfolio([_bt(s, k) for k, s in enumerate(syms)], rm, exp)
    assert [a.symbol for a in acc] == syms[:6] and skipped["Daily signal limit reached (#)"] == 1
    # exposure: EURUSD + XAUUSD open = 2 USD -> USOUSD blocked; one per symbol; cooldown
    acc, skipped = replay_portfolio([_bt("EURUSD", 0), _bt("XAUUSD", 1), _bt("USOUSD", 2), _bt("EURUSD", 3)], rm, exp)
    assert [a.symbol for a in acc] == ["EURUSD", "XAUUSD"]
    assert skipped["Currency exposure limit reached for USD"] >= 1
    acc, skipped = replay_portfolio([_bt("GBPJPY", 0, hours=0.5), _bt("GBPJPY", 45)], rm, exp)
    assert len(acc) == 1 and any("cooldown" in k for k in skipped)
    # consecutive losses: 3 closed losses today pause new signals
    losses = [_bt(s, k * 10, "LOSS", hours=0.1) for k, s in enumerate(["EURUSD", "GBPJPY", "BTCUSD"])]
    acc, skipped = replay_portfolio(losses + [_bt("ETHUSD", 60)], rm, exp)
    assert [a.symbol for a in acc] == ["EURUSD", "GBPJPY", "BTCUSD"] and any("consecutive losses" in k for k in skipped)
    unresolved = _bt("EURUSD", 0)
    unresolved.outcome = "OPEN"
    assert replay_portfolio([unresolved], rm, exp)[1]["unresolved at the end of the data"] == 1


def test_strategies_report_command_end_to_end(cfg, tmp_path, monkeypatch, capsys):
    import main
    hist = tmp_path / "history"
    hist.mkdir()
    save_csv(synthetic_ohlc(n=17000, seed=3, start="2026-01-05"), str(hist / "XAUUSD_M5.csv"))
    save_csv(synthetic_ohlc(n=23000, seed=8, start="2026-01-05", weekends=True, start_price=900.0),
             str(hist / "ETHUSD_M5.csv"))
    monkeypatch.setattr(main, "load_config", lambda: cfg)
    monkeypatch.setattr(main, "setup_logging", lambda c: None)
    out = tmp_path / "rep"
    args = ["strategies-report", "--history-dir", str(hist), "--symbols", "XAUUSD,ETHUSD,EURUSD",
            "--days", "365", "--warmup-days", "52", "--out", str(out)]
    assert main.main(args) == 0
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "BACKTEST on historical data" in md and "not the shadow forward test" in md
    assert "TEST (out-of-sample)" in md and "## TRAIN" in md
    for scen in ("| SMC_ICT |", "| TREND_PULLBACK |", "| BREAKOUT_RETEST |", "| ALL |"):
        assert scen in md
    assert "| EURUSD | missing |" in md and "NOT applied (no historical calendar given)" in md
    import json
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    for scen in rep["scenarios"].values():
        for w in ("train", "test"):
            assert scen[w]["overall"]["signals"] <= scen[w]["candidates"]
    per_day = Counter((t["scenario"], t["period"], t["time"][:10]) for t in rep["trades"])
    assert max(per_day.values(), default=0) <= cfg.risk.max_signals_per_day          # live daily limit honoured
    assert "BACKTEST report" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        main.main(args)


# ----------------------------------------------------------------------------- signal-only
def test_new_modules_are_signal_only():
    banned = ("order_send", "order_check", "positions_get", "orders_get", "order_calc", "MetaTrader5")
    files = ["core/strategies/__init__.py", "core/strategies/base.py", "core/strategies/trend_pullback.py",
             "core/strategies/breakout_retest.py", "core/strategy_selector.py", "core/strategy_diagnostics.py",
             "backtesting/portfolio.py", "backtesting/strategy_report.py"]
    for f in files:
        text = (ROOT / f).read_text(encoding="utf-8")
        assert not any(b in text for b in banned), f
        tree = ast.parse(text)
        mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not any(m and m.startswith("integrations.mt5") for m in mods), f
