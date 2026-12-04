"""
All three strategies deliver live Telegram signals (default configuration) and share every risk control.

* each strategy can send a labelled Telegram signal on its own (fast: fixed candidates through the real
  live path; slow: the strategy's REAL logic in the end-to-end live loop, the other two silenced)
* every existing portfolio limit blocks every strategy: one active signal per symbol, daily limit 6,
  2 per symbol per day, currency exposure 2, cooldown 90 min, 3 consecutive losses; no global cap
* duplicates and conflicts: one alert per market move, attribution kept, opposite directions -> nothing
* signal-only: nothing but Telegram messages leaves the bot
"""
import dataclasses
from datetime import timedelta

import pytest

from config import RiskConfig, load_config
from core.signal_tracker import SignalTracker
from core.strategy_selector import live_strategies, strategy_of
from tests.test_strategies import U, _bot, _cand, _scan

STRATS = ("SMC_ICT", "TREND_PULLBACK", "BREAKOUT_RETEST")
LABEL = {"SMC_ICT": "<b>[SMC/ICT]</b>", "TREND_PULLBACK": "<b>[TREND PULLBACK]</b>",
         "BREAKOUT_RETEST": "<b>[BREAKOUT RETEST]</b>"}
NOW = "2026-11-25 10:00:30"


def _signals(sent):
    return [s for s in sent if s[0] == "signal"]


def test_default_configuration_sends_all_three_live():
    cfg = load_config()
    assert live_strategies(cfg) == list(STRATS)
    r = RiskConfig()                                         # risk limits unchanged
    assert (r.max_signals_per_day, r.max_signals_per_symbol_per_day, r.max_consecutive_losses,
            r.symbol_cooldown_minutes, r.max_active_per_currency) == (6, 2, 3, 90, 2)


@pytest.mark.parametrize("strategy", STRATS)
def test_each_strategy_sends_a_labelled_telegram_signal(cfg, monkeypatch, strategy):
    bot, sent = _bot(cfg, monkeypatch)
    _scan(bot, monkeypatch, {strategy: _cand(strategy, score=80)})
    live = bot.db.open_signals()
    assert len(live) == 1 and strategy_of(live[0]) == strategy and live[0].source == "live"
    msgs = _signals(sent)
    assert len(msgs) == 1 and msgs[0][1] == f"signal:{live[0].id}"
    assert msgs[0][2].startswith(LABEL[strategy] + "\n")
    assert bot.db.open_signals(source="shadow") == []                        # nothing shadowed


# ----------------------------------------------------------------------------- shared risk limits
def _rec(bot, sym, minutes_ago, strategy="SMC_ICT", outcome=None, closed_minutes_ago=None, now=U(NOW)):
    """A LIVE signal in the database, open or closed."""
    rec = SignalTracker(bot.db, bot.cfg.risk).register(
        dataclasses.replace(_cand(strategy, sym=sym), created_at=now - timedelta(minutes=minutes_ago)))
    if outcome:
        rec.outcome, rec.status = outcome, ("STOPPED" if outcome == "LOSS" else "TP3_HIT")
        rec.realized_r = -1.0 if outcome == "LOSS" else 1.0
        rec.closed_at = now - timedelta(minutes=closed_minutes_ago if closed_minutes_ago is not None else 1)
        bot.db.save_signal(rec)
    return rec


SCENARIOS = {
    # name: (setup(bot), expected rejection fragment)
    "one active signal per symbol": (lambda b: _rec(b, "EURUSD", 300), "An active signal already exists on EURUSD"),
    "daily limit 6": (lambda b: [_rec(b, s, 400 - k, outcome="WIN", closed_minutes_ago=200 - k) for k, s in
                                 enumerate(("GBPJPY", "BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD", "LTCUSD"))],
                      "Daily signal limit reached (6)"),
    "per-symbol daily limit 2": (lambda b: [_rec(b, "EURUSD", 500 - k * 150, outcome="WIN",
                                                 closed_minutes_ago=400 - k * 150) for k in range(2)],
                                 "Daily limit for EURUSD reached"),
    "USD exposure 2": (lambda b: [_rec(b, "XAUUSD", 200), _rec(b, "GBPUSD", 190)],
                       "Currency exposure limit reached for USD"),
    "cooldown 90 min": (lambda b: _rec(b, "EURUSD", 40, outcome="WIN", closed_minutes_ago=20),
                        "EURUSD cooldown active (90 min)"),
    "3 consecutive losses": (lambda b: [_rec(b, s, 300 - k, outcome="LOSS", closed_minutes_ago=100 - k)
                                        for k, s in enumerate(("GBPJPY", "BTCUSD", "ETHUSD"))],
                             "3 consecutive losses"),
}


@pytest.mark.parametrize("strategy", STRATS)
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_every_risk_limit_blocks_every_strategy(cfg, monkeypatch, caplog, strategy, scenario):
    bot, sent = _bot(cfg, monkeypatch)
    setup, reason = SCENARIOS[scenario]
    setup(bot)
    before = {r.id for r in bot.db.open_signals()}
    assert any(reason in r for r in bot.portfolio_rejections("EURUSD", U(NOW))), scenario
    with caplog.at_level("INFO"):
        _scan(bot, monkeypatch, {strategy: _cand(strategy, score=95)})
    assert not _signals(sent)                                               # nothing sent
    assert {r.id for r in bot.db.open_signals()} == before                  # nothing stored
    assert bot.diag.day("2026-11-25")["live"][strategy]["signals"] == 0


def test_no_global_active_cap_with_all_three_live(cfg, monkeypatch):
    bot, sent = _bot(cfg, monkeypatch)
    for k, (sym, strat) in enumerate(zip(("GBPJPY", "BTCUSD", "ETHUSD", "SOLUSD", "XRPUSD"),
                                         ("SMC_ICT", "TREND_PULLBACK", "BREAKOUT_RETEST", "SMC_ICT", "TREND_PULLBACK"))):
        _rec(bot, sym, 26 * 60 + k, strategy=strat)                         # 5 still open from yesterday
    assert len(bot.db.open_signals()) == 5
    _scan(bot, monkeypatch, {"BREAKOUT_RETEST": _cand("BREAKOUT_RETEST", score=80)})
    assert len(bot.db.open_signals()) == 6 and len(_signals(sent)) == 1    # a 6th active signal is fine


# ----------------------------------------------------------------------------- duplicates / conflicts
def test_three_agreeing_strategies_send_one_alert(cfg, monkeypatch):
    bot, sent = _bot(cfg, monkeypatch)
    picks = {"SMC_ICT": _cand("SMC_ICT", score=76), "TREND_PULLBACK": _cand("TREND_PULLBACK", score=72),
             "BREAKOUT_RETEST": _cand("BREAKOUT_RETEST", score=83)}
    _scan(bot, monkeypatch, picks)
    live = bot.db.open_signals()
    assert len(live) == 1 and strategy_of(live[0]) == "BREAKOUT_RETEST"
    assert live[0].context["confirmed_by"] == ["SMC_ICT", "TREND_PULLBACK"]
    msgs = _signals(sent)
    assert len(msgs) == 1 and msgs[0][2].startswith(LABEL["BREAKOUT_RETEST"])
    assert "Also confirmed by:</b> SMC/ICT, TREND PULLBACK" in msgs[0][2]
    _scan(bot, monkeypatch, picks, when="2026-11-25 10:05:30")              # next bar: same move again
    assert len(bot.db.open_signals()) == 1 and len(_signals(sent)) == 1     # no duplicate alert


def test_opposite_strategies_send_nothing(cfg, monkeypatch, caplog):
    bot, sent = _bot(cfg, monkeypatch)
    with caplog.at_level("INFO"):
        _scan(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", "BUY", 80), "TREND_PULLBACK": _cand("TREND_PULLBACK", "SELL", 85),
                                 "BREAKOUT_RETEST": _cand("BREAKOUT_RETEST", "BUY", 78)})
    assert bot.db.open_signals() == [] and not _signals(sent)
    assert "Strategy conflict" in caplog.text


# ----------------------------------------------------------------------------- real strategy logic, end to end
@pytest.mark.slow
@pytest.mark.parametrize("strategy", ["TREND_PULLBACK", "BREAKOUT_RETEST", "SMC_ICT"])
def test_real_strategy_logic_sends_telegram_signals_in_the_live_loop(cfg, tmp_path, strategy):
    """The REAL strategy (others silenced) runs in the live loop on replayed bars and sends labelled signals
    through the normal Telegram path (dry-run log), once each, with every limit respected."""
    from collections import Counter
    from datetime import datetime
    from backtesting.historical_data import synthetic_ohlc
    from core.domain import EvaluationResult, Timeframe
    from core.orchestrator import SignalBot
    from database.models import NotificationLog, SignalRecord
    from integrations.economic_calendar import EconomicCalendar, NullCalendar
    from integrations.news_provider import NullNewsProvider
    from tests.test_backtest_and_bot import ReplayProvider
    m1 = synthetic_ohlc(n=60 * 24 * 80, tf=Timeframe.M1, seed=9, vol=0.00025)
    cfg.instruments = {"XAUUSD": cfg.instrument("XAUUSD")}
    cfg.analysis.gold_allowed_sessions = []
    cfg.scoring.min_score = 55                                 # same setting as the existing live-loop test
    cfg.news.block_if_calendar_unavailable = False
    prov = ReplayProvider(m1)
    bot = SignalBot(cfg, provider=prov, calendar=EconomicCalendar(NullCalendar()), news=NullNewsProvider())
    bot.fund.block_if_unavailable = False
    real = bot.multi.evaluate_one

    def only(name, ctx):                                       # the other two strategies stay silent
        if name == strategy:
            return real(name, ctx)
        return EvaluationResult(ctx.symbol, ctx.now, None, rejections=[f"{name} silenced for this test"])
    bot.multi.evaluate_one = only
    t = (m1.index[0].to_pydatetime() + timedelta(days=60)).replace(minute=0, second=1)
    for _ in range(12 * 24 * 9):                               # up to 9 days of 5-minute ticks (stops at 2 signals)
        prov.set_now(t)
        bot.tick(t)
        bot.tick(t)                                            # same moment twice: no duplicates
        t += timedelta(minutes=5)
        with bot.db.session() as s:
            if s.query(SignalRecord).filter(SignalRecord.source == "live").count() >= 2:
                break
    with bot.db.session() as s:
        sigs = s.query(SignalRecord).filter(SignalRecord.source == "live").all()
        keys = [n.key for n in s.query(NotificationLog).all()]
    assert sigs, f"{strategy}: no live signal in the replay"
    assert all(strategy_of(r) == strategy for r in sigs)
    assert len(keys) == len(set(keys)) and all(keys.count(f"signal:{r.id}") == 1 for r in sigs)
    dry = (tmp_path / "logs" / "telegram_dryrun.log").read_text(encoding="utf-8")
    assert dry.count(LABEL[strategy]) == len(sigs)
    per_day = Counter(r.created_at.date() for r in sigs)
    assert max(per_day.values()) <= cfg.risk.max_signals_per_day
    for a, b in zip(sigs, sigs[1:]):                           # one active signal per symbol
        assert a.closed_at is not None and b.created_at >= a.closed_at.replace(tzinfo=b.created_at.tzinfo)


# ----------------------------------------------------------------------------- signal-only
def test_live_path_sends_only_telegram_messages(cfg, monkeypatch):
    """The provider used by the live loop is read-only; a full scan with all strategies live calls no
    trading function (the MT5 proxy would raise PermissionError) and only the notifier sends anything."""
    from integrations.mt5_connector import READ_ONLY_API
    assert not any(n.startswith(("order", "position")) for n in READ_ONLY_API)
    bot, sent = _bot(cfg, monkeypatch)
    calls = []
    for name in ("order_send", "order_check", "positions_get"):
        monkeypatch.setattr(bot.provider, name, lambda *a, **k: calls.append(a), raising=False)
    _scan(bot, monkeypatch, {"TREND_PULLBACK": _cand("TREND_PULLBACK", score=80)})
    assert calls == [] and {s[0] for s in sent} == {"signal"}
