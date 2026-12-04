"""
Strategy failure isolation in the LIVE path: an exception in one strategy never stops the others.

The failure is injected at the strategy level (MultiStrategyEngine.evaluate_one raises for that strategy),
so the isolation inside MultiStrategyEngine.evaluate is exercised exactly as in production. The valid
strategy must still deliver exactly one Telegram signal, the failure must be logged (strategy, symbol,
exception), counted in diagnostics and alerted, and every shared risk control must still apply.
"""
import pytest

from core.strategy_selector import MultiStrategyEngine, strategy_of
from tests.test_live_strategies import LABEL, NOW, SCENARIOS
from tests.test_strategies import U, _bot, _cand, _fixed

NEW = ("TREND_PULLBACK", "BREAKOUT_RETEST")


class Boom(RuntimeError):
    pass


def _raising(results: dict, failing: set):
    """evaluate_one stand-in: the `failing` strategies raise, the others return their fixed results."""
    fixed = _fixed(results)

    def fake(name, ctx):
        if name in failing:
            raise Boom(f"simulated {name} crash")
        return fixed(name, ctx)
    return fake


def _scan_with(bot, monkeypatch, results, failing, when=NOW):
    t = U(when)
    bot.provider.set_now(t)
    monkeypatch.setattr(bot.multi, "evaluate_one", _raising(results, failing))
    return bot.scan_symbol("EURUSD", t)


def _signals(sent):
    return [s for s in sent if s[0] == "signal"]


# ----------------------------------------------------------------------------- the engine itself
def test_engine_isolates_each_strategy_and_reports_the_error(caplog):
    from config import load_config
    from core.signal_engine import MarketContext, SignalEngine
    me = MultiStrategyEngine(SignalEngine(load_config(), None))
    ok = _cand("SMC_ICT", score=80)
    me.evaluate_one = _raising({"SMC_ICT": ok, "BREAKOUT_RETEST": _cand("BREAKOUT_RETEST", score=75)}, {"TREND_PULLBACK"})
    ctx = MarketContext("EURUSD", None, U(NOW), {}, 1.0, 1.0001)
    with caplog.at_level("ERROR"):
        res = me.evaluate(ctx, ["SMC_ICT", "TREND_PULLBACK", "BREAKOUT_RETEST"])
    assert set(res.results) == {"SMC_ICT", "TREND_PULLBACK", "BREAKOUT_RETEST"}        # all three evaluated
    assert res.errors == {"TREND_PULLBACK": "Boom: simulated TREND_PULLBACK crash"}
    assert res.results["TREND_PULLBACK"].candidate is None
    assert res.results["TREND_PULLBACK"].rejections == ["Strategy error (Boom: simulated TREND_PULLBACK crash)"]
    assert strategy_of(res.candidate) == "SMC_ICT" and res.candidate.context["confirmed_by"] == ["BREAKOUT_RETEST"]
    rec = next(r for r in caplog.records if "failed on" in r.getMessage())
    assert "TREND_PULLBACK" in rec.getMessage() and "EURUSD" in rec.getMessage() and "simulated" in rec.getMessage()
    assert rec.exc_info is not None                                                   # traceback is logged


def test_keyboard_interrupt_is_not_swallowed():
    from config import load_config
    from core.signal_engine import MarketContext, SignalEngine
    me = MultiStrategyEngine(SignalEngine(load_config(), None))

    def stop(name, ctx):
        raise KeyboardInterrupt
    me.evaluate_one = stop
    with pytest.raises(KeyboardInterrupt):
        me.evaluate(MarketContext("EURUSD", None, U(NOW), {}, 1.0, 1.0), ["SMC_ICT"])


# ----------------------------------------------------------------------------- live path, one Telegram signal
@pytest.mark.parametrize("failing,valid", [("TREND_PULLBACK", "SMC_ICT"), ("TREND_PULLBACK", "BREAKOUT_RETEST"),
                                           ("BREAKOUT_RETEST", "SMC_ICT"), ("BREAKOUT_RETEST", "TREND_PULLBACK")])
def test_failing_strategy_does_not_stop_a_valid_signal(cfg, monkeypatch, caplog, failing, valid):
    bot, sent = _bot(cfg, monkeypatch)
    with caplog.at_level("INFO"):
        _scan_with(bot, monkeypatch, {valid: _cand(valid, score=80)}, {failing})
    live = bot.db.open_signals()
    assert len(live) == 1 and strategy_of(live[0]) == valid                           # stored once
    msgs = _signals(sent)
    assert len(msgs) == 1 and msgs[0][2].startswith(LABEL[valid] + "\n")             # exactly one alert
    assert msgs[0][1] == f"signal:{live[0].id}"
    assert f"Strategy {failing} failed on EURUSD: Boom: simulated {failing} crash" in caplog.text
    alerts = [s for s in sent if s[0] == "system"]
    assert len(alerts) == 1 and "failed on EURUSD" in alerts[0][2] and "other strategies continue" in alerts[0][2]
    day = bot.diag.day("2026-11-25")["live"]
    assert day[failing]["errors"] == 1 and day[failing]["candidates"] == 0
    assert day[valid]["errors"] == 0 and day[valid]["signals"] == 1
    assert any("errors" in line for line in bot.diag.summary_lines("2026-11-25"))


def test_both_new_strategies_failing_smc_still_sends(cfg, monkeypatch):
    bot, sent = _bot(cfg, monkeypatch)
    _scan_with(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", score=80)}, set(NEW))
    assert len(_signals(sent)) == 1 and _signals(sent)[0][2].startswith(LABEL["SMC_ICT"])
    day = bot.diag.day("2026-11-25")["live"]
    assert day["TREND_PULLBACK"]["errors"] == day["BREAKOUT_RETEST"]["errors"] == 1
    assert len([s for s in sent if s[0] == "system"]) == 2                            # one alert per strategy


def test_failure_alert_is_rate_limited_and_scanning_continues(cfg, monkeypatch):
    bot, sent = _bot(cfg, monkeypatch)
    _scan_with(bot, monkeypatch, {}, {"BREAKOUT_RETEST"})
    _scan_with(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", score=80)}, {"BREAKOUT_RETEST"},
               when="2026-11-25 10:05:30")
    assert len([s for s in sent if s[0] == "system"]) == 1                            # not repeated every bar
    assert len(_signals(sent)) == 1                                                   # next bar still delivers
    assert bot.diag.day("2026-11-25")["live"]["BREAKOUT_RETEST"]["errors"] == 2


def test_a_failed_strategy_cannot_create_or_hide_a_conflict(cfg, monkeypatch):
    bot, sent = _bot(cfg, monkeypatch)
    _scan_with(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", "BUY", 78), "BREAKOUT_RETEST": _cand("BREAKOUT_RETEST", "BUY", 74)},
               {"TREND_PULLBACK"})
    live = bot.db.open_signals()
    assert len(live) == 1 and strategy_of(live[0]) == "SMC_ICT" and live[0].context["confirmed_by"] == ["BREAKOUT_RETEST"]
    assert len(_signals(sent)) == 1


def test_a_real_conflict_still_blocks_when_another_strategy_fails(cfg, monkeypatch):
    bot, sent = _bot(cfg, monkeypatch)
    _scan_with(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", "BUY", 78), "TREND_PULLBACK": _cand("TREND_PULLBACK", "SELL", 74)},
               {"BREAKOUT_RETEST"})
    assert bot.db.open_signals() == [] and not _signals(sent)


# ----------------------------------------------------------------------------- risk controls with a failing strategy
@pytest.mark.parametrize("failing", NEW)
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_risk_controls_still_enforced_when_a_strategy_fails(cfg, monkeypatch, failing, scenario):
    valid = "BREAKOUT_RETEST" if failing == "TREND_PULLBACK" else "TREND_PULLBACK"
    bot, sent = _bot(cfg, monkeypatch)
    setup, reason = SCENARIOS[scenario]
    setup(bot)
    before = {r.id for r in bot.db.open_signals()}
    _scan_with(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", score=95), valid: _cand(valid, score=95)}, {failing})
    assert not _signals(sent), scenario                                               # still blocked
    assert {r.id for r in bot.db.open_signals()} == before
    day = bot.diag.day("2026-11-25")["live"]
    assert day[failing]["errors"] == 1 and day["SMC_ICT"]["signals"] == day[valid]["signals"] == 0
    assert any(reason in r for r in bot.portfolio_rejections("EURUSD", U(NOW)))


def test_shadow_failures_are_counted_too(cfg, monkeypatch):
    cfg.strategies.breakout_retest_enabled = False
    cfg.strategies.shadow_mode = True
    bot, sent = _bot(cfg, monkeypatch)
    _scan_with(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", score=80)}, {"BREAKOUT_RETEST"})
    assert len(_signals(sent)) == 1                                                   # live unaffected
    assert bot.diag.day("2026-11-25")["shadow"]["BREAKOUT_RETEST"]["errors"] == 1
    assert bot.db.open_signals(source="shadow") == []


def test_daily_report_shows_strategy_errors(cfg, monkeypatch):
    bot, sent = _bot(cfg, monkeypatch)
    _scan_with(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", score=80)}, {"TREND_PULLBACK"})
    text = bot.build_daily_report(U("2026-11-25 21:20"))
    assert "[TREND PULLBACK] 0 sent" in text and "⚠️ 1 errors" in text


# ----------------------------------------------------------------------------- per-strategy log lines
def test_each_strategy_log_line_reports_its_own_result(cfg, monkeypatch, caplog):
    """Regression: the STRATEGY line of every strategy shows THAT strategy's result, failed or not."""
    bot, sent = _bot(cfg, monkeypatch)
    with caplog.at_level("INFO"):
        _scan_with(bot, monkeypatch, {"SMC_ICT": _cand("SMC_ICT", score=80)}, {"TREND_PULLBACK"})
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("STRATEGY EURUSD live")]
    assert sorted(lines) == sorted([
        "STRATEGY EURUSD live [SMC_ICT] SIGNAL",
        "STRATEGY EURUSD live [TREND_PULLBACK] no signal: Strategy error (Boom: simulated TREND_PULLBACK crash)",
        "STRATEGY EURUSD live [BREAKOUT_RETEST] no signal: BREAKOUT_RETEST test rejection",
    ])


# ----------------------------------------------------------------------------- SMC/ICT failing
@pytest.mark.parametrize("valid", NEW)
def test_smc_failure_does_not_stop_the_new_strategies(cfg, monkeypatch, caplog, valid):
    bot, sent = _bot(cfg, monkeypatch)
    calls = []
    fake = _raising({valid: _cand(valid, score=80)}, {"SMC_ICT"})

    def tracking(name, ctx):
        calls.append(name)
        return fake(name, ctx)
    t = U(NOW)
    bot.provider.set_now(t)
    monkeypatch.setattr(bot.multi, "evaluate_one", tracking)
    with caplog.at_level("INFO"):
        bot.scan_symbol("EURUSD", t)
    assert calls == ["SMC_ICT", "TREND_PULLBACK", "BREAKOUT_RETEST"]                  # both still evaluated
    live = bot.db.open_signals()
    assert len(live) == 1 and strategy_of(live[0]) == valid
    msgs = _signals(sent)
    assert len(msgs) == 1 and msgs[0][2].startswith(LABEL[valid] + "\n")             # exactly one alert
    assert "Strategy SMC_ICT failed on EURUSD: Boom: simulated SMC_ICT crash" in caplog.text
    assert "STRATEGY EURUSD live [SMC_ICT] no signal: Strategy error (Boom: simulated SMC_ICT crash)" in caplog.text
    alerts = [s for s in sent if s[0] == "system"]
    assert len(alerts) == 1 and "Strategy SMC/ICT failed on EURUSD" in alerts[0][2]
    day = bot.diag.day("2026-11-25")["live"]
    assert day["SMC_ICT"]["errors"] == 1 and day[valid]["signals"] == 1


def test_smc_failure_with_both_new_strategies_agreeing_sends_one_alert(cfg, monkeypatch):
    bot, sent = _bot(cfg, monkeypatch)
    _scan_with(bot, monkeypatch, {"TREND_PULLBACK": _cand("TREND_PULLBACK", score=77),
                                  "BREAKOUT_RETEST": _cand("BREAKOUT_RETEST", score=82)}, {"SMC_ICT"})
    live = bot.db.open_signals()
    assert len(live) == 1 and strategy_of(live[0]) == "BREAKOUT_RETEST"
    assert live[0].context["confirmed_by"] == ["TREND_PULLBACK"]
    assert len(_signals(sent)) == 1


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_smc_failure_keeps_every_risk_control(cfg, monkeypatch, scenario):
    bot, sent = _bot(cfg, monkeypatch)
    setup, reason = SCENARIOS[scenario]
    setup(bot)
    before = {r.id for r in bot.db.open_signals()}
    _scan_with(bot, monkeypatch, {"TREND_PULLBACK": _cand("TREND_PULLBACK", score=95),
                                  "BREAKOUT_RETEST": _cand("BREAKOUT_RETEST", score=95)}, {"SMC_ICT"})
    assert not _signals(sent) and {r.id for r in bot.db.open_signals()} == before, scenario
