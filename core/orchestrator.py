"""
Live orchestration loop.

Every SCAN_INTERVAL_S seconds:
  1. ensure the data provider is connected (auto-reconnect, alert on failure)
  2. refresh the economic calendar / headlines; send upcoming-event alerts
  3. advance every open signal with new closed M1 bars (TP/SL/BE/expiry),
     cancel open signals invalidated before TP1, send event notifications
  4. for each symbol whose M5 bar just closed: run the full analysis and,
     if a signal passes every gate, store it and send it to Telegram
  5. daily report, trade review, database backup, outbox retry

The bot never sends orders. Every notification has a dedup key, so restarts
or retries never produce duplicate messages.
"""
from __future__ import annotations

import dataclasses
import logging
import signal as _signal
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

from config import BASE_DIR, Config
from core.domain import Direction, Timeframe
from core.fundamental_analysis import FundamentalAnalyzer
from core.market_data import DataProvider, MarketDataService
from core.performance_analyzer import (best_of, breakdown, compute_stats, day_activity, fmt_pct,
                                       open_trades)
from core.risk_management import RiskManager
from core.sessions import is_fx_market_open, session_label
from core.signal_engine import MarketContext, SignalEngine, prepare_frame
from core.signal_tracker import SignalTracker
from core.strategy_diagnostics import StrategyDiagnostics
from core.strategies import label_of
from core.strategy_selector import MultiStrategyEngine, live_strategies, shadow_strategies, strategy_of
from core.trade_review import TradeReviewer, review_signal
from database.database import Database, _aware
from integrations import telegram_messages as tm
from integrations.economic_calendar import EconomicCalendar, build_calendar
from integrations.macro_data import FredClient, MacroDataService
from integrations.news_provider import NewsProvider, build_news_provider
from integrations.telegram_bot import TelegramNotifier

log = logging.getLogger(__name__)

SCAN_TFS = (Timeframe.M5, Timeframe.M15, Timeframe.H1, Timeframe.H4, Timeframe.D1)


def build_provider(cfg: Config) -> DataProvider:
    if cfg.data_provider.lower() == "csv":
        from core.market_data import CSVDataProvider
        return CSVDataProvider(cfg.csv_data_dir)
    from integrations.mt5_connector import MT5DataProvider
    return MT5DataProvider(cfg.mt5, state_path=str(BASE_DIR / "data" / "mt5_server_offset.json"))


class SignalBot:
    def __init__(self, cfg: Config, provider: Optional[DataProvider] = None, db: Optional[Database] = None,
                 notifier: Optional[TelegramNotifier] = None, calendar: Optional[EconomicCalendar] = None,
                 news: Optional[NewsProvider] = None):
        self.cfg = cfg
        self.db = db or Database(cfg.database_url)
        self.provider = provider or build_provider(cfg)
        self.market = MarketDataService(self.provider, cfg)
        self.calendar = calendar or build_calendar(cfg.news, str(BASE_DIR / "data"))
        self.news = news or build_news_provider(cfg.news)
        self.macro = MacroDataService(FredClient(cfg.news.fred_api_key), self.market, cfg.mt5.dxy_symbol)
        self.fund = FundamentalAnalyzer(cfg.news, self.calendar, self.macro, self.news)
        self.risk = RiskManager(cfg.risk)
        self.engine = SignalEngine(cfg, self.fund, self.risk)
        self.multi = MultiStrategyEngine(self.engine)
        self.diag = StrategyDiagnostics(self.db)
        self._last_strategy_eval: Dict[str, str] = {}
        self.tracker = SignalTracker(self.db, cfg.risk)
        self.notifier = notifier or TelegramNotifier(cfg.telegram, self.db,
                                                     dry_run_path=str(Path(cfg.log_dir) / "telegram_dryrun.log"))
        self.reviewer = TradeReviewer()
        self._stop = threading.Event()
        self._alert_times: Dict[str, float] = {}
        self._last_headline_poll = 0.0
        self._last_headline_time: Optional[datetime] = None
        self._last_eval: Dict[str, str] = {}
        self.started_at = datetime.now(timezone.utc)

    # ------------------------------------------------------------------ lifecycle
    def stop(self, *_):
        log.info("Shutdown requested")
        self._stop.set()

    def install_signal_handlers(self):
        for sig in (_signal.SIGINT, _signal.SIGTERM):
            try:
                _signal.signal(sig, self.stop)
            except (ValueError, OSError):  # not in main thread / unsupported
                pass

    def run_forever(self) -> None:
        self.install_signal_handlers()
        for p in self.cfg.validate():
            log.warning("Config: %s", p)
        while not self._stop.is_set() and not self.provider.connect():
            self.alert("connect", "error", f"Cannot connect to data provider '{self.provider.name}'. Retrying in 60s.")
            self._stop.wait(60)
        if self._stop.is_set():
            return
        self._record_settings()                      # learning capture: isolated, never affects signals
        self._register_commands()
        self.notifier.start_polling()
        self.notifier.send(tm.system_message("ok", f"Signal bot started. Monitoring: {', '.join(self.cfg.active_symbols)}"),
                           kind="system")
        try:
            while not self._stop.is_set():
                t0 = time.monotonic()
                try:
                    self.tick()
                except Exception as exc:
                    log.exception("Main loop error: %s", exc)
                    self.alert("loop", "error", f"Main loop error: {exc}")
                self._stop.wait(max(1.0, self.cfg.runtime.scan_interval_s - (time.monotonic() - t0)))
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        try:
            self.notifier.send(tm.system_message("info", "Signal bot stopped."), kind="system")
        except Exception:
            pass
        self.notifier.stop()
        self.provider.shutdown()
        log.info("Shutdown complete")

    # ------------------------------------------------------------------ learning capture (L1.1a)
    def _record_settings(self) -> Optional[str]:
        """Store the settings fingerprint once at start-up. Errors are logged only (no alert, no effect)."""
        if not self.cfg.runtime.learning_capture:
            return None
        try:
            from core.learning.fingerprint import record_settings
            self.settings_fingerprint = record_settings(self.db, self.cfg)
            return self.settings_fingerprint
        except Exception as exc:
            log.warning("Learning capture: settings fingerprint not recorded: %s", exc)
            return None

    def _archive_calendar(self, now: datetime) -> None:
        """Archive the events of a SUCCESSFUL calendar refresh. Errors are logged only."""
        if not self.cfg.runtime.learning_capture:
            return
        try:
            from core.learning.calendar_archive import archive_events
            archive_events(self.db, self.calendar.events, now)
        except Exception as exc:
            log.warning("Learning capture: calendar archive failed: %s", exc)

    def _capture_snapshot(self, signal_id: int, candidate, ctx) -> None:
        """L1.1b: market/SMC/news + indicator snapshot of a new signal. Runs after the signal was sent;
        errors are logged only and never affect the signal."""
        if not self.cfg.runtime.learning_capture:
            return
        try:
            from core.learning.capture import capture_signal
            fp = getattr(self, "settings_fingerprint", None) or self._record_settings()
            expected = list(SCAN_TFS) + ([Timeframe.M1] if self.cfg.analysis.use_m1 else [])
            capture_signal(self.db, self.engine, self.calendar, self.cfg, signal_id, candidate, ctx, fp, expected)
        except Exception as exc:
            log.warning("Learning capture: snapshot of signal %s failed: %s", signal_id, exc)

    # ------------------------------------------------------------------ alerts
    def alert(self, kind: str, level: str, text: str) -> None:
        """System alert, rate-limited per kind."""
        now = time.monotonic()
        cooldown = self.cfg.runtime.error_alert_cooldown_min * 60
        if now - self._alert_times.get(kind, -1e9) < cooldown:
            return
        self._alert_times[kind] = now
        from core.redact import redact
        text = redact(text)
        log.log(logging.ERROR if level == "error" else logging.WARNING, text)
        self.notifier.send(tm.system_message(level, text), kind="system")

    # ------------------------------------------------------------------ main tick
    def tick(self, now: Optional[datetime] = None) -> None:
        now = now or self.provider.now()
        if not self.market.ensure_connected():
            self.alert("disconnected", "error", f"Data provider '{self.provider.name}' disconnected; reconnect failed.")
            return
        if self.calendar.refresh_if_needed(now):
            self._archive_calendar(now)              # learning capture: isolated, never affects signals
        if not self.calendar.available and self.cfg.news.calendar_provider != "none":
            self.alert("calendar", "warning", f"Economic calendar unavailable ({self.calendar.last_error}). "
                       + ("New signals are blocked until it recovers." if self.fund.block_if_unavailable
                          else "Signals continue WITHOUT news filtering."))
        self.poll_headlines(now)
        self.send_news_alerts(now)
        # FX/gold follow the FX week; crypto (24/7) is scanned and tracked every day, weekends included
        fx_open = is_fx_market_open(now)
        open_symbols = [s for s in self.cfg.active_symbols if fx_open or self.cfg.instrument(s).trades_24_7]
        if open_symbols:
            self.update_open_signals(now)
            for sym in open_symbols:
                if self._stop.is_set():
                    break
                try:
                    self.scan_symbol(sym, now)
                except Exception as exc:
                    log.exception("Scan %s failed: %s", sym, exc)
                    self.alert(f"scan:{sym}", "warning", f"Analysis of {sym} failed: {exc}")
        self.maybe_daily_tasks(now)
        self.diag.flush()
        self.notifier.flush_outbox()

    # ------------------------------------------------------------------ analysis
    def _frames(self, symbol: str, m5) -> Optional[Dict[Timeframe, object]]:
        frames = {Timeframe.M5: prepare_frame(m5)}
        tfs = list(SCAN_TFS[1:]) + ([Timeframe.M1] if self.cfg.analysis.use_m1 else [])
        for tf in tfs:
            df = self.market.get_candles(symbol, tf, self.cfg.analysis.bars.get(tf.value, 600))
            if df is None or df.empty:
                return None
            frames[tf] = prepare_frame(df)
        return frames

    def portfolio_rejections(self, symbol: str, now: datetime, source: str = "live",
                             strategy: Optional[str] = None) -> List[str]:
        if source != "live":
            return self._shadow_portfolio_rejections(symbol, now, source, strategy)
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        todays = [{"symbol": s.symbol} for s in self.db.signals_between(day_start, now + timedelta(seconds=1))]
        active = [{"symbol": s.symbol, "currencies": self.cfg.instrument(s.symbol).exposure_currencies}
                  for s in self.db.open_signals()]
        return self.risk.check_limits(symbol, self.cfg.instrument(symbol).exposure_currencies, now, todays, active,
                                      self.db.consecutive_losses(since=day_start), self.db.last_signal_time(symbol))

    def _shadow_portfolio_rejections(self, symbol: str, now: datetime, source: str, strategy: str) -> List[str]:
        """The SAME limits, computed only from this strategy's own shadow records: a shadow strategy behaves
        as if it ran alone, and live records / live limits never see shadow ones (and vice versa)."""
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        mine = lambda rows: [r for r in rows if strategy_of(r) == strategy]  # noqa: E731
        todays = mine(self.db.signals_between(day_start, now + timedelta(seconds=1), source=source))
        active = [{"symbol": s.symbol, "currencies": self.cfg.instrument(s.symbol).exposure_currencies}
                  for s in mine(self.db.open_signals(source=source))]
        closed = sorted((r for r in mine(self.db.closed_between(day_start, now + timedelta(seconds=1), source=source))
                         if r.outcome in ("WIN", "LOSS", "BREAKEVEN")), key=lambda r: _aware(r.closed_at))
        losses = 0
        for r in reversed(closed):
            if r.outcome != "LOSS":
                break
            losses += 1
        recent = [r for r in mine(self.db.signals_between(now - timedelta(days=2), now + timedelta(seconds=1),
                                                          source=source)) if r.symbol == symbol]
        last = max((_aware(r.created_at) for r in recent), default=None)
        return self.risk.check_limits(symbol, self.cfg.instrument(symbol).exposure_currencies, now,
                                      [{"symbol": r.symbol} for r in todays], active, losses, last)

    def _log_strategy(self, symbol: str, mode: str, name: str, res) -> None:
        txt = ("SIGNAL" if res.candidate is not None else
               f"no signal: {res.rejections[0] if res.rejections else '-'}")
        key = f"{symbol}:{mode}:{name}"
        if self._last_strategy_eval.get(key) != txt:
            log.info("STRATEGY %s %s [%s] %s", symbol, mode, name, txt)
            self._last_strategy_eval[key] = txt

    def scan_shadow(self, symbol: str, now: datetime, ctx) -> List:
        """SHADOW forward test: evaluate the not-yet-live strategies on the same live bars. Their signals are
        stored with source="shadow", tracked, never sent to Telegram and never part of any live limit.
        Any error is logged only, so shadow mode can never disturb the live bot."""
        stored = []
        day = now.date().isoformat()
        for name in shadow_strategies(self.cfg):
            try:
                sctx = dataclasses.replace(ctx, portfolio_rejections=self.portfolio_rejections(
                    symbol, now, source="shadow", strategy=name))
                res = self.multi.evaluate_one(name, sctx)
                rec = self.tracker.register(res.candidate, source="shadow") if res.candidate is not None else None
                self.diag.record(day, "shadow", name, res, signal=rec is not None)
                self._log_strategy(symbol, "shadow", name, res)
                if rec is not None:
                    log.info("SHADOW signal #%s %s %s [%s] score %.0f (not sent)", rec.id, symbol, rec.direction,
                             name, rec.score)
                    stored.append(rec)
            except Exception as exc:
                log.warning("Shadow strategy %s on %s failed (live unaffected): %s", name, symbol, exc)
                self.diag.record(day, "shadow", name, None, error=f"{type(exc).__name__}: {exc}")
        return stored

    def scan_symbol(self, symbol: str, now: datetime):
        m5 = self.market.get_candles(symbol, Timeframe.M5, self.cfg.analysis.bars["M5"])
        if m5 is None or m5.empty or not self.market.is_new_bar(symbol, Timeframe.M5, m5):
            return None
        last_close = m5.index[-1] + Timeframe.M5.delta
        if now - last_close.to_pydatetime() > timedelta(minutes=15):
            log.info("%s: latest M5 bar is stale (%s) - skipping", symbol, last_close)
            return None
        tick = self.market.get_tick(symbol)
        if tick is None or self.market.tick_is_stale(tick, self.cfg.runtime.stale_tick_seconds):
            log.info("%s: no fresh tick - skipping", symbol)
            return None
        frames = self._frames(symbol, m5)
        if frames is None:
            log.warning("%s: incomplete multi-timeframe data", symbol)
            return None
        spec = self.market.spec(symbol)
        ctx = MarketContext(symbol, spec, now, frames, tick.bid, tick.ask, self.portfolio_rejections(symbol, now))
        names = live_strategies(self.cfg)
        multi = self.multi.evaluate(ctx, names)
        res = multi.results["SMC_ICT"]                   # the per-symbol log line keeps its SMC/ICT meaning
        cand = multi.candidate
        if cand is not None:
            summary = f"score={cand.score:.0f} SIGNAL"
            direction = cand.direction.value
        else:
            reason = multi.conflict or (res.rejections[0] if res.rejections else "-")
            summary = (f"score={res.score:.0f} " if res.score is not None else "") + f"no signal: {reason}"
            direction = res.direction.value if res.direction else "-"
        if self._last_eval.get(symbol) != summary:
            log.info("%s %s %s", symbol, direction, summary)
            self._last_eval[symbol] = summary
        if multi.conflict:
            log.info("%s: %s", symbol, multi.conflict)
        rec = self.tracker.register(cand) if cand is not None else None
        day = now.date().isoformat()
        for name in names:
            r = multi.results[name]                      # THIS strategy's own result (an error becomes its result)
            self.diag.record(day, "live", name, r, signal=rec is not None and strategy_of(cand) == name,
                             conflict=multi.conflict if r.candidate is not None else None,
                             error=multi.errors.get(name))
            if len(names) > 1:
                self._log_strategy(symbol, "live", name, r)
        for name, err in multi.errors.items():           # isolated failure: visible, rate-limited per strategy
            self.alert(f"strategy:{name}", "warning",
                       f"Strategy {label_of(name)} failed on {symbol} ({err}); the other strategies continue.")
        self.scan_shadow(symbol, now, ctx)
        out = res if len(names) == 1 else multi           # SMC/ICT only (default): same result as before
        if rec is None:
            return out
        msg = tm.signal_message(cand, spec, rec.id)
        self.notifier.send(msg, kind="signal", key=f"signal:{rec.id}")
        self._capture_snapshot(rec.id, cand, ctx)            # learning capture: after delivery, isolated
        return out

    # ------------------------------------------------------------------ tracking
    def update_open_signals(self, now: datetime) -> None:
        fx_open = is_fx_market_open(now)
        for rec in self.db.open_signals():
            if not fx_open and not self.cfg.instrument(rec.symbol).trades_24_7:
                continue                    # FX/gold: no bars while the FX market is closed
            try:
                self._update_signal(rec, now)
            except Exception as exc:
                log.exception("Tracking signal %s failed: %s", rec.id, exc)
                self.alert(f"track:{rec.id}", "warning", f"Tracking of signal #{rec.id} failed: {exc}")
        self.update_shadow_signals(now, fx_open)

    def update_shadow_signals(self, now: datetime, fx_open: bool) -> None:
        """Track open SHADOW signals with the same rules, silently (no Telegram, no alerts)."""
        try:
            rows = self.db.open_signals(source="shadow")
        except Exception as exc:
            log.warning("Shadow tracking skipped: %s", exc)
            return
        for rec in rows:
            if not fx_open and not self.cfg.instrument(rec.symbol).trades_24_7:
                continue
            try:
                self._update_signal(rec, now, notify=False)
            except Exception as exc:
                log.warning("Tracking shadow signal %s failed (live unaffected): %s", rec.id, exc)

    def _update_signal(self, rec, now: datetime, notify: bool = True) -> None:
        spec = self.market.spec(rec.symbol)
        last = _aware(rec.last_checked_at) or _aware(rec.created_at)
        minutes = int((now - last).total_seconds() // 60) + 5
        bars = self.market.get_candles(rec.symbol, Timeframe.M1, max(10, min(minutes, 5000)))
        tick = self.market.get_tick(rec.symbol)
        spread = tick.spread if tick else rec.spread
        events = self.tracker.update_with_bars(rec, bars, spread) if bars is not None and not bars.empty else []
        for e in events if notify else ():
            self.notifier.send(tm.event_message(rec, e.kind, e.price, e.r, spec.digits), kind="event",
                               key=f"event:{rec.id}:{e.kind}")
        if rec.outcome == "OPEN" and rec.tp_hits == 0 and tick is not None:
            m15 = self.market.get_candles(rec.symbol, Timeframe.M15, self.cfg.analysis.bars["M15"])
            if m15 is not None and len(m15) > 50:
                reason = self.engine.invalidation_reason(rec.symbol, Direction(rec.direction),
                                                         _aware(rec.created_at), prepare_frame(m15))
                if reason:
                    px = tick.bid if rec.direction == "BUY" else tick.ask
                    ev = self.tracker.cancel(rec, px, now, reason)
                    if ev and notify:
                        self.notifier.send(tm.event_message(rec, "CANCELLED", px, ev.r, spec.digits, reason),
                                           kind="event", key=f"event:{rec.id}:CANCELLED")
        if rec.outcome != "OPEN" and not (rec.review or {}).get("notes"):
            rec.review = dict(rec.review or {}, **review_signal(rec))
            self.db.save_signal(rec)

    # ------------------------------------------------------------------ news
    def send_news_alerts(self, now: datetime) -> None:
        if not self.calendar.available:
            return
        horizon = max(self.cfg.news.alert_lead_minutes or [0])
        events = [e for e in self.calendar.events_between(now, now + timedelta(minutes=horizon + 1)) if e.is_high]
        for e in events:
            mins = int((e.time - now).total_seconds() // 60)
            for lead in sorted(self.cfg.news.alert_lead_minutes):
                if mins <= lead:
                    syms = [s for s in self.cfg.active_symbols if e.currency in self.cfg.instrument(s).currencies]
                    if syms:
                        self.notifier.send(tm.news_alert_message(e, max(mins, 0), syms), kind="news",
                                           key=f"news:{e.key}:{lead}")
                    break

    def poll_headlines(self, now: datetime) -> None:
        if not self.news.available:
            return
        if time.monotonic() - self._last_headline_poll < self.cfg.news.headline_poll_minutes * 60:
            return
        self._last_headline_poll = time.monotonic()
        try:
            items = self.news.latest(since=self._last_headline_time or now - timedelta(hours=2))
        except Exception as exc:
            log.warning("Headline poll failed: %s", exc)
            return
        if items:
            self._last_headline_time = items[-1].time
        risky = [i for i in items if i.risk_keywords]
        self.fund.recent_headlines = (self.fund.recent_headlines + risky)[-50:]
        for item in risky[-3:]:
            self.notifier.send(tm.headline_message(item), kind="headline", key=f"headline:{item.id}")

    # ------------------------------------------------------------------ daily
    def maybe_daily_tasks(self, now: datetime) -> None:
        hh, mm = (int(x) for x in self.cfg.runtime.daily_report_utc.split(":"))
        report_time = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if now < report_time:
            return
        day = now.date().isoformat()
        # Weekdays: always. Weekends: only when a 24/7 (crypto) instrument is enabled, so FX-only
        # set-ups keep their weekday-only reports.
        report_due = now.weekday() < 5 or self.has_24_7_symbols
        if report_due and self.db.kv_get("last_daily_report") != day:
            self.send_daily_report(now)
            self.run_review()
            for line in self.diag.summary_lines(day) if getattr(self, "diag", None) else []:
                log.info("Strategy summary %s: %s", day, line)
        else:
            report_due = False
        # The database is backed up once every day, weekends included (own marker, so a report that
        # was already sent today never suppresses the backup and vice versa). The day is marked only
        # after a successful backup; a failed one is retried at a later check (BACKUP_RETRY_MINUTES).
        if self.db.kv_get("last_daily_backup") != day:
            self._daily_backup(day)
        if report_due:
            self.db.kv_set("last_daily_report", day)

    def _daily_backup(self, day: str) -> bool:
        retry_at = getattr(self, "_backup_retry_at", None)
        if retry_at is not None and time.monotonic() < retry_at:
            return False                                 # failed recently: wait before retrying
        try:
            self.db.backup(self.cfg.runtime.backup_dir, self.cfg.runtime.backup_keep)
        except Exception as exc:
            self._backup_retry_at = time.monotonic() + 60 * max(0, self.cfg.runtime.backup_retry_minutes)
            self.alert("backup", "warning", f"Database backup failed (will retry): {exc}")
            return False
        # success (or a deliberate skip for a non-SQLite database, which a retry cannot change)
        self._backup_retry_at = None
        self.db.kv_set("last_daily_backup", day)
        return True

    @property
    def has_24_7_symbols(self) -> bool:
        return any(self.cfg.instrument(s).trades_24_7 for s in self.cfg.active_symbols)

    def build_daily_report(self, now: datetime) -> str:
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        end = start + timedelta(days=1)
        created = self.db.signals_between(start, end)
        closed = self.db.closed_between(start, end)
        by_symbol = breakdown(closed, "symbol")
        by_session = breakdown(closed, "session_bucket")
        all_time = compute_stats(self.db.all_closed())
        # TP milestones and realised R by EVENT time (open trades included), read-only
        activity = day_activity(self.db.active_between(start, end), start, end, self.cfg.risk.tp_close_fractions)
        opens = open_trades(self.db.open_signals())
        return tm.daily_report_message(start.date().isoformat(), compute_stats(created), compute_stats(closed),
                                       by_symbol, by_session, best_of(by_symbol), best_of(by_session),
                                       len(opens), all_time, activity=activity, open_list=opens,
                                       weekend_note=now.weekday() >= 5 and self.has_24_7_symbols,
                                       strategy_section=self.strategy_section(start, end))

    def strategy_section(self, start: datetime, end: datetime) -> Optional[str]:
        """Per-strategy summary for the daily report: live results and (clearly separated) SHADOW forward test."""
        try:
            live_closed = self.db.closed_between(start, end)
            live_created = self.db.signals_between(start, end)
            sh_created = self.db.signals_between(start, end, source="shadow")
            sh_closed = self.db.closed_between(start, end, source="shadow")
            sh_all = self.db.all_closed(source="shadow")
            diag = getattr(self, "diag", None)
            day = diag.day(start.date().isoformat()) if diag is not None else {}
            return tm.strategy_report_section(live_created, live_closed, sh_created, sh_closed, sh_all, day,
                                              strategy_of)
        except Exception as exc:                       # reporting only: never break the daily report
            log.warning("Strategy section of the daily report failed: %s", exc)
            return None

    def send_daily_report(self, now: datetime) -> None:
        text = self.build_daily_report(now)
        self.notifier.send(text, kind="report", key=f"daily:{now.date().isoformat()}")

    def run_review(self) -> List[str]:
        findings = self.reviewer.analyze(self.db.all_closed())
        new = []
        for f in findings:
            if f.category == "info":
                continue
            if self.db.add_recommendation(f.category, f.text, f.evidence):
                new.append(f.text)
        if new:
            body = "\n".join(f"• {tm.esc(t)}" for t in new[:5])
            self.notifier.send("🧠 <b>Trade review – new recommendations (pending approval)</b>\n" + body +
                               "\n<i>Nothing is changed automatically. Validate with walk-forward before applying.</i>",
                               kind="review")
        return new

    # ------------------------------------------------------------------ commands
    def status_text(self) -> str:
        open_sigs = self.db.open_signals()
        stats = compute_stats(self.db.all_closed())
        now = datetime.now(timezone.utc)
        if is_fx_market_open(now):
            session = session_label(now)
        else:
            session = "FX closed (weekend)" + (" - crypto 24/7 only" if self.has_24_7_symbols else "")
        return (f"🤖 <b>Status</b>\nProvider: {self.provider.name} "
                f"({'connected' if self.provider.is_connected() else 'DISCONNECTED'})\n"
                f"Calendar: {'OK' if self.calendar.available else 'UNAVAILABLE'}\n"
                f"Session: {session}\n"
                f"Strategies: live {', '.join(live_strategies(self.cfg))}"
                f"{'; shadow ' + ', '.join(shadow_strategies(self.cfg)) if shadow_strategies(self.cfg) else ''}\n"
                f"Open signals: {len(open_sigs)}\n"
                f"All-time resolved: {stats.resolved}, WR {fmt_pct(stats.win_rate)}, {stats.net_r:+.2f}R\n"
                f"Uptime since {self.started_at:%Y-%m-%d %H:%M} UTC")

    def active_text(self) -> str:
        rows = self.db.open_signals()
        if not rows:
            return "No active signals."
        return "\n".join(f"#{r.id} {r.symbol} {r.direction} entry {r.entry} SL {r.current_sl} "
                         f"TP hits {r.tp_hits} ({r.status})" for r in rows)

    def _register_commands(self) -> None:
        n = self.notifier
        n.register_command("status", self.status_text)
        n.register_command("active", self.active_text)
        n.register_command("report", lambda: self.build_daily_report(datetime.now(timezone.utc)))
        n.register_command("help", lambda: "/status – bot health\n/active – open signals\n/report – today's report")
