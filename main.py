#!/usr/bin/env python3
"""
Forex & Gold signal bot - command line entry point.

  python main.py run                      live loop (MT5 -> analysis -> Telegram)
  python main.py diagnose                 full MT5/Telegram/data/engine diagnostic report (read-only)
  python main.py check                    quick diagnostics: config, MT5, Telegram, calendar
  python main.py scan [--symbol XAUUSD]   one analysis pass, prints decisions (no Telegram)
  python main.py download --symbol XAUUSD --days 365           MT5 history -> data/history
  python main.py backtest --symbol XAUUSD --data data/history/XAUUSD_M5.csv
  python main.py walkforward --symbol XAUUSD --data ...         walk-forward validation
  python main.py report                   print today's report (and send with --send)
  python main.py review                   trade review -> recommendations (pending approval)
  python main.py recommendations [--approve ID | --reject ID]
  python main.py test-telegram            send a test message
  python main.py backup [--list]          verified, compressed database backup
  python main.py restore --from F --to T  verify and restore a backup into a separate file

SIGNAL-ONLY: no command places orders.
"""
from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from config import BASE_DIR, Config, load_config


def setup_logging(cfg: Config) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    from core.redact import RedactingFormatter, register_secrets, secrets_from_config
    register_secrets(secrets_from_config(cfg))
    fmt = RedactingFormatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(cfg.log_level.upper())
    for h in list(root.handlers):          # replace, and close, any previous handlers (no leaked file handles)
        root.removeHandler(h)
        h.close()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    fh = logging.handlers.RotatingFileHandler(log_dir / "system.log", maxBytes=10_000_000, backupCount=10,
                                              encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    sig = logging.getLogger("signals")
    for h in list(sig.handlers):           # never stack a second signals.log handler on a repeated call
        sig.removeHandler(h)
        h.close()
    sh2 = logging.handlers.RotatingFileHandler(log_dir / "signals.log", maxBytes=10_000_000, backupCount=20,
                                               encoding="utf-8")
    sh2.setFormatter(fmt)
    sig.addHandler(sh2)
    for noisy in ("urllib3", "requests"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
def production_guard(cfg, offline: bool) -> str:
    """Live mode must read real MT5 data. Offline (CSV) runs never send Telegram messages."""
    if cfg.data_provider.lower() == "mt5":
        return ""
    if not offline:
        return (f"DATA_PROVIDER={cfg.data_provider} is not a live data source. Refusing to run the live bot "
                "(it would send signals based on file data). Use DATA_PROVIDER=mt5, or --offline for a dry run.")
    cfg.telegram.bot_token = None          # offline runs never reach Telegram
    cfg.telegram.chat_id = None
    return ""


def cmd_run(cfg, args):
    from core.instance_lock import AlreadyRunning, InstanceLock
    from core.orchestrator import SignalBot
    problem = production_guard(cfg, getattr(args, "offline", False))
    if problem:
        logging.getLogger("main").error(problem)
        return 2
    try:
        lock = InstanceLock(str(BASE_DIR / "data" / "bot.lock")).acquire()
    except AlreadyRunning as exc:
        logging.getLogger("main").error("%s - refusing to start a second instance.", exc)
        return 2
    try:
        SignalBot(cfg).run_forever()
    finally:
        lock.release()


def cmd_check(cfg, args):
    from core.orchestrator import build_provider
    from core.market_data import MarketDataService
    from core.domain import Timeframe
    from integrations.economic_calendar import build_calendar
    from integrations.telegram_bot import TelegramNotifier
    ok = True
    print("== Configuration")
    for p in cfg.validate():
        print("  !", p)
    print("  symbols:", ", ".join(cfg.active_symbols))
    print("== Data provider:", cfg.data_provider)
    try:
        prov = build_provider(cfg)
        if prov.connect():
            md = MarketDataService(prov, cfg)
            for s in cfg.active_symbols:
                bs = md.broker_symbol(s)
                if bs is None:
                    print(f"  x {s}: not found at provider")
                    ok = False
                    continue
                t = md.get_tick(s)
                df = md.get_candles(s, Timeframe.M5, 50)
                spec = md.spec(s)
                sp = f"{spec.to_pips(t.spread):.1f} pips (limit {spec.max_spread_pips:g})" if t else "n/a"
                last = df.index[-1] if df is not None and len(df) else "n/a"
                info = prov.symbol_info(bs) or {}
                extra = "".join(f", {k} {info[k]}" for k in ("contract_size", "stops_level", "spread_float",
                                                             "currency_profit") if info.get(k) is not None)
                print(f"  ok {s} -> {bs}: last M5 bar {last}, spread {sp}, digits {spec.digits}, "
                      f"point {spec.point:g}{extra}")
                if spec.trading_hours:
                    from core.trading_hours import describe
                    print(f"     trading hours: {describe(spec.trading_hours)}")
            prov.shutdown()
        else:
            print("  x could not connect")
            ok = False
    except Exception as exc:
        print("  x", exc)
        ok = False
    print("== Telegram")
    try:
        print("  ", TelegramNotifier(cfg.telegram).test_connection())
    except Exception as exc:
        from core.redact import redact
        print("  x", redact(str(exc)))
        ok = False
    print("== Economic calendar:", cfg.news.calendar_provider)
    cal = build_calendar(cfg.news, str(BASE_DIR / "data"))
    cal.refresh_if_needed(force=True)
    if cal.available:
        now = datetime.now(timezone.utc)
        upcoming = [e for e in cal.events_between(now, now + timedelta(days=7)) if e.is_high]
        print(f"  ok {len(cal.events)} events, {len(upcoming)} high-impact in next 7 days")
        for e in upcoming[:5]:
            print(f"     {e.time:%a %H:%M} UTC {e.currency} {e.title}")
    else:
        print("  x unavailable:", cal.last_error)
        ok = False
    print("== News headlines:", "Finnhub" if cfg.news.finnhub_api_key else "not configured (optional)")
    print("== US yields (FRED):", "configured" if cfg.news.fred_api_key else "not configured (optional, gold macro)")
    print("== DXY symbol:", cfg.mt5.dxy_symbol or "not configured (optional, gold macro)")
    print("RESULT:", "OK" if ok else "PROBLEMS FOUND")
    return 0 if ok else 1


def cmd_diagnose(cfg, args):
    from core.diagnostics import run_diagnostics, write_report
    rep = run_diagnostics(cfg, days=args.days, send_telegram=not args.no_telegram, run_engine=not args.no_engine)
    print(rep.to_console())
    path = write_report(rep)
    print(f"\nFull report: {path}")
    return 0 if rep.ok else 1


def cmd_scan(cfg, args):
    from core.orchestrator import SignalBot
    bot = SignalBot(cfg)
    if not bot.provider.connect():
        print("Cannot connect to provider")
        return 1
    now = bot.provider.now()
    bot.calendar.refresh_if_needed(now)
    symbols = [args.symbol.upper()] if args.symbol else cfg.active_symbols
    from core.domain import Timeframe
    from core.signal_engine import MarketContext
    for s in symbols:
        m5 = bot.market.get_candles(s, Timeframe.M5, cfg.analysis.bars["M5"])
        tick = bot.market.get_tick(s)
        frames = bot._frames(s, m5) if m5 is not None and not m5.empty else None
        if frames is None or tick is None:
            print(f"{s}: data unavailable")
            continue
        ctx = MarketContext(s, bot.market.spec(s), now, frames, tick.bid, tick.ask, bot.portfolio_rejections(s, now))
        res = bot.engine.evaluate(ctx)
        if res.candidate:
            from integrations.telegram_messages import signal_message
            print(signal_message(res.candidate, bot.market.spec(s)))
        else:
            sc = f" (score {res.score:.0f})" if res.score is not None else ""
            print(f"{s}: no signal{sc} - " + "; ".join(res.rejections))
    bot.provider.shutdown()
    return 0


def cmd_sessions(cfg, args):
    """Measure each symbol's trading hours from MT5 bar history (read-only) and compare with the config."""
    from core.domain import Timeframe
    from core.market_data import MarketDataService
    from core.orchestrator import build_provider
    from core.trading_hours import DAYS, describe, observed_sessions
    prov = build_provider(cfg)
    if not prov.connect():
        print("Cannot connect to the data provider")
        return 1
    md = MarketDataService(prov, cfg)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)
    symbols = [args.symbol.upper()] if args.symbol else cfg.active_symbols
    try:
        for sym in symbols:
            df = md.get_range(sym, Timeframe.M5, start, end)
            if df is None or df.empty:
                print(f"{sym}: no M5 bars in the last {args.days} days")
                continue
            obs = observed_sessions(df.index, 5)
            print(f"\n{sym}: {len(df)} M5 bars, {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d} UTC "
                  "(times below are SERVER time, as in MT5 'Specification')")
            print("  day  days  usual open-close  earliest open  latest close")
            for d in DAYS:
                o = obs[d]
                if o["days"]:
                    print(f"  {d.title()}  {o['days']:>4}  {o['usual_open']}-{o['usual_close']:<9}  "
                          f"{o['earliest_open']:>13}  {o['latest_close']:>12}")
                else:
                    print(f"  {d.title()}     0  no bars")
            inst = cfg.instrument(sym)
            if inst.trading_hours:
                print(f"  configured: {describe(inst.trading_hours)}")
    finally:
        prov.shutdown()
    print("\nHolidays and data gaps lower 'days' and move 'earliest/latest'; use the 'usual' columns.")
    return 0


def cmd_strategies_report(cfg, args):
    """Backtest SMC/ICT, Trend Pullback, Breakout Retest alone and combined on real M5 history (read-only).
    Never connects to MT5 or Telegram and never writes bot.db."""
    from backtesting.strategy_report import run_report, write_report
    history = args.history_dir or cfg.csv_data_dir
    symbols = [s.strip().upper() for s in args.symbols.split(",")] if args.symbols else cfg.active_symbols
    rep = run_report(cfg, history, symbols, days=args.days, test_fraction=args.test_fraction,
                     warmup_days=args.warmup_days, calendar_path=args.calendar, jobs=args.jobs,
                     server_offset=args.server_offset)
    if "error" in rep:
        print(f"{rep['error']}: expected <SYMBOL>_M5.csv files in {history}")
        for s, d in rep["data"].items():
            print(f"  {s}: {d.get('status')} ({d.get('file')})")
        return 1
    out = Path(args.out) if args.out else BASE_DIR / "logs" / "reports" / "strategies" / \
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = write_report(rep, out)
    print(f"BACKTEST report (historical data, not shadow, not live): {path}")
    for scen, per in rep["scenarios"].items():
        m = per["test"]["overall"]
        wr = "n/a" if m["win_rate"] is None else f"{100 * m['win_rate']:.1f}%"
        pf = "n/a" if m["profit_factor"] is None else f"{m['profit_factor']:.2f}"
        print(f"  TEST {scen:<16} signals {m['signals']:>4}  win rate {wr:>6}  PF {pf:>5}  net {m['net_r']:+.2f}R  "
              f"max DD {m['max_drawdown_r']:.2f}R  per week {m['per_week']}")
    return 0


def cmd_download(cfg, args):
    from core.orchestrator import build_provider
    from core.market_data import MarketDataService
    from core.domain import Timeframe
    from backtesting.historical_data import download_mt5
    prov = build_provider(cfg)
    if not prov.connect():
        print("Cannot connect to MT5")
        return 1
    md = MarketDataService(prov, cfg)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.days)
    for tf in args.timeframes.split(","):
        tf = Timeframe(tf.strip().upper())
        path = Path(cfg.csv_data_dir) / f"{args.symbol.upper()}_{tf.value}.csv"
        df = download_mt5(md, args.symbol.upper(), tf, start, end, str(path))
        print(f"saved {len(df)} bars -> {path}")
    prov.shutdown()
    return 0


def _load_backtest_inputs(cfg, args):
    from backtesting.historical_data import load_csv
    from core.domain import SymbolSpec
    from integrations.economic_calendar import CSVCalendar, EconomicCalendar
    sym = args.symbol.upper()
    inst = cfg.instrument(sym)
    df = load_csv(args.data, server_utc_offset=args.server_offset, point=inst.point)
    spec = SymbolSpec(sym, sym, inst.point, inst.digits, inst.pip_size, inst.max_spread_pips, inst.is_gold,
                      inst.currencies, inst.commission_pips, inst.slippage_pips, inst.asset_class,
                      inst.exposure_currencies, inst.trading_hours)
    cal = None
    if args.calendar:
        cal = EconomicCalendar(CSVCalendar(args.calendar), max_staleness_hours=1e9)
        cal.refresh_if_needed(force=True)
        if not cal.available:
            raise SystemExit(f"Could not load calendar: {cal.last_error}")
    return sym, df, spec, cal


def cmd_backtest(cfg, args):
    from backtesting.backtest_engine import Backtester
    sym, df, spec, cal = _load_backtest_inputs(cfg, args)
    if args.min_score is not None:
        cfg.scoring.min_score = args.min_score
    bt = Backtester(cfg, calendar=cal, default_spread_pips=args.spread_pips)
    start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc) if args.start else None
    end = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc) if args.end else None
    if start is None:
        start = df.index[0].to_pydatetime() + timedelta(days=45)  # indicator warm-up
    res = bt.run(sym, df, spec, start, end)
    print(res.to_text())
    out = Path(args.out or BASE_DIR / "data" / "backtests")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    res.trades_frame().to_csv(out / f"{sym}_{stamp}_trades.csv", index=False)
    (out / f"{sym}_{stamp}_summary.json").write_text(json.dumps(
        {"stats": res.stats.to_dict(), "assumptions": res.assumptions, "rejections": res.rejections},
        default=str, indent=2))
    print(f"\nTrades written to {out}/{sym}_{stamp}_trades.csv")
    return 0


def cmd_walkforward(cfg, args):
    from backtesting.backtest_engine import Backtester, ReplayParams
    from backtesting.strategy_optimizer import walk_forward
    sym, df, spec, cal = _load_backtest_inputs(cfg, args)
    bt = Backtester(cfg, calendar=cal, default_spread_pips=args.spread_pips)
    data = bt.prepare(sym, df, spec)
    res = walk_forward(bt, data, ReplayParams.from_config(cfg), train_days=args.train_days,
                       test_days=args.test_days, min_trades=args.min_trades)
    print(res.to_text())
    return 0


def cmd_report(cfg, args):
    from core.orchestrator import SignalBot
    from core.market_data import CSVDataProvider
    bot = SignalBot(cfg, provider=CSVDataProvider(cfg.csv_data_dir))
    text = bot.build_daily_report(datetime.now(timezone.utc))
    print(text)
    if args.send:
        bot.notifier.send(text, kind="report")
    return 0


def cmd_review(cfg, args):
    from core.trade_review import TradeReviewer
    from database.database import Database
    db = Database(cfg.database_url)
    findings = TradeReviewer(min_samples=args.min_samples).analyze(db.all_closed())
    for f in findings:
        print(f"[{f.category}] {f.text}")
        if f.category != "info":
            db.add_recommendation(f.category, f.text, f.evidence)
    return 0


def cmd_recommendations(cfg, args):
    from database.database import Database
    db = Database(cfg.database_url)
    if args.approve:
        print("approved" if db.set_recommendation_status(args.approve, "APPROVED") else "not found")
        print("NOTE: approval only records your decision. Apply the change in .env yourself after validation.")
        return 0
    if args.reject:
        print("rejected" if db.set_recommendation_status(args.reject, "REJECTED") else "not found")
        return 0
    for r in db.recommendations():
        print(f"#{r.id} [{r.status}] {r.category}: {r.text}")
    return 0


def _sqlite_path(cfg) -> Path:
    if not cfg.database_url.startswith("sqlite:///"):
        raise SystemExit("backup/restore commands support SQLite only (use pg_dump/pg_restore for PostgreSQL)")
    return Path(cfg.database_url.replace("sqlite:///", ""))


def cmd_backup(cfg, args):
    from database.backup import create_backup, list_backups, read_manifest
    db_path = _sqlite_path(cfg)
    if args.list:
        items = list_backups(cfg.runtime.backup_dir, db_path.stem)
        if not items:
            print(f"No backups in {cfg.runtime.backup_dir}")
        for p in items:
            m = read_manifest(p) or {}
            rows = sum((m.get("counts") or {}).values()) if m else "?"
            print(f"{p.name:44} {p.stat().st_size:>12,} B  rows={rows}  manifest={'yes' if m else 'no'}")
        return 0
    r = create_backup(str(db_path), cfg.runtime.backup_dir, keep=cfg.runtime.backup_keep)
    print(f"Backup: {r.path}")
    print(f"  integrity: {r.integrity} | rows: {sum(r.counts.values()):,} in {len(r.counts)} tables")
    print(f"  size: {r.db_bytes:,} B -> {r.stored_bytes:,} B ({r.ratio:.1f}x, {'compressed' if r.compressed else 'UNCOMPRESSED'})")
    for w in r.warnings:
        print("  warning:", w)
    return 0


def cmd_restore(cfg, args):
    from database.backup import BackupError, restore_backup, verify_backup
    live = _sqlite_path(cfg)
    try:
        if args.verify_only:
            v = verify_backup(args.source)
            print(f"OK: {args.source} | integrity {v['integrity']} | rows {sum(v['counts'].values()):,} | "
                  f"manifest {'matched' if v['manifest'] else 'NOT FOUND'}")
            if not v["manifest"]:
                print("WARNING: no manifest - checksum and record counts could not be verified; "
                      "restoring it requires --allow-no-manifest")
            for t, n in v["counts"].items():
                print(f"  {t:20} {n:>10,}")
            return 0
        if not args.target:
            print("--to is required (or use --verify-only)")
            return 2
        r = restore_backup(args.source, args.target, live_db_path=str(live), overwrite=args.overwrite,
                           replace_live=args.replace_live, lock_path=str(BASE_DIR / "data" / "bot.lock"),
                           safety_backup_dir=cfg.runtime.backup_dir, allow_no_manifest=args.allow_no_manifest)
    except BackupError as exc:
        print(f"RESTORE REFUSED: {exc}")
        return 1
    print(f"Restored {r.source.name} -> {r.target}")
    print(f"  integrity: {r.integrity} | rows: {sum(r.counts.values()):,}")
    for t, n in r.counts.items():
        print(f"  {t:20} {n:>10,}")
    for w in r.warnings:
        print(f"  WARNING: {w}")
    if r.safety_backup:
        print(f"  previous live database: verified safety backup {r.safety_backup}")
    if r.pre_restore_copy:
        print(f"  previous live database file kept as {r.pre_restore_copy} (delete it once you are satisfied)")
    return 0


def cmd_test_telegram(cfg, args):
    from integrations.telegram_bot import TelegramNotifier
    from integrations.telegram_messages import system_message
    n = TelegramNotifier(cfg.telegram, dry_run_path=str(Path(cfg.log_dir) / "telegram_dryrun.log"))
    print(n.test_connection())
    print("sent" if n.send(system_message("ok", "Test message from the signal bot.")) else "failed")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Forex & Gold signal bot (signal-only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--offline", action="store_true", help="allow DATA_PROVIDER=csv (Telegram forced off)")
    p = sub.add_parser("diagnose", help="MT5/Telegram/data/engine diagnostic report (read-only)")
    p.add_argument("--days", type=int, default=60, help="days of XAUUSD history to download and check")
    p.add_argument("--no-telegram", action="store_true", help="do not send the Telegram test message")
    p.add_argument("--no-engine", action="store_true", help="skip the signal-engine pass")
    sub.add_parser("check")
    p = sub.add_parser("scan")
    p.add_argument("--symbol")
    p = sub.add_parser("sessions", help="measure trading hours per weekday from MT5 bar history (read-only)")
    p.add_argument("--symbol")
    p.add_argument("--days", type=int, default=60)
    p = sub.add_parser("strategies-report",
                       help="backtest the three strategies alone and combined on M5 history (read-only)")
    p.add_argument("--history-dir", help="folder with <SYMBOL>_M5.csv (default: CSV_DATA_DIR)")
    p.add_argument("--symbols", help="comma-separated (default: all configured symbols)")
    p.add_argument("--days", type=int, default=365, help="use the last N days of each file")
    p.add_argument("--warmup-days", type=int, default=60, help="history needed before the first evaluation")
    p.add_argument("--test-fraction", type=float, default=0.3, help="last part of the period = out-of-sample TEST")
    p.add_argument("--calendar", help="historical calendar CSV (time_utc,currency,impact,title) for the news filter")
    p.add_argument("--server-offset", type=float, default=0.0, help="hours to subtract (0 for `download` files)")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes (one instrument each)")
    p.add_argument("--out", help="new report folder (default logs/reports/strategies/<UTC>)")
    p = sub.add_parser("download")
    p.add_argument("--symbol", required=True)
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--timeframes", default="M5,M1")
    for name in ("backtest", "walkforward"):
        p = sub.add_parser(name)
        p.add_argument("--symbol", required=True)
        p.add_argument("--data", required=True, help="M5 CSV (MT5 export or generic)")
        p.add_argument("--calendar", help="historical calendar CSV (time_utc,currency,impact,title)")
        p.add_argument("--server-offset", type=float, default=0.0,
                       help="hours to subtract from CSV timestamps (MT5 export in server time: 2 or 3)")
        p.add_argument("--spread-pips", type=float, default=None, help="spread if the data has none")
        if name == "backtest":
            p.add_argument("--start")
            p.add_argument("--end")
            p.add_argument("--min-score", type=float)
            p.add_argument("--out")
        else:
            p.add_argument("--train-days", type=int, default=90)
            p.add_argument("--test-days", type=int, default=30)
            p.add_argument("--min-trades", type=int, default=15)
    p = sub.add_parser("report")
    p.add_argument("--send", action="store_true")
    p = sub.add_parser("review")
    p.add_argument("--min-samples", type=int, default=30)
    p = sub.add_parser("recommendations")
    p.add_argument("--approve", type=int)
    p.add_argument("--reject", type=int)
    p = sub.add_parser("backup", help="verified, compressed SQLite backup (safe while the bot runs)")
    p.add_argument("--list", action="store_true", help="list existing backups")
    p = sub.add_parser("restore", help="verify or restore a backup (never touches the live DB by default)")
    p.add_argument("--from", dest="source", required=True, help="backup file (.db.gz or .db)")
    p.add_argument("--to", dest="target", help="target database file (must not exist unless --overwrite)")
    p.add_argument("--verify-only", action="store_true", help="only check the backup, write nothing")
    p.add_argument("--overwrite", action="store_true",
                   help="allow overwriting an existing file that is NOT a bot database (bot databases are refused)")
    p.add_argument("--allow-no-manifest", action="store_true",
                   help="allow restoring a backup without a manifest (integrity_check only)")
    p.add_argument("--replace-live", action="store_true",
                   help="replace the live database: bot stopped, no other connection open, verified safety "
                        "backup first, automatic rollback on failure")
    sub.add_parser("test-telegram")
    args = ap.parse_args(argv)
    cfg = load_config()
    setup_logging(cfg)
    handler = {
        "run": cmd_run, "diagnose": cmd_diagnose, "check": cmd_check, "sessions": cmd_sessions, "strategies-report": cmd_strategies_report, "scan": cmd_scan, "download": cmd_download,
        "backtest": cmd_backtest, "walkforward": cmd_walkforward, "report": cmd_report,
        "review": cmd_review, "recommendations": cmd_recommendations, "test-telegram": cmd_test_telegram,
        "backup": cmd_backup, "restore": cmd_restore,
    }[args.cmd]
    return handler(cfg, args) or 0


if __name__ == "__main__":
    sys.exit(main())
