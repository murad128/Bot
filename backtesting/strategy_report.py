"""
Strategy comparison BACKTEST on real historical M5 bars (`python main.py strategies-report`).

Scenarios, each replayed as its own portfolio across all instruments with the LIVE portfolio rules
(backtesting/portfolio.py):  SMC_ICT alone | TREND_PULLBACK alone | BREAKOUT_RETEST alone | ALL
(= the live selection: same direction -> highest score, opposite -> STRATEGY_CONFLICT_POLICY).

Evaluation: the period after the warm-up is split by calendar time into TRAIN (first part) and TEST
(last --test-fraction). This command optimises NOTHING: every parameter comes from the configuration,
fixed before the run, so the TEST period is out-of-sample. If you tune settings, tune them on TRAIN
results only and judge them on TEST.

This is a backtest on history. It is not the SHADOW forward test (live bars, source="shadow" in bot.db)
and not live results. Nothing is sent, stored in bot.db, or traded.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

SCENARIOS = {"SMC_ICT": "SMC_ICT", "TREND_PULLBACK": "TREND_PULLBACK", "BREAKOUT_RETEST": "BREAKOUT_RETEST",
             "ALL": "COMBINED"}
STRATS = ("SMC_ICT", "TREND_PULLBACK", "BREAKOUT_RETEST")


def metrics(trades: List, days: float) -> dict:
    from core.performance_analyzer import compute_stats
    s = compute_stats(trades)
    holds = [(t.closed_at - t.time).total_seconds() / 3600 for t in trades if t.closed_at is not None]
    rr = [t.rr for t in trades if t.rr]
    wins = [t.realized_r for t in trades if t.outcome == "WIN"]
    losses = [t.realized_r for t in trades if t.outcome == "LOSS"]
    return {"signals": s.total, "wins": s.wins, "losses": s.losses, "breakeven": s.breakeven,
            "cancelled": s.cancelled, "win_rate": s.win_rate, "profit_factor": s.profit_factor,
            "net_r": round(s.net_r, 2), "expectancy_r": s.expectancy_r, "max_drawdown_r": round(s.max_drawdown_r, 2),
            "avg_planned_rr": round(sum(rr) / len(rr), 2) if rr else None,
            "avg_win_r": round(sum(wins) / len(wins), 2) if wins else None,
            "avg_loss_r": round(sum(losses) / len(losses), 2) if losses else None,
            "avg_reward_risk": (round(-(sum(wins) / len(wins)) / (sum(losses) / len(losses)), 2)
                                if wins and losses and sum(losses) else None),
            "avg_holding_hours": round(sum(holds) / len(holds), 1) if holds else None,
            "per_day": round(s.total / days, 2) if days > 0 else None,
            "per_week": round(s.total * 7 / days, 2) if days > 0 else None}


def _collect_symbol(cfg, history_dir: str, sym: str, days: Optional[int], warmup_days: int,
                    calendar_path: Optional[str], server_offset: float):
    """Worker: load <SYM>_M5.csv, prepare, collect every strategy and the combined selection."""
    import pandas as pd
    from backtesting.backtest_engine import Backtester
    from backtesting.historical_data import load_csv
    from core.domain import SymbolSpec
    path = Path(history_dir) / f"{sym}_M5.csv"
    if not path.exists():
        return sym, None, None, {"file": str(path), "status": "missing"}
    inst = cfg.instrument(sym)
    raw = path.read_bytes()
    df = load_csv(str(path), server_utc_offset=server_offset, point=inst.point)
    if days:
        df = df[df.index >= df.index[-1] - pd.Timedelta(days=days)]
    info = {"file": str(path), "status": "ok", "sha256": hashlib.sha256(raw).hexdigest(), "bars": int(len(df)),
            "first": df.index[0].isoformat() if len(df) else None, "last": df.index[-1].isoformat() if len(df) else None,
            "spread": "per-bar MT5 spread" if df["spread_price"].notna().any() else
                      f"default {0.4 * inst.max_spread_pips:g} pips (no spread column)"}
    if len(df) < 1000:
        info["status"] = "too little data"
        return sym, None, None, info
    spec = SymbolSpec(sym, inst.broker_symbol or sym, inst.point, inst.digits, inst.pip_size, inst.max_spread_pips,
                      inst.is_gold, inst.currencies, inst.commission_pips, inst.slippage_pips, inst.asset_class,
                      inst.exposure_currencies, inst.trading_hours)
    cal = None
    if calendar_path:
        from integrations.economic_calendar import CSVCalendar, EconomicCalendar
        cal = EconomicCalendar(CSVCalendar(calendar_path), max_staleness_hours=1e9)
        cal.refresh_if_needed(force=True)
    bt = Backtester(cfg, calendar=cal)
    data = bt.prepare(sym, df, spec)
    start = (df.index[0] + pd.Timedelta(days=warmup_days)).to_pydatetime()
    rej: Dict[str, Counter] = {}
    out = bt.collect_multi(data, STRATS, start=start, rejections=rej)
    info["evaluated_from"] = start.isoformat()
    return sym, out, {k: dict(v) for k, v in rej.items()}, info


def run_report(cfg, history_dir: str, symbols: List[str], days: Optional[int] = 365, test_fraction: float = 0.3,
               warmup_days: int = 60, calendar_path: Optional[str] = None, jobs: int = 1, server_offset: float = 0.0,
               progress=print) -> dict:
    from core.risk_management import RiskManager
    from backtesting.portfolio import replay_portfolio
    results, data_info, rejections = {}, {}, {}
    args = [(cfg, history_dir, s, days, warmup_days, calendar_path, server_offset) for s in symbols]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            outs = list(ex.map(_collect_symbol, *zip(*args)))
    else:
        outs = []
        for a in args:
            progress(f"collecting {a[2]} ...")
            outs.append(_collect_symbol(*a))
    for sym, out, rej, info in outs:
        data_info[sym] = info
        if out is not None:
            results[sym], rejections[sym] = out, rej
    if not results:
        return {"error": "no usable history", "data": data_info}
    starts = [datetime.fromisoformat(data_info[s]["evaluated_from"]) for s in results]
    ends = [datetime.fromisoformat(data_info[s]["last"]) for s in results]
    t0, t1 = min(starts), max(ends)
    split = t0 + (t1 - t0) * (1 - test_fraction)
    windows = {"train": (t0, split), "test": (split, t1 + timedelta(minutes=5))}
    risk = RiskManager(cfg.risk)
    exposure_of = lambda s: cfg.instrument(s).exposure_currencies  # noqa: E731
    report = {"periods": {k: [a.isoformat(), b.isoformat()] for k, (a, b) in windows.items()},
              "scenarios": {}, "data": data_info, "evaluation_rejections": {}, "trades": []}
    for scen, key in SCENARIOS.items():
        pool = [c for sym in results for c in results[sym][key]]
        report["scenarios"][scen] = {}
        for wname, (a, b) in windows.items():
            cands = [c for c in pool if a <= c.time < b]
            accepted, skipped = replay_portfolio(cands, risk, exposure_of)
            span = (b - a).total_seconds() / 86400
            by_sym = {}
            for s in sorted({c.symbol for c in accepted}):
                by_sym[s] = metrics([c for c in accepted if c.symbol == s], span)
            by_strat = {}
            for s in STRATS:
                sub = [c for c in accepted if c.strategy == s]
                if sub:
                    by_strat[s] = metrics(sub, span)
            report["scenarios"][scen][wname] = {"overall": metrics(accepted, span), "by_symbol": by_sym,
                                                "by_strategy": by_strat, "candidates": len(cands),
                                                "portfolio_skips": dict(skipped.most_common(10))}
            for c in accepted:
                report["trades"].append({"scenario": scen, "period": wname, "symbol": c.symbol,
                                         "strategy": c.strategy, "time": c.time.isoformat(),
                                         "direction": c.direction, "setup": c.setup_type, "score": c.score,
                                         "entry": c.entry, "stop_loss": c.stop_loss, "tp": c.take_profits,
                                         "outcome": c.outcome, "realized_r": c.realized_r,
                                         "closed_at": c.closed_at.isoformat() if c.closed_at else None,
                                         "confirmed_by": c.context.get("confirmed_by", [])})
    total = {s: Counter() for s in list(STRATS) + ["COMBINED"]}
    for rej in rejections.values():
        for s, c in rej.items():
            total[s].update(c)
    report["evaluation_rejections"] = {s: total[s].most_common(10) for s in total}
    report["assumptions"] = {
        "kind": "BACKTEST on historical M5 bars (not shadow, not live)",
        "parameters": "fixed from configuration; nothing optimised in this run; TEST period is out-of-sample",
        "strategies": asdict(cfg.strategies), "risk": asdict(cfg.risk),
        "costs": "spread per bar when the CSV has it, else 40% of the instrument's max spread; slippage and "
                 "commission per instrument (config); buys fill at ask, sells at bid; same-bar SL+TP = SL",
        "news_filter": "historical calendar CSV" if calendar_path else "NOT applied (no historical calendar given)",
        "gold_macro": "not available in backtests (neutral)",
        "missing_bars": "never filled; gaps simply have no bars (sessions, broker hours, crypto 24/7 and "
                        "weekly buffers come from the same gates as live)",
        "outcomes": "simulated on M5 bars from the next bar on; live tracking uses M1",
        "warmup_days": warmup_days, "test_fraction": test_fraction,
    }
    return report


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _num(x, fmt="{:.2f}"):
    return "n/a" if x is None else fmt.format(x)


def to_markdown(rep: dict, generated: str) -> str:
    L = ["# Strategy comparison - BACKTEST on historical data", "",
         f"Generated {generated} UTC. **Backtest** (historical M5 bars), not the shadow forward test and not "
         "live results. Parameters fixed before the run; the TEST period is out-of-sample.", "",
         f"- TRAIN: {rep['periods']['train'][0][:16]} to {rep['periods']['train'][1][:16]}",
         f"- TEST (out-of-sample): {rep['periods']['test'][0][:16]} to {rep['periods']['test'][1][:16]}", ""]
    head = ("| Scenario | Signals | Wins | Losses | Win rate | Avg reward/risk | Profit factor | Net R | Max DD (R) "
            "| Avg hold (h) | Per day | Per week |")
    for w in ("test", "train"):
        L += [f"## {'TEST (out-of-sample)' if w == 'test' else 'TRAIN'} - portfolio of all instruments", "", head,
              "|" + "---|" * 12]
        for scen, per in rep["scenarios"].items():
            m = per[w]["overall"]
            L.append(f"| {scen} | {m['signals']} | {m['wins']} | {m['losses']} | {_pct(m['win_rate'])} | "
                     f"{_num(m['avg_reward_risk'])} | {_num(m['profit_factor'])} | {m['net_r']:+.2f} | "
                     f"{m['max_drawdown_r']:.2f} | {_num(m['avg_holding_hours'], '{:.1f}')} | "
                     f"{_num(m['per_day'])} | {_num(m['per_week'])} |")
        L.append("")
    L += ["## TEST per instrument and strategy", ""]
    for scen, per in rep["scenarios"].items():
        rows = per["test"]["by_symbol"]
        L += [f"### {scen}", "", "| Instrument | Signals | W/L | Win rate | PF | Net R | Max DD | Per week |",
              "|---|---|---|---|---|---|---|---|"]
        for s, m in rows.items():
            L.append(f"| {s} | {m['signals']} | {m['wins']}/{m['losses']} | {_pct(m['win_rate'])} | "
                     f"{_num(m['profit_factor'])} | {m['net_r']:+.2f} | {m['max_drawdown_r']:.2f} | {_num(m['per_week'])} |")
        if scen == "ALL" and per["test"]["by_strategy"]:
            L += ["", "Signals of the combined system by originating strategy:", ""]
            for s, m in per["test"]["by_strategy"].items():
                L.append(f"- {s}: {m['signals']} signals, win rate {_pct(m['win_rate'])}, PF {_num(m['profit_factor'])}, "
                         f"net {m['net_r']:+.2f}R")
        skips = per["test"]["portfolio_skips"]
        if skips:
            L += ["", "Portfolio rules that removed candidates (TEST): " +
                  "; ".join(f"{k} ({v})" for k, v in skips.items())]
        L.append("")
    L += ["## Rejection reasons per strategy (all evaluated bars, first reason)", ""]
    for s, rows in rep["evaluation_rejections"].items():
        L.append(f"**{s}**: " + ("; ".join(f"{r} ({n})" for r, n in rows) or "-"))
        L.append("")
    L += ["## Data", "", "| Instrument | Status | Bars | From | To | Spread |", "|---|---|---|---|---|---|"]
    for s, d in sorted(rep["data"].items()):
        L.append(f"| {s} | {d.get('status')} | {d.get('bars', '')} | {(d.get('first') or '')[:16]} | "
                 f"{(d.get('last') or '')[:16]} | {d.get('spread', '')} |")
    L += ["", "## Assumptions and limitations", ""] + [f"- **{k}**: {v}" for k, v in rep["assumptions"].items()
                                                        if k not in ("strategies", "risk")]
    L += ["- A higher signal count alone is not an improvement: compare win rate, profit factor, drawdown and "
          "net R on the TEST period, per instrument, and keep enough trades for a meaningful comparison.", ""]
    return "\n".join(L)


def write_report(rep: dict, out_dir: Path) -> Path:
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {out_dir}")
    out_dir.mkdir(parents=True)
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    (out_dir / "report.md").write_text(to_markdown(rep, generated), encoding="utf-8")
    (out_dir / "report.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return out_dir / "report.md"
