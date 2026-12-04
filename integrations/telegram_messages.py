"""Telegram message templates (HTML parse mode)."""
from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Dict, List, Optional

from core.domain import SignalCandidate, SymbolSpec
from core.performance_analyzer import DayActivity, OpenTrade, Stats, fmt_pct, fmt_pf
from core.strategies import label_of

DISCLAIMER = ("<i>Signal only - not financial advice. No result is guaranteed; "
              "the score measures confluence, not probability of success.</i>")


def esc(x) -> str:
    return html.escape(str(x), quote=False)


def _icon(symbol: str, direction: str) -> str:
    if symbol.startswith("XAU"):
        return "🟡"
    return "🟢" if direction == "BUY" else "🔴"


def _p(price: float, digits: int) -> str:
    return f"{price:.{digits}f}"


def signal_message(c: SignalCandidate, spec: SymbolSpec, signal_id: Optional[int] = None) -> str:
    p, dg = c.plan, spec.digits
    tps = "\n".join(f"TP{i + 1}: {_p(t, dg)}  ({p.rr_targets[i]:.1f}R)" for i, t in enumerate(p.take_profits))
    reasons = "\n".join(f"• {esc(r)}" for r in c.reasons[:10])
    warn = ""
    if c.warnings:
        warn = "\n\n⚠️ <b>Cautions:</b>\n" + "\n".join(f"• {esc(w)}" for w in c.warnings[:6])
    sl_pips = spec.to_pips(p.risk)
    # crypto "pips" are an arbitrary per-coin unit: show the stop distance in price instead
    sl_dist = f"{_p(p.risk, dg)} in price" if getattr(spec, "is_crypto", False) else f"{sl_pips:.1f} pips"
    head = f"{_icon(c.symbol, c.direction.value)} <b>{esc(c.symbol)} – {c.direction.value} SIGNAL</b>"
    if signal_id is not None:
        head += f"  <code>#{signal_id}</code>"
    ctx = c.context or {}
    strategy = ctx.get("strategy") or "SMC_ICT"
    why = f"<b>Why:</b> {esc(ctx['explanation'])}\n" if ctx.get("explanation") else ""
    also = ""
    if ctx.get("confirmed_by"):
        also = "<b>Also confirmed by:</b> " + ", ".join(esc(label_of(s)) for s in ctx["confirmed_by"]) + "\n"
    return (
        f"<b>[{esc(label_of(strategy))}]</b>\n"
        f"{head}\n\n"
        f"<b>Direction:</b> {c.direction.value}\n"
        f"<b>Entry:</b> {_p(p.entry_low, dg)} – {_p(p.entry_high, dg)} (ref {_p(p.entry, dg)})\n"
        f"<b>Stop Loss:</b> {_p(p.stop_loss, dg)}  ({sl_dist})\n\n"
        f"<b>Take Profit:</b>\n{tps}\n\n"
        f"<b>Risk/Reward:</b> 1:{p.primary_rr:.1f}\n"
        f"<b>Timeframe:</b> {c.entry_timeframe} / {c.confirm_timeframe}\n"
        f"<b>Market Trend:</b> {esc(c.trend_label)}\n"
        f"<b>Setup:</b> {esc(c.setup_type.replace('_', ' ').title())}\n"
        f"<b>Signal Score:</b> {c.score:.0f}/100 ({esc(c.grade)})\n"
        f"{why}{also}\n"
        f"<b>Technical Reasons:</b>\n{reasons}"
        f"{warn}\n\n"
        f"<b>Session:</b> {esc(c.session)}\n"
        f"<b>Signal Status:</b> ACTIVE\n"
        f"<b>Time:</b> {c.created_at:%Y-%m-%d %H:%M} UTC\n\n"
        f"{DISCLAIMER}"
    )


_EVENT_TEXT = {
    "TP1_HIT": ("🎯", "TP1 HIT", "Stop moved to breakeven" ),
    "TP2_HIT": ("🎯", "TP2 HIT", "Stop moved to TP1"),
    "TP3_HIT": ("🏆", "TP3 HIT – target complete", ""),
    "SL_HIT": ("🛑", "STOP LOSS HIT", ""),
    "BE_HIT": ("⚖️", "STOPPED AT BREAKEVEN", ""),
    "EXPIRED": ("⌛", "SIGNAL EXPIRED (time stop)", "Closed at market"),
    "CANCELLED": ("❌", "SIGNAL CANCELLED", "Closed at market"),
}


def event_message(rec, kind: str, price: float, r: float, digits: int, note: str = "") -> str:
    icon, title, extra = _EVENT_TEXT.get(kind, ("ℹ️", kind, ""))
    lines = [f"{icon} <b>{esc(rec.symbol)} {rec.direction} – {title}</b>  <code>#{rec.id}</code>",
             f"Price: {price:.{digits}f}  ({r:+.2f}R on this exit)",
             f"Entry: {rec.entry:.{digits}f}  SL: {rec.current_sl:.{digits}f}"]
    if extra and rec.outcome == "OPEN":
        lines.append(extra)
    if note:
        lines.append(esc(note))
    if rec.outcome != "OPEN":
        lines.append(f"<b>Final result:</b> {rec.outcome}  ({rec.realized_r:+.2f}R incl. partials)")
    return "\n".join(lines)


def news_alert_message(event, minutes: int, symbols: List[str]) -> str:
    details = []
    if event.forecast:
        details.append(f"Forecast: {esc(event.forecast)}")
    if event.previous:
        details.append(f"Previous: {esc(event.previous)}")
    return (
        f"📰 <b>Upcoming {esc(event.impact)}-impact event in {minutes} min</b>\n"
        f"{esc(event.currency)} – {esc(event.title)}\n"
        f"Time: {event.time:%Y-%m-%d %H:%M} UTC\n"
        + ("\n".join(details) + "\n" if details else "")
        + f"Affected: {esc(', '.join(symbols)) or '-'}\n"
        f"New signals are paused around the release."
    )


def headline_message(item) -> str:
    kw = ", ".join(item.risk_keywords)
    return (f"🌐 <b>Market headline</b> ({esc(item.source)}, {item.time:%H:%M} UTC)\n"
            f"{esc(item.headline)}\n"
            f"<i>Keywords: {esc(kw)} – informational, not a trade signal.</i>")


def _row(name: str, s: Stats) -> str:
    return f"{esc(name)}: {s.resolved} res, WR {fmt_pct(s.win_rate)}, {s.net_r:+.2f}R"


def _open_line(t: OpenTrade) -> str:
    if t.tp_hits:
        state = f"TP{t.tp_hits} hit" + (", stop at breakeven" if t.stop_at_entry else ", stop trailed")
    else:
        state = "no TP yet"
    return f"• #{t.signal_id} {esc(t.symbol)} {esc(t.direction)} – {state}, realised so far {t.realized_r:+.2f}R"


def daily_report_message(day: str, created: Stats, closed: Stats, by_symbol: Dict[str, Stats],
                         by_session: Dict[str, Stats], best_symbol: Optional[str], best_session: Optional[str],
                         open_count: int, all_time: Optional[Stats] = None,
                         activity: Optional[DayActivity] = None,
                         open_list: Optional[List[OpenTrade]] = None, weekend_note: bool = False,
                         strategy_section: Optional[str] = None) -> str:
    act = activity or DayActivity()
    opens = open_list or []
    open_r = sum(t.realized_r for t in opens)
    lines = [
        f"📊 <b>DAILY PERFORMANCE REPORT – {esc(day)}</b>",
        f"<i>Day: {esc(day)} 00:00–24:00 UTC</i>",
    ]
    if weekend_note:
        lines.append("<i>Weekend: FX and gold are closed (Friday 17:00 to Sunday 17:00 New York), so today's signals "
                     "come from crypto (24/7); FX/gold trades are tracked again once the market reopens.</i>")
    lines += [
        "",
        f"<b>Signals issued today:</b> {created.total}",
        "",
        "<b>Today's activity</b> (by event time)",
        f"TP1 Hit: {act.tp1}",
        f"TP2 Hit: {act.tp2}",
        f"TP3 Hit: {act.tp3}",
        f"Stop Loss (before TP1): {act.sl_before_tp1}",
        f"Stopped at breakeven / trailed stop: {act.breakeven_stops} / {act.trailed_stops}",
        f"Expired: {act.expired}  Cancelled: {act.cancelled}",
        f"<b>Realised R today (incl. partial exits):</b> {act.realized_r:+.2f}R",
        "",
        "<b>Trades closed today</b> (final results)",
        f"Closed: {closed.total - closed.open}  (stop loss before TP1 {closed.sl}, expired {closed.expired}, "
        f"cancelled {closed.cancelled})",
        f"<b>Wins / Losses / BE:</b> {closed.wins} / {closed.losses} / {closed.breakeven}",
        f"<b>Win Rate:</b> {fmt_pct(closed.win_rate)} (based on {closed.resolved} resolved trades)",
        f"<b>Total R of trades closed today:</b> {closed.net_r:+.2f}R (whole trades, incl. partials taken earlier)",
        f"<b>Profit factor:</b> {fmt_pf(closed.profit_factor)}",
        f"<b>Max drawdown (closed today):</b> {closed.max_drawdown_r:.2f}R",
        "",
        f"<b>Open trades:</b> {open_count}",
    ]
    lines += [_open_line(t) for t in opens[:10]]
    if opens:
        lines.append(f"Cumulative realised R on open trades: {open_r:+.2f}R")
    lines += [
        "",
        f"<b>Best Instrument</b> (closed today): {esc(best_symbol or 'n/a')}",
        f"<b>Best Session</b> (closed today): {esc(best_session or 'n/a')}",
    ]
    if by_symbol:
        lines += ["", "<b>By instrument (closed today):</b>"] + [f"• {_row(k, v)}" for k, v in by_symbol.items()]
    if by_session:
        lines += ["", "<b>By session (closed today):</b>"] + [f"• {_row(k, v)}" for k, v in by_session.items()]
    if strategy_section:
        lines += ["", strategy_section]
    if all_time is not None and all_time.resolved:
        lines += ["", f"<b>All-time:</b> {all_time.resolved} resolved, WR {fmt_pct(all_time.win_rate)}, "
                      f"{all_time.net_r:+.2f}R, PF {fmt_pf(all_time.profit_factor)}, "
                      f"max DD {all_time.max_drawdown_r:.2f}R"]
    lines += [
        "",
        "<i>How it is calculated: each signal is ONE trade with partial exits "
        "(TP1/TP2/TP3 are milestones, not separate wins). Today's activity counts events by "
        "the time they happened; realised R today = the part of each trade closed today "
        "(e.g. 50% at TP1 = +0.50R). A signal is a win if its realised R incl. partials is "
        "&gt; 0; win rate = wins ÷ resolved trades (cancelled and open signals excluded). "
        "R = multiples of the initial risk.</i>",
    ]
    return "\n".join(lines)


def system_message(level: str, text: str) -> str:
    icon = {"error": "🚨", "warning": "⚠️", "info": "ℹ️", "ok": "✅"}.get(level, "ℹ️")
    return f"{icon} <b>System {esc(level.upper())}</b>\n{esc(text)}\n<i>{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC</i>"


def _stats_line(name: str, st: Stats) -> str:
    return (f"• {esc(name)}: {st.total} signals, closed {st.wins}W/{st.losses}L/{st.breakeven}BE, "
            f"WR {fmt_pct(st.win_rate)}, PF {fmt_pf(st.profit_factor)}, {st.net_r:+.2f}R, "
            f"max DD {st.max_drawdown_r:.2f}R")


def strategy_report_section(live_created, live_closed, shadow_created, shadow_closed, shadow_all, diag_day: dict,
                            strategy_of) -> Optional[str]:
    """Daily per-strategy summary. LIVE results and the SHADOW forward test are kept strictly apart."""
    from collections import Counter
    from core.performance_analyzer import compute_stats

    def by_strategy(rows):
        groups = {}
        for r in rows:
            groups.setdefault(strategy_of(r), []).append(r)
        return groups

    lines = ["<b>Strategies today</b>"]
    live = diag_day.get("live", {})
    for name in sorted(set(by_strategy(live_created)) | set(by_strategy(live_closed)) | set(live)):
        d = live.get(name, {})
        created = len(by_strategy(live_created).get(name, []))
        closed = compute_stats(by_strategy(live_closed).get(name, []))
        rej = Counter(d.get("rejections", {})).most_common(1)
        lines.append(f"• [{esc(label_of(name))}] {created} sent, {d.get('evaluations', 0)} evaluations, "
                     f"{d.get('conflicts', 0)} conflicts; closed today {closed.wins}W/{closed.losses}L"
                     + (f"; ⚠️ {d['errors']} errors" if d.get("errors") else "")
                     + (f"; most common rejection: {esc(rej[0][0])}" if rej else ""))
    shadow = diag_day.get("shadow", {})
    if shadow or shadow_created or shadow_closed or shadow_all:
        lines += ["", "<b>SHADOW forward test</b> <i>(not sent, not traded, no effect on live risk limits)</i>"]
        sc, sx = by_strategy(shadow_created), by_strategy(shadow_closed)
        for name in sorted(set(sc) | set(sx) | set(shadow)):
            d = shadow.get(name, {})
            rej = Counter(d.get("rejections", {})).most_common(1)
            lines.append(f"• [{esc(label_of(name))}] today {len(sc.get(name, []))} hypothetical signals, "
                         f"{len(sx.get(name, []))} closed; {d.get('evaluations', 0)} evaluations"
                         + (f"; most common rejection: {esc(rej[0][0])}" if rej else ""))
        for name, rows in sorted(by_strategy(shadow_all).items()):
            lines.append(_stats_line(f"[{label_of(name)}] shadow all-time", compute_stats(rows)))
    return "\n".join(lines) if len(lines) > 1 else None

