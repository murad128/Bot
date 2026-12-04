"""
Portfolio-level replay across instruments with the LIVE portfolio rules.

Candidates of all symbols are taken in time order and each one is checked with the live
`RiskManager.check_limits` (the very function the bot calls), fed with the portfolio state at that moment:

  * signals already created that UTC day          -> MAX_SIGNALS_PER_DAY, MAX_SIGNALS_PER_SYMBOL_PER_DAY
  * trades still open at that moment              -> one active signal per symbol, MAX_ACTIVE_PER_CURRENCY
                                                     (exposure currencies as configured per instrument)
  * losses closed earlier that day, newest first  -> MAX_CONSECUTIVE_LOSSES
  * last accepted signal on the symbol            -> SYMBOL_COOLDOWN_MINUTES

There is no global active-signal cap (none exists live). A trade is "open" from its signal time until its
simulated close. Candidates the data cannot resolve (still open at the end) are excluded and counted.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Tuple

from core.risk_management import RiskManager


def _day_start(t: datetime) -> datetime:
    return t.replace(hour=0, minute=0, second=0, microsecond=0)


def replay_portfolio(cands: List, risk: RiskManager, exposure_of: Callable[[str], List[str]]
                     ) -> Tuple[List, Counter]:
    accepted: List = []
    skipped: Counter = Counter()
    for c in sorted(cands, key=lambda x: (x.time, x.symbol)):
        if c.outcome == "OPEN":
            skipped["unresolved at the end of the data"] += 1
            continue
        now = c.time
        day0 = _day_start(now)
        todays = [{"symbol": a.symbol} for a in accepted if a.time >= day0]
        active = [{"symbol": a.symbol, "currencies": exposure_of(a.symbol)} for a in accepted
                  if a.time <= now and (a.closed_at is None or a.closed_at > now)]
        closed = sorted((a for a in accepted if a.closed_at is not None and day0 <= a.closed_at <= now
                         and a.outcome in ("WIN", "LOSS", "BREAKEVEN")), key=lambda a: a.closed_at)
        losses = 0
        for a in reversed(closed):
            if a.outcome != "LOSS":
                break
            losses += 1
        last = max((a.time for a in accepted if a.symbol == c.symbol), default=None)
        reasons = risk.check_limits(c.symbol, exposure_of(c.symbol), now, todays, active, losses, last)
        if reasons:
            skipped[_portfolio_reason(reasons[0])] += 1
            continue
        accepted.append(c)
    return accepted, skipped


def _portfolio_reason(r: str) -> str:
    import re
    return re.sub(r"[A-Z]{3}[A-Z]{3}\b", "<SYMBOL>", re.sub(r"[-+]?\d+(\.\d+)?", "#", r))
