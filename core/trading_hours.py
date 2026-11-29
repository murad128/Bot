"""
Broker trading hours on the MT5 SERVER clock (pure; no I/O, no config import).

Vantage runs its servers on New York time + 7 h (GMT+2 in NY winter, GMT+3 in NY summer), the same
"ny_close" convention used by integrations/mt5_connector.py and the backtester's H4/D1 bars. MT5's
"Specification -> Sessions" window shows trading hours on that clock.

`trading_hours` maps a weekday ("mon".."sun") to a list of [start, end] "HH:MM" windows (end "24:00" =
midnight). ONLY the weekdays present are enforced. A weekday that is absent is UNVERIFIED: no window is
assumed, and the bot relies on its existing live-data checks (fresh tick, fresh closed M5 bar, the FX
week) for it. Verify those days with `python main.py sessions`, which measures the hours from the
broker's own bar history, and add them via INSTRUMENT_OVERRIDES once confirmed.

The MetaTrader5 Python package has no API for symbol sessions, so they cannot be read directly.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

_NY = ZoneInfo("America/New_York")
SERVER_SHIFT = timedelta(hours=7)                 # server wall clock = New York wall clock + 7 h
DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")

Hours = Dict[str, List[Sequence[str]]]


def server_time(now: datetime) -> datetime:
    """UTC (aware) -> naive broker server wall-clock time."""
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now.astimezone(_NY).replace(tzinfo=None) + SERVER_SHIFT


def _minutes(hhmm: str) -> int:
    h, m = (int(x) for x in str(hhmm).split(":"))
    if not (0 <= h <= 24 and 0 <= m < 60) or (h == 24 and m):
        raise ValueError(f"bad time {hhmm!r} (HH:MM, 00:00-24:00)")
    return h * 60 + m


def normalise(hours: Optional[dict]) -> Optional[Dict[str, List[Tuple[int, int]]]]:
    """{'mon': [['01:00', '24:00']]} -> {'mon': [(60, 1440)]}. Keys may also be 0..6 (Monday = 0)."""
    if not hours:
        return None
    out: Dict[str, List[Tuple[int, int]]] = {}
    for k, windows in hours.items():
        key = DAYS[int(k)] if str(k).isdigit() else str(k).lower()[:3]
        if key not in DAYS:
            raise ValueError(f"bad weekday {k!r}")
        spans = []
        for w in windows or []:
            a, b = _minutes(w[0]), _minutes(w[1])
            if b <= a:
                raise ValueError(f"window {w!r} on {key}: end must be after start")
            spans.append((a, b))
        out[key] = spans
    return out


def trading_status(now: datetime, hours: Optional[dict]) -> Tuple[bool, bool]:
    """(inside, verified). verified=False: no configured hours for that server weekday (do not assume)."""
    norm = normalise(hours)
    if not norm:
        return True, False
    st = server_time(now)
    day = DAYS[st.weekday()]
    if day not in norm:
        return True, False
    m = st.hour * 60 + st.minute
    return any(a <= m < b for a, b in norm[day]), True


def describe(hours: Optional[dict]) -> str:
    norm = normalise(hours) or {}
    parts = []
    for d in DAYS:
        if d in norm:
            spans = ", ".join(f"{a // 60:02d}:{a % 60:02d}-{b // 60:02d}:{b % 60:02d}" for a, b in norm[d]) or "closed"
            parts.append(f"{d.title()} {spans}")
    unverified = [d.title() for d in DAYS if d not in norm]
    txt = "; ".join(parts) + " (server time)"
    return txt + (f"; unverified: {', '.join(unverified)}" if unverified else "")


# ---------------------------------------------------------------------------- measured from MT5 history
def observed_sessions(index_utc: pd.DatetimeIndex, bar_minutes: int) -> Dict[str, dict]:
    """
    Trading hours seen in real bars, per server weekday: days with data, earliest first-bar open,
    latest last-bar close, and the most common (modal) open/close. Bars are never invented: a weekday
    with no bars reports days=0.
    """
    out = {d: {"days": 0, "earliest_open": None, "latest_close": None, "usual_open": None, "usual_close": None}
           for d in DAYS}
    if len(index_utc) == 0:
        return out
    srv = (index_utc.tz_convert(_NY).tz_localize(None) + SERVER_SHIFT)
    df = pd.DataFrame({"t": srv})
    df["date"] = df["t"].dt.normalize()
    step = pd.Timedelta(minutes=bar_minutes)
    for date, g in df.groupby("date"):
        d = DAYS[date.weekday()]
        first, last = g["t"].min(), g["t"].max() + step
        o = int((first - date) / pd.Timedelta(minutes=1))
        c = int((last - date) / pd.Timedelta(minutes=1))
        rec = out[d]
        rec["days"] += 1
        rec.setdefault("_opens", []).append(o)
        rec.setdefault("_closes", []).append(c)
    for d, rec in out.items():
        opens, closes = rec.pop("_opens", []), rec.pop("_closes", [])
        if opens:
            fmt = lambda m: f"{m // 60:02d}:{m % 60:02d}"  # noqa: E731
            rec["earliest_open"], rec["latest_close"] = fmt(min(opens)), fmt(max(closes))
            rec["usual_open"] = fmt(max(set(opens), key=opens.count))
            rec["usual_close"] = fmt(max(set(closes), key=closes.count))
    return out
