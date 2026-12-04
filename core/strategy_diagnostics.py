"""
Per-strategy diagnostics: why a strategy produced (or did not produce) signals.

Counts, per UTC day, mode (live | shadow) and strategy: evaluations, candidates, signals stored/sent,
conflicts, and the first rejection reason of every evaluation (numbers normalised, e.g. "ADX # < #").
Kept in memory and persisted to the kv_state table (last 7 days) so a restart does not lose the day.
Information only: nothing here influences a decision.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Optional

KV_KEY = "strategy_diagnostics"


def _norm(reason: str) -> str:
    return re.sub(r"[-+]?\d+(\.\d+)?", "#", reason)[:90]


class StrategyDiagnostics:
    def __init__(self, db=None):
        self.db = db
        self.days: Dict[str, dict] = {}
        self.dirty = False
        if db is not None:
            try:
                self.days = dict(db.kv_get(KV_KEY) or {})
            except Exception:
                self.days = {}

    def _slot(self, day: str, mode: str, strategy: str) -> dict:
        d = self.days.setdefault(day, {}).setdefault(mode, {})
        s = d.setdefault(strategy, {"evaluations": 0, "candidates": 0, "signals": 0, "conflicts": 0,
                                    "errors": 0, "rejections": {}})
        s.setdefault("errors", 0)                       # days persisted before the counter existed
        return s

    def record(self, day: str, mode: str, strategy: str, result=None, signal: bool = False,
               conflict: Optional[str] = None, error: Optional[str] = None) -> None:
        s = self._slot(day, mode, strategy)
        s["evaluations"] += 1
        if error:
            s["errors"] += 1
        if result is not None and result.candidate is not None:
            s["candidates"] += 1
        elif result is not None and result.rejections:
            k = _norm(result.rejections[0])
            s["rejections"][k] = s["rejections"].get(k, 0) + 1
        if signal:
            s["signals"] += 1
        if conflict:
            s["conflicts"] += 1
        self.dirty = True

    def flush(self) -> None:
        if not self.dirty or self.db is None:
            return
        keep = dict(sorted(self.days.items())[-7:])
        self.days = keep
        try:
            self.db.kv_set(KV_KEY, keep)
            self.dirty = False
        except Exception:
            pass

    def day(self, day: str) -> dict:
        return self.days.get(day, {})

    def summary_lines(self, day: str, top: int = 3) -> list:
        lines = []
        for mode in ("live", "shadow"):
            for strategy, s in sorted(self.day(day).get(mode, {}).items()):
                rej = Counter(s["rejections"]).most_common(top)
                tail = "; ".join(f"{r} ({n})" for r, n in rej) or "-"
                lines.append(f"{mode} {strategy}: {s['evaluations']} evaluations, {s['candidates']} candidates, "
                             f"{s['signals']} signals, {s['conflicts']} conflicts, {s.get('errors', 0)} errors; "
                             f"top rejections: {tail}")
        return lines
