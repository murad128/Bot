"""
Multi-strategy evaluation and conflict resolution (pure; used by the live bot and the backtester).

For one symbol at one closed M5 bar every requested strategy is evaluated on the SAME MarketContext, so
they all see the same closed bars, gates and portfolio limits. Then:

  * no candidate                -> no signal
  * one direction only          -> the highest score wins (ties: SMC_ICT, TREND_PULLBACK, BREAKOUT_RETEST);
                                   the others are recorded in context["confirmed_by"] - ONE signal, ONE alert
  * opposite directions         -> STRATEGY_CONFLICT_POLICY: "skip" (default) = no signal, reason logged;
                                   "score_margin" = the higher score wins only if it leads by
                                   STRATEGY_CONFLICT_MIN_MARGIN points, otherwise no signal
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Tuple

from core.domain import EvaluationResult, SignalCandidate
from core.signal_engine import SMC_ICT, SignalEngine
from core.strategies import STRATEGY_IDS, label_of
from core.strategies.breakout_retest import BreakoutRetestStrategy
from core.strategies.trend_pullback import TrendPullbackStrategy

PRIORITY = {s: i for i, s in enumerate(STRATEGY_IDS)}
log = logging.getLogger(__name__)


@dataclass
class MultiResult:
    results: Dict[str, EvaluationResult] = field(default_factory=dict)
    candidate: Optional[SignalCandidate] = None
    conflict: Optional[str] = None                 # reason when opposing candidates were dropped
    errors: Dict[str, str] = field(default_factory=dict)   # strategy -> "ExceptionType: message"

    @property
    def accepted(self) -> bool:
        return self.candidate is not None


def strategy_of(c) -> str:
    ctx = c.context if hasattr(c, "context") else (c or {})
    return (ctx or {}).get("strategy") or SMC_ICT


def select(cands: List[SignalCandidate], policy: str = "skip", margin: float = 15.0
           ) -> Tuple[Optional[SignalCandidate], Optional[str]]:
    """(chosen candidate with confirmed_by recorded, conflict reason)."""
    if not cands:
        return None, None
    dirs = {c.direction for c in cands}
    pool = cands
    if len(dirs) > 1:
        ranked = sorted(cands, key=lambda c: -c.score)
        top, other = ranked[0], next(c for c in ranked if c.direction != ranked[0].direction)
        desc = ", ".join(f"{label_of(strategy_of(c))} {c.direction.value} {c.score:.0f}" for c in ranked)
        if policy == "score_margin" and top.score - other.score >= margin:
            pool = [c for c in cands if c.direction == top.direction]
        else:
            return None, f"Strategy conflict ({desc}) - no signal"
    best = sorted(pool, key=lambda c: (-c.score, PRIORITY.get(strategy_of(c), 99)))[0]
    others = [strategy_of(c) for c in pool if c is not best]
    if others:
        best = replace(best, context=dict(best.context, confirmed_by=others,
                                          confirming_scores={strategy_of(c): c.score for c in pool if c is not best}))
    return best, None


class MultiStrategyEngine:
    def __init__(self, engine: SignalEngine):
        self.engine = engine
        self.cfg = engine.cfg
        self.strategies = {SMC_ICT: engine, "TREND_PULLBACK": TrendPullbackStrategy(engine),
                           "BREAKOUT_RETEST": BreakoutRetestStrategy(engine)}

    def evaluate_one(self, name: str, ctx) -> EvaluationResult:
        return self.strategies[name].evaluate(ctx)

    def evaluate(self, ctx, names: Iterable[str]) -> MultiResult:
        """Every strategy is isolated: an exception in one becomes a rejected result for THAT strategy only
        (logged with strategy, symbol and traceback, listed in `errors`); the others are still evaluated and
        selected normally. A failed strategy contributes no candidate, so it can neither add a signal nor
        create a conflict."""
        out = MultiResult()
        for n in names:
            try:
                out.results[n] = self.evaluate_one(n, ctx)
            except Exception as exc:                   # KeyboardInterrupt / SystemExit are not caught
                err = f"{type(exc).__name__}: {exc}"[:300]
                log.error("Strategy %s failed on %s: %s - other strategies continue", n, ctx.symbol, err,
                          exc_info=True)
                out.errors[n] = err
                out.results[n] = EvaluationResult(symbol=ctx.symbol, time=ctx.now, candidate=None,
                                                  rejections=[f"Strategy error ({err})"])
        cands = [r.candidate for r in out.results.values() if r.candidate is not None]
        st = self.cfg.strategies
        out.candidate, out.conflict = select(cands, st.conflict_policy, st.conflict_min_margin)
        return out


def live_strategies(cfg) -> List[str]:
    st = cfg.strategies
    return [SMC_ICT] + (["TREND_PULLBACK"] if st.trend_pullback_enabled else []) + \
        (["BREAKOUT_RETEST"] if st.breakout_retest_enabled else [])


def shadow_strategies(cfg) -> List[str]:
    """Strategies evaluated in SHADOW mode: the new ones that are not live (never sent, never in live risk)."""
    if not cfg.strategies.shadow_mode:
        return []
    live = set(live_strategies(cfg))
    return [s for s in ("TREND_PULLBACK", "BREAKOUT_RETEST") if s not in live]
