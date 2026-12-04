"""Shared building blocks of the non-SMC strategies (pure functions on CLOSED bars; no I/O)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core.domain import ComponentScore, Direction, EvaluationResult, RiskPlan, SignalCandidate, Timeframe
from core.price_action import list_swings, support_resistance
from core.risk_management import PlanRequest
from core.sessions import primary_session_for, session_label_for
from core.technical_analysis import ema as _ema

# Component weights (points out of 100), as specified for the balanced multi-strategy mode
WEIGHTS: Dict[str, float] = {"htf_trend": 20, "entry_confirmation": 20, "market_structure": 15, "momentum": 10,
                             "volume": 10, "risk_reward": 15, "session_market": 10}
PATTERNS = {1: ("bull_engulf", "bull_pin"), -1: ("bear_engulf", "bear_pin")}
PRETTY = {"bull_engulf": "bullish engulfing", "bear_engulf": "bearish engulfing", "bull_pin": "bullish pin bar",
          "bear_pin": "bearish pin bar", "reclaim": "EMA reclaim", "strong_close": "strong close"}


def ema_series(df: pd.DataFrame, n: int) -> pd.Series:
    """EMA n of the close: the precomputed column when it exists (same formula), else computed (causal)."""
    col = f"ema{n}"
    return df[col] if col in df.columns else _ema(df["close"], n)


def last_valid(s: pd.Series) -> float:
    v = float(s.iloc[-1]) if len(s) else float("nan")
    return v


def m5_trigger(m5: pd.DataFrame, d: int, bars: int, ema_n: int, level: Optional[float] = None) -> Optional[Tuple[str, int]]:
    """A confirmed (closed) M5 trigger in direction d within the last `bars` bars: engulfing / pin bar,
    an EMA reclaim, or (with `level`) a strong close beyond the level. Returns (kind, bars_ago)."""
    n = len(m5)
    if n < 3:
        return None
    e = ema_series(m5, ema_n).to_numpy()
    o, h, lo, c = (m5[k].to_numpy() for k in ("open", "high", "low", "close"))
    for ago in range(0, max(1, bars)):
        i = n - 1 - ago
        if i < 1:
            break
        for col in PATTERNS[d]:
            if col in m5.columns and bool(m5[col].iloc[i]):
                return col, ago
        if not np.isnan(e[i]) and not np.isnan(e[i - 1]) and (c[i] - o[i]) * d > 0 \
                and (c[i - 1] - e[i - 1]) * d < 0 < (c[i] - e[i]) * d:
            return "reclaim", ago
        if level is not None:
            rng = h[i] - lo[i]
            pos = (c[i] - lo[i]) / rng if rng > 0 else 0.5
            if (c[i] - o[i]) * d > 0 and (c[i] - level) * d > 0 and (pos >= 0.6 if d > 0 else pos <= 0.4):
                return "strong_close", ago
    return None


def targets_and_obstacles(engine, symbol: str, frames: Dict[Timeframe, pd.DataFrame], d: int,
                          entry: float) -> Tuple[List[float], List[float]]:
    """Liquidity targets and opposing H1 levels - the same inputs the SMC engine gives the risk plan."""
    a = engine.cfg.analysis
    m15, h1 = frames[Timeframe.M15], frames[Timeframe.H1]
    snap15 = engine.smc(symbol, Timeframe.M15, m15)
    snap_h1 = engine.smc(symbol, Timeframe.H1, h1)
    targets = sorted(set(snap15.liquidity_targets(d, entry) + snap_h1.liquidity_targets(d, entry)),
                     key=lambda x: (x - entry) * d)
    swings_h1 = list_swings(h1.tail(a.smc_window), a.swing_strength.get("H1", 3))
    atr_h1 = float(h1["atr"].iloc[-1])
    levels = support_resistance(h1, swings_h1, 0.25 * atr_h1) if atr_h1 > 0 else []
    obstacles = [lv.price for lv in levels if lv.touches >= 2 and (lv.price - entry) * d > 0]
    return targets, obstacles


def session_market_score(ctx, spread: float, atr: float, max_spread_atr: float, fa_score: float) -> Tuple[float, str]:
    label = session_label_for(ctx.now, ctx.spec.trades_24_7)
    base = {"London / New York overlap": 1.0, "London": 0.8, "New York": 0.8, "Tokyo": 0.5, "Sydney": 0.4,
            "Weekend": 0.6}.get(label, 0.4)
    spread_pen = min(1.0, (spread / atr) / max_spread_atr) if atr > 0 and max_spread_atr > 0 else 0.5
    return max(0.0, min(1.0, 0.6 * base + 0.2 * (1.0 - spread_pen) + 0.2 * fa_score)), label


def momentum_score(m15: pd.DataFrame, d: int) -> Tuple[float, List[str]]:
    r = m15.iloc[-1]
    score, reasons = 0.0, []
    rsi = float(r["rsi"]) if not np.isnan(r["rsi"]) else 50.0
    if (d > 0 and 45 <= rsi <= 70) or (d < 0 and 30 <= rsi <= 55):
        score += 0.5
        reasons.append(f"M15 RSI {rsi:.0f} supportive")
    hist = m15["macd_hist"].tail(3).to_numpy()
    if len(hist) == 3 and not np.isnan(hist).any() and (hist[-1] * d > 0 or (hist[-1] - hist[-2]) * d > 0):
        score += 0.5
        reasons.append("MACD momentum confirming")
    return min(1.0, score), reasons


def volume_score(df: pd.DataFrame, i: int) -> Tuple[float, List[str]]:
    """Tick-volume confirmation on bar i (spike flag or above its 20-bar mean)."""
    if "tick_volume" not in df.columns or i < 0 or i >= len(df):
        return 0.5, []
    tv = df["tick_volume"].to_numpy(dtype=float)
    mean = tv[max(0, i - 20):i].mean() if i > 0 else np.nan
    if "vol_spike" in df.columns and bool(df["vol_spike"].iloc[i]):
        return 1.0, ["Tick-volume spike on the trigger"]
    if not np.isnan(mean) and mean > 0 and tv[i] > mean:
        return 0.7, ["Tick volume above average"]
    return 0.3, []


def build_candidate(engine, ctx, res: EvaluationResult, strategy: str, setup: str, direction: Direction,
                    plan: RiskPlan, comps: List[ComponentScore], threshold: float, atr: float, spread: float,
                    explanation: str, entry_tf: str, confirm_tf: str, extra: dict) -> EvaluationResult:
    score = round(sum(c.points for c in comps), 1)
    res.score, res.components = score, comps
    if score < threshold:
        res.rejections.append(f"Score {score:.0f} below threshold {threshold:.0f}")
        return res
    sc = engine.cfg.scoring
    grade = ("Very strong" if score >= sc.very_strong_score else "Strong" if score >= sc.strong_score
             else "Moderate")
    reasons, warnings = [], []
    for c in comps:
        reasons += [r for r in c.reasons if r not in reasons]
        warnings += [w for w in c.warnings if w not in warnings]
    pct = extra.get("atr_pct")
    warnings += [w for w in engine.risk.volatility_warnings(pct) if w not in warnings]
    bull = direction is Direction.BUY
    res.candidate = SignalCandidate(
        symbol=ctx.symbol, direction=direction, setup_type=setup, created_at=ctx.now,
        entry_timeframe=entry_tf, confirm_timeframe=confirm_tf,
        trend_label="Bullish" if bull else "Bearish",
        session=session_label_for(ctx.now, ctx.spec.trades_24_7), score=score, grade=grade, plan=plan,
        components=comps, reasons=reasons, warnings=warnings, atr=atr, spread=spread,
        context=dict(extra, strategy=strategy, explanation=explanation,
                     session_bucket=primary_session_for(ctx.now, ctx.spec.trades_24_7),
                     components={c.name: round(c.score, 3) for c in comps},
                     tags=sorted(set([f"strategy:{strategy}", f"setup:{setup}"] + extra.get("tags", [])))))
    return res


def plan_for(engine, ctx, direction: Direction, invalidation: float, atr: float, spread: float,
             res: EvaluationResult) -> Optional[RiskPlan]:
    d = direction.sign
    entry = ctx.ask if d > 0 else ctx.bid
    targets, obstacles = targets_and_obstacles(engine, ctx.symbol, ctx.frames, d, entry)
    plan, rej = engine.risk.build_plan(PlanRequest(direction, entry, atr, invalidation, spread, targets, obstacles),
                                       ctx.spec)
    if plan is None:
        res.rejections.extend(rej)
    return plan
