"""
Strategy C - Breakout + Retest (independent of SMC/ICT).

Levels (only from bars that are already closed and that formed BEFORE the breakout):
  previous day high/low (last closed D1 bar), the last completed Asian (Tokyo), London and New York
  session ranges (ended within the last 24 h, >= 60 % of their M15 bars present - never filled), and
  consolidation ranges (BR_CONSOLIDATION_BARS M15 bars no wider than BR_CONSOLIDATION_MAX_ATR x ATR).

BUY (SELL mirrored):
  1. an M15 candle CLOSES above the level by >= BR_MIN_BREAKOUT_STRENGTH_ATR x ATR, the previous close
     was not above it, and its body is >= BR_MIN_BODY of its range (a wick-only break is never used);
  2. on M5 after that close, price comes back to the level (+- BR_RETEST_TOLERANCE_ATR x ATR) within
     BR_MAX_RETEST_BARS bars; an M5 close back inside by more than the tolerance = failed breakout;
  3. the LAST closed M5 bar (<= BR_CONFIRM_BARS after the retest) confirms: engulfing / pin bar / EMA
     reclaim / strong close beyond the level;
  4. not chasing: entry <= BR_MAX_EXTENSION_ATR x ATR from the level; volatility not too low; with
     BR_HTF_FILTER=not_against the H4 trend must not strongly oppose the breakout.
  SL beyond the retest extreme (RiskManager: ATR buffer + spread, 1-3 ATR, 1R/2R/3R, min RR, room).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from core.domain import ComponentScore, Direction, EvaluationResult, Timeframe
from core.sessions import SESSIONS
from core.strategies.base import (PRETTY, WEIGHTS, build_candidate, m5_trigger, momentum_score, plan_for,
                                  session_market_score, volume_score)

NAME = "BREAKOUT_RETEST"
M15 = pd.Timedelta(minutes=15)
SESSION_LEVELS = (("ASIA", "Tokyo"), ("LONDON", "London"), ("NY", "New York"))
QUALITY = {"PD": 0.9, "ASIA": 0.75, "LONDON": 0.8, "NY": 0.8, "RANGE": 0.7}
STAGE = {"breakout": 0, "retest": 1, "confirm": 2, "filter": 3}


@dataclass
class Level:
    kind: str                 # PD | ASIA | LONDON | NY | RANGE
    high: float
    low: float
    formed_at: pd.Timestamp   # the level exists from this moment (bars must open at/after it to break it)


def prior_day_level(d1: Optional[pd.DataFrame]) -> List[Level]:
    if d1 is None or len(d1) < 2:
        return []
    r = d1.iloc[-1]                                           # last CLOSED daily bar
    return [Level("PD", float(r["high"]), float(r["low"]), d1.index[-1] + pd.Timedelta(days=1))]


def session_levels(m15: pd.DataFrame, now: datetime) -> List[Level]:
    """Last completed Asian / London / New York range that ended within 24 h (real bars only)."""
    out: List[Level] = []
    now = pd.Timestamp(now).tz_convert("UTC") if pd.Timestamp(now).tzinfo else pd.Timestamp(now, tz="UTC")
    for kind, sess in SESSION_LEVELS:
        tz, start, end = SESSIONS[sess]
        local = now.tz_convert(tz)
        for back in range(0, 4):
            day = (local - pd.Timedelta(days=back)).date()
            if day.weekday() >= 5:
                continue
            s = pd.Timestamp(datetime.combine(day, start), tz=tz).tz_convert("UTC")
            e = pd.Timestamp(datetime.combine(day, end), tz=tz).tz_convert("UTC")
            if e > now:
                continue
            if now - e <= pd.Timedelta(hours=24):
                bars = m15[(m15.index >= s) & (m15.index < e)]
                expected = (e - s) / M15
                if len(bars) >= 0.6 * expected:
                    out.append(Level(kind, float(bars["high"].max()), float(bars["low"].min()), e))
            break
    return out


def breakout_bar(m15: pd.DataFrame, level: float, d: int, formed_at, lookback: int, strength: float,
                 body_min: float) -> Optional[int]:
    """Index of the most recent M15 bar that CLOSED beyond `level` (first close beyond) with a real body."""
    n = len(m15)
    o, h, lo, c, a = (m15[k].to_numpy() for k in ("open", "high", "low", "close", "atr"))
    for i in range(n - 1, max(1, n - lookback) - 1, -1):
        if m15.index[i] < formed_at or np.isnan(a[i]) or a[i] <= 0:
            continue
        rng = h[i] - lo[i]
        if (c[i] - level) * d >= strength * a[i] and (c[i - 1] - level) * d <= 0 \
                and rng > 0 and abs(c[i] - o[i]) >= body_min * rng and (c[i] - o[i]) * d > 0:
            return i
    return None


def consolidation_breakouts(m15: pd.DataFrame, d: int, lookback: int, bars: int, max_atr: float, strength: float,
                            body_min: float) -> List[Tuple[int, float]]:
    """(breakout index, range boundary) for consolidation ranges broken in direction d."""
    out = []
    n = len(m15)
    a = m15["atr"].to_numpy()
    for i in range(n - 1, max(bars, n - lookback) - 1, -1):          # needs `bars` M15 bars before i
        w = m15.iloc[i - bars:i]
        if np.isnan(a[i]) or a[i] <= 0 or (w["high"].max() - w["low"].min()) > max_atr * a[i]:
            continue
        lvl = float(w["high"].max() if d > 0 else w["low"].min())
        if breakout_bar(m15.iloc[: i + 1], lvl, d, w.index[-1], 1, strength, body_min) == i:
            out.append((i, lvl))
    return out


def retest(m5: pd.DataFrame, level: float, d: int, after: pd.Timestamp, atr: float, tol: float, max_bars: int,
           confirm_bars: int) -> Tuple[Optional[int], str, Optional[float]]:
    """(index in m5 of the retest touch, reason if invalid, retest extreme)."""
    post = m5[m5.index >= after]
    if post.empty:
        return None, "Retest missing (no M5 bar after the breakout yet)", None
    closes, lows, highs = (post[k].to_numpy() for k in ("close", "low", "high"))
    if ((closes - level) * d < -tol * atr).any():
        return None, "Breakout failed (M5 closed back inside the level)", None
    window = slice(0, min(len(post), max_bars))
    touch = np.flatnonzero((lows[window] <= level + tol * atr) if d > 0 else (highs[window] >= level - tol * atr))
    if touch.size == 0:
        return None, ("Retest window expired" if len(post) >= max_bars else "Retest missing"), None
    t = int(touch[-1])                                       # the most recent touch inside the window
    if len(post) - 1 - t > confirm_bars:
        return None, "Confirmation too late after the retest", None
    extreme = float(lows[t:].min() if d > 0 else highs[t:].max())
    return len(m5) - len(post) + t, "", extreme


class BreakoutRetestStrategy:
    name = NAME

    def __init__(self, engine):
        self.engine = engine
        self.cfg = engine.cfg

    def setups(self, ctx, atr15: float) -> Tuple[list, str]:
        """Valid (level, direction, breakout index, retest extreme, trigger) setups, or the furthest reason."""
        st = self.cfg.strategies
        f = ctx.frames
        m5, m15 = f[Timeframe.M5], f[Timeframe.M15]
        lookback = int(math.ceil(st.br_max_retest_bars / 3)) + 1
        levels = prior_day_level(f.get(Timeframe.D1)) + session_levels(m15, ctx.now)
        found, best = [], (-1, "Breakout not confirmed (no M15 close beyond a level)")
        for d in (1, -1):
            cands = [(lv.kind, lv.high if d > 0 else lv.low, breakout_bar(m15, lv.high if d > 0 else lv.low, d,
                      lv.formed_at, lookback, st.br_min_strength_atr, st.br_min_body)) for lv in levels]
            cands += [("RANGE", lvl, i) for i, lvl in consolidation_breakouts(
                m15, d, lookback, st.br_consol_bars, st.br_consol_max_atr, st.br_min_strength_atr, st.br_min_body)]
            for kind, lvl, i in cands:
                if i is None:
                    continue
                after = m15.index[i] + M15
                t, why, extreme = retest(m5, lvl, d, after, atr15, st.br_retest_tol_atr, st.br_max_retest_bars,
                                         st.br_confirm_bars)
                if t is None:
                    best = max(best, (STAGE["retest"], why))
                    continue
                trig = m5_trigger(m5, d, 1, st.tp_m5_ema, level=lvl)
                if trig is None or (float(m5["close"].iloc[-1]) - lvl) * d <= 0:
                    best = max(best, (STAGE["confirm"], "Breakout retest not confirmed on the last M5 close"))
                    continue
                found.append({"kind": kind, "level": lvl, "d": d, "i": i, "extreme": extreme, "trigger": trig[0],
                              "breakout_time": m15.index[i]})
        return found, best[1]

    def evaluate(self, ctx) -> EvaluationResult:
        res = EvaluationResult(symbol=ctx.symbol, time=ctx.now, candidate=None)
        eng, st = self.engine, self.cfg.strategies
        if not eng.hard_gates(ctx, res):
            return res
        f = ctx.frames
        m15, h1, h4 = f[Timeframe.M15], f[Timeframe.H1], f[Timeframe.H4]
        atr15 = float(m15["atr"].iloc[-1])
        if np.isnan(atr15) or atr15 <= 0:
            res.rejections.append("M15 ATR unavailable")
            return res
        pct = float(m15["atr_pct"].iloc[-1]) if not np.isnan(m15["atr_pct"].iloc[-1]) else None
        if pct is not None and pct < st.br_min_atr_pct:
            res.rejections.append(f"Volatility too low for a breakout (ATR percentile {pct:.2f})")
            return res
        found, why = self.setups(ctx, atr15)
        if not found:
            res.rejections.append(why)
            return res
        s = max(found, key=lambda x: (x["breakout_time"], QUALITY[x["kind"]]))   # most recent, then best level
        d, lvl = s["d"], s["level"]
        direction = Direction.from_sign(d)
        res.direction = direction
        entry = ctx.ask if d > 0 else ctx.bid
        ext = (entry - lvl) * d / atr15
        if ext > st.br_max_extension_atr:
            res.rejections.append(f"Price too extended from the broken level ({ext:.1f} ATR > {st.br_max_extension_atr:g})")
            return res
        t_h1, t_h4 = eng.tf_trend(h1.iloc[-1]), eng.tf_trend(h4.iloc[-1])
        if st.br_htf_filter == "not_against" and t_h4 * d < -0.5:
            res.rejections.append("Breakout against the H4 trend")
            return res
        fa = eng.fundamental_gate(ctx.spec, direction, ctx.now, res)
        if fa is None:
            return res
        spread = ctx.ask - ctx.bid
        plan = plan_for(eng, ctx, direction, s["extreme"], atr15, spread, res)
        if plan is None:
            return res

        # ---- scoring -----------------------------------------------------------------------------
        W, name = WEIGHTS, "bullish" if d > 0 else "bearish"
        kind_label = {"PD": "previous-day " + ("high" if d > 0 else "low"), "ASIA": "Asian range",
                      "LONDON": "London range", "NY": "New York range", "RANGE": "consolidation range"}[s["kind"]]
        comps = []
        htf = 0.5 + (0.25 if t_h1 * d > 0.15 else 0.0) + (0.25 if t_h4 * d > 0.15 else 0.0) \
            - (0.3 if t_h1 * d < -0.15 else 0.0)
        c = ComponentScore("htf_trend", max(0.0, htf), W["htf_trend"])
        if t_h4 * d > 0.15:
            c.reasons.append(f"Breakout with the H4 {name} trend")
        if t_h1 * d < -0.15:
            c.warnings.append("H1 trend points the other way")
        comps.append(c)
        strength = {"bull_engulf": 1.0, "bear_engulf": 1.0, "bull_pin": 0.85, "bear_pin": 0.85, "reclaim": 0.7,
                    "strong_close": 0.75}[s["trigger"]]
        comps.append(ComponentScore("entry_confirmation", strength, W["entry_confirmation"],
                                    [f"Retest of the {kind_label} confirmed by an M5 {PRETTY[s['trigger']]}"]))
        a_i = float(m15["atr"].iloc[s["i"]])
        brk = (float(m15["close"].iloc[s["i"]]) - lvl) * d / a_i if a_i > 0 else 0.0
        comps.append(ComponentScore("market_structure", min(1.0, QUALITY[s["kind"]] + 0.1 * max(0.0, brk - 0.25) / 0.25),
                                    W["market_structure"], [f"M15 close {brk:.2f} ATR beyond the {kind_label}"]))
        ms_score, ms_reasons = momentum_score(m15, d)
        comps.append(ComponentScore("momentum", ms_score, W["momentum"], ms_reasons))
        v, vr = volume_score(m15, s["i"])
        comps.append(ComponentScore("volume", v, W["volume"], [r.replace("trigger", "breakout candle") for r in vr]))
        room = plan.room_to_obstacle_r
        comps.append(ComponentScore("risk_reward", 0.7 if room is None else min(1.0, room / 4.0), W["risk_reward"],
                                    [f"RR 1:{plan.primary_rr:.1f}" + ("" if room is None else f", {room:.1f}R to next opposing level")]))
        sm, label = session_market_score(ctx, spread, atr15, self.cfg.risk.max_spread_atr_ratio, fa.score)
        comps.append(ComponentScore("session_market", sm, W["session_market"], [], list(fa.warnings)))
        setup = {"PD": "PDH" if d > 0 else "PDL", "ASIA": "ASIA_RANGE", "LONDON": "LONDON_RANGE", "NY": "NY_RANGE",
                 "RANGE": "RANGE"}[s["kind"]] + "_BREAK_RETEST"
        expl = (f"M15 closed {'above' if d > 0 else 'below'} the {kind_label} {lvl:.{ctx.spec.digits}f}, price retested "
                f"it and the M5 {PRETTY[s['trigger']]} confirmed")
        return build_candidate(eng, ctx, res, NAME, setup, direction, plan, comps, st.breakout_score_threshold, atr15,
                               spread, expl, "M5", "M15",
                               {"atr_pct": pct, "trigger": s["trigger"], "level": lvl, "level_kind": s["kind"],
                                "breakout_time": s["breakout_time"].isoformat(), "breakout_atr": round(brk, 2),
                                "extension_atr": round(ext, 2), "tags": [f"level:{s['kind']}", f"m5:{s['trigger']}"]})
