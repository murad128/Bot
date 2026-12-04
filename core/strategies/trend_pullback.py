"""
Strategy B - Trend Pullback (independent of SMC/ICT).

  H1   trend: close and fast EMA on the trend side of the slow EMA (default 50/200), fast-EMA slope beyond
       TP_H1_SLOPE_MIN and ADX >= TP_H1_ADX_MIN (sideways filter); H4 must not strongly oppose it.
  M15  fast EMA (20) beyond slow EMA (50) in the trend direction; within the last TP_PULLBACK_BARS bars
       price came back to the fast EMA (+- TP_TOUCH_TOL_ATR x ATR) WITHOUT a close beyond the slow EMA by
       more than TP_INVALID_TOL_ATR x ATR (that would invalidate the trend); the last M15 close is back on
       the trend side of the slow EMA.
  M5   a CLOSED trigger in the trend direction within the last TP_TRIGGER_BARS bars: engulfing, pin bar or
       a reclaim of the M5 EMA. No trigger, no signal. An EMA crossover alone is never a signal.
  Not chasing: entry within TP_MAX_EXTENSION_ATR x ATR(M15) of the M15 fast EMA.
  SL beyond the pullback extreme (RiskManager: ATR buffer + spread, 1-3 ATR, 1R/2R/3R, min RR, room).
"""
from __future__ import annotations

import numpy as np

from core.domain import ComponentScore, Direction, EvaluationResult, Timeframe
from core.strategies.base import (PRETTY, WEIGHTS, build_candidate, ema_series, m5_trigger, momentum_score,
                                  plan_for, session_market_score, volume_score)

NAME = "TREND_PULLBACK"
SETUP = "EMA_PULLBACK"


def h1_trend(h1, fast: int, slow: int, slope_min: float, adx_min: float):
    """(direction or 0, reason). Direction only when price, EMAs, slope and ADX all agree."""
    ef, es = ema_series(h1, fast), ema_series(h1, slow)
    f, s, c = float(ef.iloc[-1]), float(es.iloc[-1]), float(h1["close"].iloc[-1])
    if np.isnan(f) or np.isnan(s):
        return 0, "H1 EMAs not available yet"
    atr = float(h1["atr"].iloc[-1])
    slope = (f - float(ef.iloc[-6])) / atr if atr > 0 and len(ef) > 6 else 0.0
    d = 1 if (c > s and f > s) else -1 if (c < s and f < s) else 0
    if d == 0:
        return 0, f"Trend not confirmed (H1 price and EMA {fast} on opposite sides of EMA {slow})"
    if slope * d < 0:
        return 0, f"Trend not confirmed (H1 EMA {fast} slope {slope:+.2f} against the trend)"
    if slope * d < slope_min:
        return 0, f"Trend not confirmed (H1 EMA {fast} slope {slope:+.2f} too flat)"
    adx = float(h1["adx"].iloc[-1]) if not np.isnan(h1["adx"].iloc[-1]) else 0.0
    if adx < adx_min:
        return 0, f"H1 sideways (ADX {adx:.0f} < {adx_min:g})"
    return d, ""


def find_pullback(m15, d: int, fast: int, slow: int, bars: int, touch_tol: float, invalid_tol: float):
    """(ok, reason, extreme). extreme = the pullback low (buy) / high (sell) used as invalidation."""
    ef, es = ema_series(m15, fast), ema_series(m15, slow)
    atr = float(m15["atr"].iloc[-1])
    if np.isnan(ef.iloc[-1]) or np.isnan(es.iloc[-1]) or not atr > 0:
        return False, "M15 EMAs not available yet", None
    if (ef.iloc[-1] - es.iloc[-1]) * d <= 0:
        return False, f"Pullback not valid (M15 EMA {fast} not beyond EMA {slow})", None
    w = m15.tail(bars)
    wf, ws = ef.tail(bars), es.tail(bars)
    if d > 0:
        touched = bool((w["low"] <= wf + touch_tol * atr).any())
        broken = bool((w["close"] < ws - invalid_tol * atr).any())
        extreme = float(w["low"].min())
    else:
        touched = bool((w["high"] >= wf - touch_tol * atr).any())
        broken = bool((w["close"] > ws + invalid_tol * atr).any())
        extreme = float(w["high"].max())
    if not touched:
        return False, f"Pullback not valid (no return to M15 EMA {fast})", None
    if broken:
        return False, f"Pullback invalidated the trend (M15 close beyond EMA {slow})", None
    if (float(m15["close"].iloc[-1]) - float(es.iloc[-1])) * d <= 0:
        return False, f"Pullback not valid (M15 close not back beyond EMA {slow})", None
    return True, "", extreme


class TrendPullbackStrategy:
    name = NAME

    def __init__(self, engine):
        self.engine = engine                     # SignalEngine: shared gates, SMC snapshots, risk manager
        self.cfg = engine.cfg

    def evaluate(self, ctx) -> EvaluationResult:
        res = EvaluationResult(symbol=ctx.symbol, time=ctx.now, candidate=None)
        eng, st = self.engine, self.cfg.strategies
        if not eng.hard_gates(ctx, res):
            return res
        f = ctx.frames
        m5, m15, h1, h4 = f[Timeframe.M5], f[Timeframe.M15], f[Timeframe.H1], f[Timeframe.H4]
        atr15 = float(m15["atr"].iloc[-1])
        if np.isnan(atr15) or atr15 <= 0:
            res.rejections.append("M15 ATR unavailable")
            return res
        d, why = h1_trend(h1, st.tp_h1_ema_fast, st.tp_h1_ema_slow, st.tp_h1_slope_min, st.tp_h1_adx_min)
        if d == 0:
            res.rejections.append(why)
            return res
        t_h4 = eng.tf_trend(h4.iloc[-1])
        if t_h4 * d < -0.5:
            res.rejections.append("H4 trend against the H1 trend")
            return res
        direction = Direction.from_sign(d)
        res.direction = direction
        ok, why, extreme = find_pullback(m15, d, st.tp_m15_ema_fast, st.tp_m15_ema_slow, st.tp_pullback_bars,
                                         st.tp_touch_tol_atr, st.tp_invalid_tol_atr)
        if not ok:
            res.rejections.append(why)
            return res
        trig = m5_trigger(m5, d, st.tp_trigger_bars, st.tp_m5_ema)
        if trig is None:
            res.rejections.append("No M5 confirmation (engulfing, pin bar or EMA reclaim)")
            return res
        entry = ctx.ask if d > 0 else ctx.bid
        e_fast = float(ema_series(m15, st.tp_m15_ema_fast).iloc[-1])
        ext = (entry - e_fast) * d / atr15
        if ext > st.tp_max_extension_atr:
            res.rejections.append(f"Price too extended from the pullback area ({ext:.1f} ATR > {st.tp_max_extension_atr:g})")
            return res
        fa = eng.fundamental_gate(ctx.spec, direction, ctx.now, res)
        if fa is None:
            return res
        spread = ctx.ask - ctx.bid
        plan = plan_for(eng, ctx, direction, extreme, atr15, spread, res)
        if plan is None:
            return res

        # ---- scoring -----------------------------------------------------------------------------
        W, name = WEIGHTS, "bullish" if d > 0 else "bearish"
        comps = []
        r1 = h1.iloc[-1]
        aligned = (r1["ema20"] - r1["ema50"]) * d > 0 and (r1["ema50"] - r1["ema200"]) * d > 0
        c = ComponentScore("htf_trend", 0.6 + (0.2 if aligned else 0.0) + (0.2 if t_h4 * d > 0.3 else 0.0),
                           W["htf_trend"], [f"H1 {name} trend (EMA {st.tp_h1_ema_fast}/{st.tp_h1_ema_slow}, ADX)"])
        if t_h4 * d > 0.3:
            c.reasons.append(f"H4 {name} as well")
        comps.append(c)
        kind, ago = trig
        strength = {"bull_engulf": 1.0, "bear_engulf": 1.0, "bull_pin": 0.85, "bear_pin": 0.85, "reclaim": 0.7}[kind]
        comps.append(ComponentScore("entry_confirmation", strength * (1.0 if ago == 0 else 0.85), W["entry_confirmation"],
                                    [f"M5 {PRETTY[kind]} after the M15 pullback"]))
        snap_h1 = eng.smc(ctx.symbol, Timeframe.H1, h1)
        snap15 = eng.smc(ctx.symbol, Timeframe.M15, m15)
        ms = (0.6 if snap_h1.trend == d else 0.2 if snap_h1.trend == 0 else 0.0) + (0.4 if snap15.trend == d else 0.0)
        c = ComponentScore("market_structure", ms, W["market_structure"])
        if snap_h1.trend == d:
            c.reasons.append(f"H1 {name} market structure")
        elif snap_h1.trend == -d:
            c.warnings.append(f"H1 structure still {'bearish' if d > 0 else 'bullish'}")
        comps.append(c)
        ms_score, ms_reasons = momentum_score(m15, d)
        comps.append(ComponentScore("momentum", ms_score, W["momentum"], ms_reasons))
        v, vr = volume_score(m5, len(m5) - 1 - ago)
        comps.append(ComponentScore("volume", v, W["volume"], vr))
        room = plan.room_to_obstacle_r
        comps.append(ComponentScore("risk_reward", 0.7 if room is None else min(1.0, room / 4.0), W["risk_reward"],
                                    [f"RR 1:{plan.primary_rr:.1f}" + ("" if room is None else f", {room:.1f}R to next opposing level")]))
        sm, label = session_market_score(ctx, spread, atr15, self.cfg.risk.max_spread_atr_ratio, fa.score)
        comps.append(ComponentScore("session_market", sm, W["session_market"], [], list(fa.warnings)))
        expl = (f"H1 {name} trend; M15 pulled back to EMA {st.tp_m15_ema_fast} and held EMA {st.tp_m15_ema_slow}; "
                f"M5 {PRETTY[kind]} confirmed the resumption")
        pct = float(m15["atr_pct"].iloc[-1]) if not np.isnan(m15["atr_pct"].iloc[-1]) else None
        return build_candidate(eng, ctx, res, NAME, SETUP, direction, plan, comps, st.trend_score_threshold, atr15,
                               spread, expl, "M5", "H1",
                               {"atr_pct": pct, "trigger": kind, "pullback_extreme": extreme,
                                "extension_atr": round(ext, 2), "t_h4": round(t_h4, 3),
                                "tags": [f"m5:{kind}"]})
