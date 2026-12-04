"""
Independent signal strategies next to the SMC/ICT engine (core/signal_engine.py):

  TREND_PULLBACK   H1 trend (EMA 50/200, slope, ADX) -> M15 pullback to EMA 20/50 -> closed M5 trigger
  BREAKOUT_RETEST  previous-day / session / consolidation level -> M15 close beyond -> M5 retest + confirmation

Both reuse the SMC engine's shared gates (sessions, broker hours, spread, weekly buffers, portfolio limits),
its fundamentals gate (news blackout, gold macro) and the RiskManager plan (structural SL, 1R/2R/3R TPs,
minimum RR, opposing-level room, spread/ATR). Neither requires an SMC/ICT setup.
"""
STRATEGY_IDS = ("SMC_ICT", "TREND_PULLBACK", "BREAKOUT_RETEST")
LABELS = {"SMC_ICT": "SMC/ICT", "TREND_PULLBACK": "TREND PULLBACK", "BREAKOUT_RETEST": "BREAKOUT RETEST"}


def label_of(strategy: str) -> str:
    return LABELS.get(strategy or "SMC_ICT", str(strategy))
