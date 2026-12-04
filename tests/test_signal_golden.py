"""
Golden regression: signal generation and Telegram message texts must stay byte-for-byte unchanged.

The expected values were captured from the code BEFORE the Time Machine report was added
(capture: GOLDEN_CAPTURE=1 python -m pytest tests/test_signal_golden.py -s). If a future change
alters a signal or a message on purpose, re-capture and review the diff deliberately.
"""
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from backtesting.backtest_engine import Backtester
from backtesting.historical_data import synthetic_ohlc
from core.domain import SymbolSpec, Timeframe
from core.signal_engine import MarketContext, SignalEngine

GOLD = SymbolSpec("XAUUSD", "XAUUSD", 0.01, 2, 0.10, 4.0, True, ["USD"], 0.0, 0.0)
EUR = SymbolSpec("EURUSD", "EURUSD", 0.00001, 5, 0.0001, 2.0, False, ["EUR", "USD"], 0.0, 0.0)

# ---- captured from the unmodified code (see module docstring) ----------------------------------------------
EXPECTED = {
    'gold_signals': [
        ["2024-02-20T01:30:00+00:00", "SELL", "FVG_RETEST", 63.5, 1660.32, 1664.83, [1655.81, 1651.3, 1646.8], 4.507685],
        ["2024-02-20T01:35:00+00:00", "SELL", "FVG_RETEST", 65.5, 1660.17, 1664.83, [1655.52, 1650.87, 1646.22], 4.651319],
        ["2024-02-20T01:40:00+00:00", "SELL", "FVG_RETEST", 65.5, 1659.45, 1664.83, [1654.07, 1648.7, 1643.32], 5.376556],
        ["2024-02-20T02:30:00+00:00", "SELL", "FVG_RETEST", 70.9, 1661.51, 1663.96, [1659.06, 1656.61, 1654.17], 2.44736],
        ["2024-02-20T02:45:00+00:00", "SELL", "FVG_RETEST", 74.2, 1666.02, 1669.19, [1662.84, 1659.66, 1656.49], 3.176429],
        ["2024-02-20T02:50:00+00:00", "SELL", "FVG_RETEST", 76.2, 1665.87, 1669.19, [1662.54, 1659.21, 1655.88], 3.327636],
        ["2024-02-20T02:55:00+00:00", "SELL", "FVG_RETEST", 72.8, 1664.9, 1669.19, [1660.62, 1656.33, 1652.04], 4.288911],
        ["2024-02-20T03:05:00+00:00", "SELL", "FVG_RETEST", 69.5, 1663.51, 1669.17, [1657.84, 1652.17, 1646.5], 5.667062],
        ["2024-02-20T03:10:00+00:00", "SELL", "FVG_RETEST", 69.5, 1664.1, 1669.17, [1659.03, 1653.95, 1648.88], 5.073138],
        ["2024-02-20T03:30:00+00:00", "SELL", "TREND_PULLBACK", 64.3, 1664.72, 1667.55, [1661.89, 1659.05, 1656.22], 2.833617],
        ["2024-02-20T03:35:00+00:00", "SELL", "TREND_PULLBACK", 65.7, 1665.04, 1667.55, [1662.53, 1660.02, 1657.51], 2.512117],
        ["2024-02-20T04:05:00+00:00", "SELL", "FVG_RETEST", 59.9, 1669.59, 1674.06, [1665.12, 1660.65, 1656.18], 4.469822],
        ["2024-02-20T04:10:00+00:00", "SELL", "FVG_RETEST", 59.6, 1669.24, 1674.06, [1664.42, 1659.6, 1654.78], 4.819784],
        ["2024-02-20T04:15:00+00:00", "SELL", "FVG_RETEST", 61.7, 1669.38, 1674.64, [1664.12, 1658.85, 1653.59], 5.26405],
        ["2024-02-20T05:35:00+00:00", "SELL", "BREAKOUT_RETEST", 59.9, 1666.95, 1670.56, [1663.35, 1659.74, 1656.14], 3.606204],
        ["2024-02-20T09:00:00+00:00", "SELL", "FVG_RETEST", 71.5, 1662.24, 1666.68, [1657.8, 1653.36, 1648.92], 4.440786],
        ["2024-02-20T09:05:00+00:00", "SELL", "FVG_RETEST", 71.5, 1662.1, 1666.68, [1657.52, 1652.94, 1648.36], 4.578659],
        ["2024-02-20T17:45:00+00:00", "SELL", "BREAKOUT_RETEST", 70.1, 1654.49, 1662.32, [1646.66, 1638.83, 1631.0], 7.831061],
        ["2024-02-20T18:00:00+00:00", "SELL", "BREAKOUT_RETEST", 71.1, 1654.54, 1661.48, [1647.6, 1640.66, 1633.72], 6.939584],
        ["2024-02-20T18:05:00+00:00", "SELL", "BREAKOUT_RETEST", 71.1, 1655.0, 1661.48, [1648.52, 1642.04, 1635.55], 6.481988],
        ["2024-02-20T18:10:00+00:00", "SELL", "BREAKOUT_RETEST", 72.0, 1655.24, 1661.48, [1649.0, 1642.76, 1636.52], 6.240054],
        ["2024-02-20T18:15:00+00:00", "SELL", "BREAKOUT_RETEST", 70.0, 1653.85, 1658.67, [1649.02, 1644.2, 1639.37], 4.825624],
        ["2024-02-20T18:20:00+00:00", "SELL", "BREAKOUT_RETEST", 70.0, 1654.69, 1658.67, [1650.72, 1646.74, 1642.76], 3.977184],
        ["2024-02-20T18:25:00+00:00", "SELL", "BREAKOUT_RETEST", 72.0, 1654.33, 1658.67, [1649.98, 1645.64, 1641.29], 4.344443],
        ["2024-02-20T18:35:00+00:00", "SELL", "BREAKOUT_RETEST", 69.4, 1653.1, 1658.65, [1647.54, 1641.98, 1636.43], 5.556201],
        ["2024-02-20T18:40:00+00:00", "SELL", "BREAKOUT_RETEST", 67.4, 1651.56, 1658.65, [1644.48, 1637.39, 1630.3], 7.086982],
        ["2024-02-20T18:45:00+00:00", "SELL", "BREAKOUT_RETEST", 69.0, 1650.95, 1657.27, [1644.63, 1638.32, 1632.0], 6.318273],
        ["2024-02-20T18:50:00+00:00", "SELL", "BREAKOUT_RETEST", 69.0, 1651.77, 1657.27, [1646.28, 1640.78, 1635.28], 5.497702],
        ["2024-02-20T18:55:00+00:00", "SELL", "BREAKOUT_RETEST", 67.8, 1651.19, 1657.27, [1645.1, 1639.02, 1632.93], 6.085456],
        ["2024-02-20T22:00:00+00:00", "SELL", "TREND_PULLBACK", 61.6, 1650.6, 1652.91, [1648.29, 1645.97, 1643.66], 2.311884],
        ["2024-02-20T22:05:00+00:00", "SELL", "TREND_PULLBACK", 61.8, 1650.95, 1653.27, [1648.64, 1646.33, 1644.02], 2.311884],
        ["2024-02-20T22:10:00+00:00", "SELL", "TREND_PULLBACK", 61.7, 1650.81, 1653.12, [1648.5, 1646.19, 1643.88], 2.311884],
        ["2024-02-20T22:20:00+00:00", "SELL", "TREND_PULLBACK", 61.7, 1650.8, 1653.02, [1648.57, 1646.35, 1644.13], 2.224026],
        ["2024-02-21T01:35:00+00:00", "SELL", "FVG_RETEST", 67.1, 1635.25, 1640.66, [1629.83, 1624.42, 1619.01], 5.410741],
        ["2024-02-21T01:40:00+00:00", "SELL", "FVG_RETEST", 67.1, 1634.94, 1640.66, [1629.23, 1623.52, 1617.8], 5.713285],
        ["2024-02-21T01:45:00+00:00", "SELL", "FVG_RETEST", 67.1, 1634.32, 1637.46, [1631.18, 1628.04, 1624.9], 3.13924],
        ["2024-02-21T01:55:00+00:00", "SELL", "FVG_RETEST", 67.1, 1633.49, 1637.46, [1629.52, 1625.56, 1621.59], 3.968316],
        ["2024-02-21T02:00:00+00:00", "SELL", "FVG_RETEST", 65.7, 1632.65, 1637.47, [1627.84, 1623.03, 1618.21], 4.813178],
        ["2024-02-21T02:05:00+00:00", "SELL", "FVG_RETEST", 65.7, 1632.78, 1637.47, [1628.1, 1623.41, 1618.73], 4.68502],
        ["2024-02-21T02:20:00+00:00", "SELL", "FVG_RETEST", 65.1, 1631.3, 1637.44, [1625.15, 1619.0, 1612.86], 6.146325],
        ["2024-02-21T02:25:00+00:00", "SELL", "FVG_RETEST", 65.1, 1630.9, 1637.44, [1624.35, 1617.81, 1611.26], 6.544849],
        ["2024-02-21T03:00:00+00:00", "SELL", "FVG_RETEST", 64.7, 1632.01, 1634.89, [1629.12, 1626.24, 1623.35], 2.88525],
        ["2024-02-21T03:05:00+00:00", "SELL", "FVG_RETEST", 65.6, 1632.47, 1634.9, [1630.04, 1627.6, 1625.17], 2.433621],
        ["2024-02-21T03:10:00+00:00", "SELL", "FVG_RETEST", 66.7, 1632.15, 1634.89, [1629.41, 1626.66, 1623.92], 2.743807],
        ["2024-02-21T03:25:00+00:00", "SELL", "FVG_RETEST", 59.0, 1630.44, 1634.87, [1626.02, 1621.59, 1617.17], 4.425221],
        ["2024-02-21T03:45:00+00:00", "SELL", "FVG_RETEST", 55.8, 1630.89, 1633.56, [1628.23, 1625.57, 1622.91], 2.662917],
        ["2024-02-21T06:00:00+00:00", "SELL", "FVG_RETEST", 61.2, 1625.19, 1631.52, [1618.87, 1612.55, 1606.22], 6.323068],
        ["2024-02-21T06:05:00+00:00", "SELL", "FVG_RETEST", 61.2, 1625.17, 1631.52, [1618.82, 1612.47, 1606.12], 6.349047],
        ["2024-02-21T06:10:00+00:00", "SELL", "FVG_RETEST", 62.1, 1625.41, 1631.52, [1619.3, 1613.19, 1607.08], 6.108459],
        ["2024-02-21T06:15:00+00:00", "SELL", "FVG_RETEST", 62.5, 1626.46, 1629.04, [1623.88, 1621.3, 1618.72], 2.581003],
        ["2024-02-21T06:20:00+00:00", "SELL", "FVG_RETEST", 63.7, 1624.14, 1628.47, [1619.8, 1615.47, 1611.14], 4.332687],
        ["2024-02-21T06:25:00+00:00", "SELL", "FVG_RETEST", 63.7, 1623.66, 1628.47, [1618.85, 1614.04, 1609.24], 4.808181],
        ["2024-02-21T09:15:00+00:00", "SELL", "FVG_RETEST", 67.0, 1615.7, 1621.73, [1609.67, 1603.63, 1597.6], 6.032834],
        ["2024-02-21T09:20:00+00:00", "SELL", "FVG_RETEST", 67.0, 1615.75, 1621.73, [1609.78, 1603.8, 1597.82], 5.977007],
        ["2024-02-21T09:25:00+00:00", "SELL", "FVG_RETEST", 67.0, 1615.12, 1621.73, [1608.51, 1601.89, 1595.28], 6.612864],
        ["2024-02-21T09:30:00+00:00", "SELL", "FVG_RETEST", 69.8, 1615.09, 1621.09, [1609.08, 1603.07, 1597.06], 6.007257],
        ["2024-02-21T09:35:00+00:00", "SELL", "FVG_RETEST", 69.8, 1615.76, 1621.09, [1610.42, 1605.09, 1599.75], 5.335339],
        ["2024-02-21T09:40:00+00:00", "SELL", "FVG_RETEST", 68.9, 1614.74, 1621.09, [1608.38, 1602.03, 1595.67], 6.356065],
        ["2024-02-21T12:00:00+00:00", "SELL", "FVG_RETEST", 66.9, 1610.55, 1613.17, [1607.92, 1605.29, 1602.66], 2.627936],
        ["2024-02-21T12:05:00+00:00", "SELL", "FVG_RETEST", 67.8, 1611.12, 1613.67, [1608.58, 1606.04, 1603.49], 2.544516],
        ["2024-02-21T12:10:00+00:00", "SELL", "FVG_RETEST", 69.0, 1611.12, 1613.66, [1608.57, 1606.03, 1603.48], 2.544516],
        ["2024-02-21T12:15:00+00:00", "SELL", "OB_RETEST", 72.7, 1611.3, 1617.39, [1605.2, 1599.1, 1593.0], 6.096849],
        ["2024-02-21T12:20:00+00:00", "SELL", "OB_RETEST", 72.7, 1611.13, 1617.39, [1604.86, 1598.59, 1592.33], 6.266324],
        ["2024-02-21T17:15:00+00:00", "SELL", "FVG_RETEST", 69.7, 1594.06, 1601.52, [1586.6, 1579.14, 1571.68], 7.458168],
        ["2024-02-21T17:25:00+00:00", "SELL", "FVG_RETEST", 70.3, 1593.35, 1601.52, [1585.19, 1577.03, 1568.87], 8.162055],
        ["2024-02-21T18:40:00+00:00", "SELL", "FVG_RETEST", 64.8, 1599.21, 1601.73, [1596.69, 1594.17, 1590.54], 2.519932],
        ["2024-02-21T18:45:00+00:00", "SELL", "FVG_RETEST", 62.2, 1599.03, 1601.65, [1596.42, 1593.8, 1590.55], 2.616319],
        ["2024-02-21T18:50:00+00:00", "SELL", "FVG_RETEST", 61.4, 1598.7, 1601.48, [1595.92, 1593.13, 1590.35], 2.78263],
        ["2024-02-21T19:15:00+00:00", "SELL", "FVG_RETEST", 64.0, 1599.87, 1602.75, [1597.0, 1594.13, 1590.57], 2.872962],
        ["2024-02-21T19:20:00+00:00", "SELL", "FVG_RETEST", 62.3, 1600.64, 1603.51, [1597.77, 1594.9, 1590.57], 2.872962],
        ["2024-02-21T19:25:00+00:00", "SELL", "FVG_RETEST", 64.0, 1601.39, 1604.27, [1598.52, 1595.65, 1590.57], 2.872962],
        ["2024-02-21T19:30:00+00:00", "SELL", "FVG_RETEST", 63.3, 1600.93, 1603.88, [1597.99, 1595.05, 1590.56], 2.944308],
        ["2024-02-21T19:35:00+00:00", "SELL", "FVG_RETEST", 64.2, 1600.27, 1603.88, [1596.66, 1593.05, 1589.44], 3.609374],
        ["2024-02-21T23:05:00+00:00", "SELL", "FVG_RETEST", 70.6, 1589.94, 1594.85, [1585.03, 1580.12, 1575.21], 4.908409],
        ["2024-02-21T23:10:00+00:00", "SELL", "FVG_RETEST", 68.6, 1590.22, 1594.85, [1585.6, 1580.97, 1576.35], 4.625032],
        ["2024-02-21T23:30:00+00:00", "SELL", "BREAKOUT_RETEST", 64.7, 1587.8, 1594.21, [1581.38, 1574.96, 1568.55], 6.41656],
        ["2024-02-21T23:35:00+00:00", "SELL", "BREAKOUT_RETEST", 65.5, 1587.86, 1594.21, [1581.5, 1575.14, 1568.79], 6.356695],
        ["2024-02-21T23:40:00+00:00", "SELL", "BREAKOUT_RETEST", 65.5, 1587.8, 1594.21, [1581.39, 1574.98, 1568.57], 6.411201],
        ["2024-02-22T01:15:00+00:00", "SELL", "FVG_RETEST", 65.1, 1580.14, 1585.32, [1574.96, 1569.78, 1564.6], 5.180714],
        ["2024-02-22T01:20:00+00:00", "SELL", "FVG_RETEST", 65.1, 1580.12, 1585.32, [1574.91, 1569.71, 1564.5], 5.205146],
        ["2024-02-22T01:25:00+00:00", "SELL", "FVG_RETEST", 65.1, 1579.03, 1585.32, [1572.73, 1566.44, 1560.14], 6.294779],
        ["2024-02-22T01:50:00+00:00", "SELL", "FVG_RETEST", 72.6, 1583.02, 1585.88, [1580.16, 1577.3, 1574.44], 2.860131],
        ["2024-02-22T01:55:00+00:00", "SELL", "FVG_RETEST", 72.6, 1583.38, 1586.24, [1580.52, 1577.66, 1574.8], 2.860131],
        ["2024-02-22T02:00:00+00:00", "SELL", "FVG_RETEST", 71.2, 1582.45, 1585.28, [1579.62, 1576.79, 1573.97], 2.828735],
        ["2024-02-22T02:05:00+00:00", "SELL", "FVG_RETEST", 72.6, 1583.41, 1586.22, [1580.6, 1577.79, 1574.98], 2.811125],
        ["2024-02-22T02:10:00+00:00", "SELL", "FVG_RETEST", 71.2, 1582.59, 1585.4, [1579.78, 1576.97, 1574.16], 2.811125],
        ["2024-02-22T04:45:00+00:00", "SELL", "FVG_RETEST", 62.8, 1578.11, 1580.52, [1575.69, 1573.28, 1570.87], 2.412501],
        ["2024-02-22T04:50:00+00:00", "SELL", "FVG_RETEST", 61.9, 1577.65, 1580.52, [1574.79, 1571.92, 1569.06], 2.865003],
        ["2024-02-22T05:05:00+00:00", "SELL", "FVG_RETEST", 67.1, 1578.06, 1580.54, [1575.58, 1573.1, 1570.62], 2.479936],
        ["2024-02-22T05:10:00+00:00", "SELL", "FVG_RETEST", 67.1, 1578.07, 1580.54, [1575.6, 1573.13, 1570.66], 2.471044],
        ["2024-02-22T05:15:00+00:00", "SELL", "FVG_RETEST", 65.1, 1577.38, 1580.53, [1574.23, 1571.09, 1567.94], 3.148771],
        ["2024-02-22T05:20:00+00:00", "SELL", "FVG_RETEST", 65.1, 1577.04, 1580.53, [1573.56, 1570.07, 1566.58], 3.488165],
        ["2024-02-22T05:25:00+00:00", "SELL", "FVG_RETEST", 65.1, 1576.57, 1580.53, [1572.6, 1568.64, 1564.68], 3.964114],
        ["2024-02-22T07:50:00+00:00", "SELL", "OB_RETEST", 72.6, 1576.78, 1580.57, [1572.98, 1569.19, 1565.39], 3.794875],
        ["2024-02-22T07:55:00+00:00", "SELL", "OB_RETEST", 72.6, 1577.03, 1580.57, [1573.49, 1569.96, 1566.42], 3.539429],
        ["2024-02-22T14:15:00+00:00", "SELL", "FVG_RETEST", 62.5, 1562.23, 1567.01, [1557.45, 1552.67, 1547.88], 4.781956],
        ["2024-02-22T14:20:00+00:00", "SELL", "FVG_RETEST", 64.5, 1561.74, 1567.01, [1556.47, 1551.19, 1545.92], 5.273015],
        ["2024-02-22T14:25:00+00:00", "SELL", "FVG_RETEST", 65.4, 1563.1, 1567.01, [1559.18, 1555.26, 1551.34], 3.917513],
        ["2024-02-22T14:40:00+00:00", "SELL", "FVG_RETEST", 67.8, 1562.52, 1565.53, [1559.51, 1556.51, 1553.5], 3.008104],
        ["2024-02-22T19:30:00+00:00", "SELL", "OB_RETEST", 72.0, 1562.26, 1564.68, [1559.83, 1557.4, 1554.97], 2.427829],
        ["2024-02-22T20:30:00+00:00", "SELL", "FVG_RETEST", 64.5, 1555.97, 1563.45, [1548.48, 1540.99, 1533.5], 7.488088],
        ["2024-02-22T23:55:00+00:00", "SELL", "FVG_RETEST", 66.1, 1550.89, 1553.09, [1548.69, 1546.48, 1544.28], 2.202236],
    ],
    'eur_signals': [
        ["2024-02-20T00:15:00+00:00", "BUY", "FVG_RETEST", 64.4, 1.23012, 1.22885, [1.23139, 1.23266, 1.23393], 0.001272],
        ["2024-02-20T00:20:00+00:00", "BUY", "FVG_RETEST", 66.9, 1.23034, 1.22885, [1.23184, 1.23334, 1.23484], 0.001499],
        ["2024-02-20T00:25:00+00:00", "BUY", "FVG_RETEST", 69.0, 1.23064, 1.22885, [1.23243, 1.23422, 1.23601], 0.001791],
        ["2024-02-20T01:00:00+00:00", "BUY", "FVG_RETEST", 71.6, 1.23134, 1.22936, [1.23332, 1.2353, 1.23728], 0.00198],
        ["2024-02-20T01:05:00+00:00", "BUY", "FVG_RETEST", 71.6, 1.23006, 1.2288, [1.23132, 1.23258, 1.23384], 0.001259],
        ["2024-02-20T02:15:00+00:00", "BUY", "TREND_PULLBACK", 66.8, 1.22916, 1.22728, [1.23105, 1.23293, 1.23481], 0.001882],
        ["2024-02-20T04:00:00+00:00", "BUY", "FVG_RETEST", 71.1, 1.2331, 1.23027, [1.23593, 1.23876, 1.24159], 0.00283],
        ["2024-02-20T04:05:00+00:00", "BUY", "FVG_RETEST", 71.1, 1.23287, 1.23027, [1.23547, 1.23807, 1.24067], 0.0026],
        ["2024-02-20T06:30:00+00:00", "BUY", "FVG_RETEST", 66.3, 1.2361, 1.23426, [1.23795, 1.23979, 1.24164], 0.001844],
        ["2024-02-20T06:35:00+00:00", "BUY", "FVG_RETEST", 69.8, 1.23669, 1.23426, [1.23912, 1.24155, 1.24399], 0.002432],
        ["2024-02-20T06:40:00+00:00", "BUY", "FVG_RETEST", 69.8, 1.23695, 1.23426, [1.23965, 1.24234, 1.24504], 0.002694],
        ["2024-02-20T11:15:00+00:00", "BUY", "FVG_RETEST", 63.2, 1.24396, 1.24264, [1.24528, 1.2466, 1.24792], 0.001321],
        ["2024-02-20T11:20:00+00:00", "BUY", "FVG_RETEST", 64.8, 1.24479, 1.24267, [1.24691, 1.24903, 1.25115], 0.00212],
        ["2024-02-20T11:25:00+00:00", "BUY", "FVG_RETEST", 66.8, 1.24516, 1.24267, [1.24765, 1.25014, 1.25262], 0.002488],
        ["2024-02-20T11:30:00+00:00", "BUY", "FVG_RETEST", 64.9, 1.24525, 1.24267, [1.24784, 1.25042, 1.253], 0.002583],
        ["2024-02-20T11:40:00+00:00", "BUY", "FVG_RETEST", 63.4, 1.24562, 1.24267, [1.24857, 1.25152, 1.25448], 0.002951],
        ["2024-02-20T12:45:00+00:00", "BUY", "FVG_RETEST", 65.8, 1.24582, 1.24402, [1.24761, 1.24941, 1.2512], 0.001796],
        ["2024-02-20T12:50:00+00:00", "BUY", "FVG_RETEST", 68.7, 1.24586, 1.24402, [1.24769, 1.24953, 1.25137], 0.001837],
        ["2024-02-20T12:55:00+00:00", "BUY", "FVG_RETEST", 68.7, 1.24556, 1.24402, [1.2471, 1.24864, 1.25018], 0.00154],
        ["2024-02-20T13:00:00+00:00", "BUY", "FVG_RETEST", 68.6, 1.24598, 1.24403, [1.24792, 1.24987, 1.25182], 0.001946],
        ["2024-02-20T13:05:00+00:00", "BUY", "FVG_RETEST", 67.7, 1.2464, 1.24403, [1.24877, 1.25114, 1.25351], 0.002369],
        ["2024-02-20T13:10:00+00:00", "BUY", "FVG_RETEST", 66.6, 1.24566, 1.24403, [1.24728, 1.24891, 1.25053], 0.001626],
        ["2024-02-20T22:30:00+00:00", "BUY", "OB_RETEST", 69.9, 1.25112, 1.2499, [1.25234, 1.25355, 1.25477], 0.001217],
        ["2024-02-20T22:35:00+00:00", "BUY", "OB_RETEST", 69.5, 1.25125, 1.24991, [1.25258, 1.25392, 1.25526], 0.001338],
        ["2024-02-21T02:10:00+00:00", "BUY", "OB_RETEST", 75.1, 1.25127, 1.25002, [1.25253, 1.25378, 1.25504], 0.001255],
        ["2024-02-21T02:15:00+00:00", "BUY", "OB_RETEST", 74.8, 1.25112, 1.2499, [1.25234, 1.25356, 1.25478], 0.001222],
        ["2024-02-21T02:20:00+00:00", "BUY", "OB_RETEST", 73.5, 1.2505, 1.24928, [1.25172, 1.25295, 1.25419], 0.001222],
        ["2024-02-21T02:25:00+00:00", "BUY", "OB_RETEST", 74.6, 1.25145, 1.25022, [1.25268, 1.25391, 1.25514], 0.001232],
        ["2024-02-21T03:30:00+00:00", "BUY", "OB_RETEST", 70.1, 1.25154, 1.25023, [1.25285, 1.25416, 1.25547], 0.001309],
        ["2024-02-21T04:55:00+00:00", "BUY", "TREND_PULLBACK", 64.2, 1.25438, 1.25088, [1.25788, 1.26138, 1.26488], 0.0035],
        ["2024-02-21T05:15:00+00:00", "BUY", "BREAKOUT_RETEST", 71.1, 1.25447, 1.25293, [1.25602, 1.25756, 1.25911], 0.001544],
        ["2024-02-21T05:20:00+00:00", "BUY", "LIQUIDITY_SWEEP", 70.7, 1.25344, 1.25225, [1.25463, 1.25581, 1.257], 0.001187],
        ["2024-02-21T05:25:00+00:00", "BUY", "LIQUIDITY_SWEEP", 71.4, 1.25457, 1.25293, [1.25622, 1.25786, 1.2595], 0.001643],
        ["2024-02-21T05:30:00+00:00", "BUY", "FVG_RETEST", 70.7, 1.25402, 1.25248, [1.25556, 1.2571, 1.25864], 0.001539],
        ["2024-02-21T05:35:00+00:00", "BUY", "FVG_RETEST", 72.7, 1.25413, 1.25248, [1.25579, 1.25745, 1.2591], 0.001655],
        ["2024-02-21T09:25:00+00:00", "BUY", "BREAKOUT_RETEST", 60.3, 1.25546, 1.25277, [1.25815, 1.26083, 1.26352], 0.002687],
        ["2024-02-21T16:30:00+00:00", "BUY", "FVG_RETEST", 64.0, 1.26806, 1.26671, [1.26942, 1.27077, 1.27213], 0.001355],
        ["2024-02-21T16:35:00+00:00", "BUY", "FVG_RETEST", 62.1, 1.26937, 1.26671, [1.27204, 1.27471, 1.27737], 0.002666],
        ["2024-02-21T16:40:00+00:00", "BUY", "FVG_RETEST", 62.1, 1.26966, 1.26671, [1.27262, 1.27557, 1.27852], 0.002954],
        ["2024-02-21T18:45:00+00:00", "BUY", "FVG_RETEST", 59.7, 1.27165, 1.27062, [1.27268, 1.27371, 1.27474], 0.001029],
        ["2024-02-21T18:50:00+00:00", "BUY", "FVG_RETEST", 60.4, 1.27131, 1.27028, [1.27233, 1.27336, 1.27439], 0.001029],
        ["2024-02-21T18:55:00+00:00", "BUY", "FVG_RETEST", 60.3, 1.27112, 1.27009, [1.27215, 1.27318, 1.27421], 0.001029],
        ["2024-02-22T00:40:00+00:00", "BUY", "FVG_RETEST", 70.9, 1.26442, 1.26297, [1.26588, 1.26733, 1.27149], 0.001454],
        ["2024-02-22T04:10:00+00:00", "BUY", "FVG_RETEST", 58.1, 1.26297, 1.26179, [1.26415, 1.26534, 1.26756], 0.001183],
        ["2024-02-22T04:15:00+00:00", "BUY", "FVG_RETEST", 56.1, 1.26308, 1.26192, [1.26424, 1.26539, 1.26756], 0.001157],
        ["2024-02-22T04:20:00+00:00", "BUY", "FVG_RETEST", 58.2, 1.26264, 1.26149, [1.2638, 1.26496, 1.26756], 0.001157],
        ["2024-02-22T06:10:00+00:00", "BUY", "FVG_RETEST", 55.7, 1.25773, 1.25557, [1.2599, 1.26206, 1.26457], 0.002164],
        ["2024-02-22T06:15:00+00:00", "BUY", "FVG_RETEST", 59.1, 1.25738, 1.25557, [1.25919, 1.261, 1.26457], 0.001809],
        ["2024-02-22T06:20:00+00:00", "BUY", "FVG_RETEST", 59.1, 1.25715, 1.25557, [1.25873, 1.2603, 1.26457], 0.001576],
        ["2024-02-22T06:25:00+00:00", "BUY", "FVG_RETEST", 59.0, 1.25744, 1.25557, [1.25931, 1.26117, 1.26457], 0.001867],
        ["2024-02-22T06:30:00+00:00", "BUY", "FVG_RETEST", 57.0, 1.25693, 1.25558, [1.25828, 1.25963, 1.26097], 0.001348],
        ["2024-02-22T06:35:00+00:00", "BUY", "FVG_RETEST", 58.5, 1.2565, 1.25531, [1.25769, 1.25888, 1.26007], 0.00119],
        ["2024-02-22T06:40:00+00:00", "BUY", "FVG_RETEST", 57.0, 1.25713, 1.25558, [1.25867, 1.26021, 1.26457], 0.001542],
        ["2024-02-22T06:45:00+00:00", "BUY", "FVG_RETEST", 57.1, 1.25688, 1.25558, [1.25818, 1.25948, 1.26078], 0.0013],
        ["2024-02-22T06:50:00+00:00", "BUY", "FVG_RETEST", 60.5, 1.25569, 1.25449, [1.25688, 1.25808, 1.25927], 0.001196],
        ["2024-02-22T07:00:00+00:00", "BUY", "FVG_RETEST", 59.4, 1.25619, 1.25452, [1.25786, 1.25953, 1.2612], 0.00167],
        ["2024-02-22T07:05:00+00:00", "BUY", "FVG_RETEST", 59.4, 1.25578, 1.25452, [1.25703, 1.25828, 1.25954], 0.001254],
        ["2024-02-22T07:10:00+00:00", "BUY", "FVG_RETEST", 59.4, 1.25535, 1.2541, [1.2566, 1.25785, 1.2591], 0.00125],
        ["2024-02-22T07:30:00+00:00", "BUY", "FVG_RETEST", 57.3, 1.25529, 1.25409, [1.25649, 1.25769, 1.25889], 0.001202],
        ["2024-02-22T07:35:00+00:00", "BUY", "FVG_RETEST", 58.1, 1.25509, 1.25389, [1.25629, 1.25749, 1.25869], 0.001202],
        ["2024-02-22T07:40:00+00:00", "BUY", "FVG_RETEST", 60.1, 1.25497, 1.25377, [1.25617, 1.25737, 1.25858], 0.001202],
        ["2024-02-22T07:45:00+00:00", "BUY", "FVG_RETEST", 56.2, 1.25533, 1.25414, [1.25652, 1.2577, 1.25889], 0.001187],
        ["2024-02-22T07:50:00+00:00", "BUY", "FVG_RETEST", 60.6, 1.25459, 1.25341, [1.25578, 1.25697, 1.25815], 0.001187],
        ["2024-02-22T07:55:00+00:00", "BUY", "FVG_RETEST", 60.6, 1.2543, 1.25311, [1.25548, 1.25667, 1.25786], 0.001187],
        ["2024-02-22T08:15:00+00:00", "BUY", "OB_RETEST", 61.1, 1.25413, 1.25175, [1.25651, 1.25889, 1.26457], 0.002383],
        ["2024-02-22T08:55:00+00:00", "BUY", "OB_RETEST", 59.8, 1.25122, 1.2499, [1.25255, 1.25388, 1.25521], 0.001328],
        ["2024-02-22T09:00:00+00:00", "BUY", "OB_RETEST", 67.1, 1.25107, 1.24964, [1.25249, 1.25392, 1.25535], 0.001428],
        ["2024-02-22T09:05:00+00:00", "BUY", "OB_RETEST", 67.1, 1.25124, 1.24964, [1.25284, 1.25445, 1.25605], 0.001603],
    ],
    'gold_messages_sha256': "741d9d0f3013b3111d453f7c3f70dd811d9a40e18ecd399bfc203d2895a563a9",
    'eur_messages_sha256': "0cb62d90ffb103f329812a7d001625a5eb7bef9826ae559acb2764678dee0cb1",
    'event_messages_sha256': "27bba6b0b065d53fcc4391e71ee1b9ef34a5809eaa90bc10b850f2bb3eb7992a",
    'fixture_signal_text': "<b>[SMC/ICT]</b>\n🟡 <b>XAUUSD – BUY SIGNAL</b>  <code>#7</code>\n\n<b>Direction:</b> BUY\n<b>Entry:</b> 1999.70 – 2000.00 (ref 2000.00)\n<b>Stop Loss:</b> 1997.00  (30.0 pips)\n\n<b>Take Profit:</b>\nTP1: 2003.00  (1.0R)\nTP2: 2006.00  (2.0R)\nTP3: 2009.00  (3.0R)\n\n<b>Risk/Reward:</b> 1:2.0\n<b>Timeframe:</b> M15 / H1\n<b>Market Trend:</b> Bullish\n<b>Setup:</b> Ob Retest\n<b>Signal Score:</b> 84/100 (Strong)\n\n<b>Technical Reasons:</b>\n• H1 bullish market structure\n• M15 liquidity sweep\n\n⚠️ <b>Cautions:</b>\n• High volatility\n\n<b>Session:</b> London\n<b>Signal Status:</b> ACTIVE\n<b>Time:</b> 2024-03-04 10:00 UTC\n\n<i>Signal only - not financial advice. No result is guaranteed; the score measures confluence, not probability of success.</i>",
}
# Message hashes BEFORE the strategy label line "<b>[SMC/ICT]</b>" was added (multi-strategy release).
# The label is the only change: removing it must reproduce these exactly (test below).
PRE_LABEL = {"gold_messages_sha256": "55f3a3a2c52fe615506670086d64bc833230564fa33903534c6e7c35907c1978",
             "eur_messages_sha256": "693a43675a2c63a0185baea609092cc4c8e721573a1c450748e0bfb5936c9fb4",
             "event_messages_sha256": "e7116374aa17486dd1aafec4547a212e05ae858c85f84b9b431dba496aaa0196"}
LABEL = "<b>[SMC/ICT]</b>\n"
# ------------------------------------------------------------------------------------------------------------


def _engine_signals(cfg, spec, seed, bars):
    """Every candidate SignalEngine.evaluate produces on deterministic synthetic M5 data (all bars evaluated)."""
    cfg.analysis.gold_allowed_sessions = []
    cfg.analysis.allowed_sessions = []
    cfg.scoring.min_score = 55
    base = synthetic_ohlc(n=16000, tf=Timeframe.M5, seed=seed, start_price=2000.0 if spec.is_gold else 1.1,
                          vol=0.0006 if spec.is_gold else 0.0004)
    bt = Backtester(cfg)
    data = bt.prepare(spec.symbol, base, spec)
    engine = SignalEngine(cfg, None)
    m5 = data.frames[Timeframe.M5]
    close_ns = data.close_ns[Timeframe.M5]
    lo = int(m5.index.searchsorted(m5.index[0] + pd.Timedelta(days=50)))     # enough H4 history from here on
    hi = min(len(m5), lo + bars)
    out = []
    for i in range(lo, hi):
        now_ns = int(close_ns[i])
        now = pd.Timestamp(now_ns, unit="ns", tz="UTC").to_pydatetime()
        bid = float(m5["close"].iloc[i])
        res = engine.evaluate(MarketContext(spec.symbol, spec, now, bt._frames_at(data, now_ns), bid, bid + (0.25 if spec.is_gold else 0.00010)))
        if res.candidate is not None:
            out.append(res.candidate)
    return out


def _summary(cands, spec):
    from integrations import telegram_messages as tm
    rows, texts = [], []
    for n, c in enumerate(cands, 1):
        p = c.plan
        rows.append([c.created_at.isoformat(), c.direction.value, c.setup_type, round(c.score, 6),
                     round(p.entry, 6), round(p.stop_loss, 6), [round(x, 6) for x in p.take_profits], round(p.risk, 6)])
        texts.append(tm.signal_message(c, spec, n))
    return rows, hashlib.sha256("\n\x00".join(texts).encode("utf-8")).hexdigest()


def _event_only_texts():
    from integrations import telegram_messages as tm
    from tests.test_telegram_db import candidate
    from core.signal_tracker import record_from_candidate
    rec = record_from_candidate(candidate("XAUUSD", datetime(2024, 3, 4, 10, 0, tzinfo=timezone.utc)))
    rec.id = 7
    texts = []
    for kind, price, r in (("TP1_HIT", 2003.0, 1.0), ("TP2_HIT", 2006.0, 2.0), ("TP3_HIT", 2009.0, 3.0),
                           ("SL_HIT", 1997.0, -1.0), ("BE_HIT", 2000.0, 0.0), ("EXPIRED", 2001.5, 0.5)):
        texts.append(tm.event_message(rec, kind, price, r, 2))
    texts.append(tm.event_message(rec, "CANCELLED", 1999.2, -0.27, 2, "M15 structure invalidated"))
    return texts


def _event_texts():
    from integrations import telegram_messages as tm
    from tests.test_telegram_db import candidate
    from core.signal_tracker import record_from_candidate
    rec = record_from_candidate(candidate("XAUUSD", datetime(2024, 3, 4, 10, 0, tzinfo=timezone.utc)))
    rec.id = 7
    texts = [tm.signal_message(candidate(), GOLD, 7)]
    for kind, price, r in (("TP1_HIT", 2003.0, 1.0), ("TP2_HIT", 2006.0, 2.0), ("TP3_HIT", 2009.0, 3.0),
                           ("SL_HIT", 1997.0, -1.0), ("BE_HIT", 2000.0, 0.0), ("EXPIRED", 2001.5, 0.5)):
        texts.append(tm.event_message(rec, kind, price, r, 2))
    texts.append(tm.event_message(rec, "CANCELLED", 1999.2, -0.27, 2, "M15 structure invalidated"))
    return hashlib.sha256("\n\x00".join(texts).encode("utf-8")).hexdigest(), texts[0]


def _capture(cfg):
    import copy
    g_rows, g_hash = _summary(_engine_signals(copy.deepcopy(cfg), GOLD, 3, 864), GOLD)
    e_rows, e_hash = _summary(_engine_signals(copy.deepcopy(cfg), EUR, 5, 864), EUR)
    ev_hash, first_text = _event_texts()
    return {"gold_signals": g_rows, "gold_messages_sha256": g_hash, "eur_signals": e_rows,
            "eur_messages_sha256": e_hash, "event_messages_sha256": ev_hash, "fixture_signal_text": first_text}


def test_signal_generation_and_telegram_texts_are_unchanged(cfg):
    got = _capture(cfg)
    if os.environ.get("GOLDEN_CAPTURE") == "1":
        print("GOLDEN=" + json.dumps(got))
        pytest.skip("capture mode")
    assert EXPECTED is not None, "golden values were not captured"
    assert got["gold_signals"] and got["eur_signals"], "the golden data must produce signals"
    for key in ("gold_signals", "eur_signals", "gold_messages_sha256", "eur_messages_sha256",
                "event_messages_sha256", "fixture_signal_text"):
        assert got[key] == EXPECTED[key], key


def test_report_tool_does_not_change_signals_or_messages(cfg, tmp_path):
    """Running the offline report in the same process leaves the engine and the messages unchanged."""
    if EXPECTED is None:
        pytest.skip("golden values not captured yet")
    from tools import timemachine_report as tr
    from tests.test_timemachine_report import make_bot_folder
    root, hist = make_bot_folder(tmp_path)
    assert tr.main(["--bot", str(root), "--history-dir", str(hist), "--out", str(tmp_path / "out"),
                    "--replays", "200"]) == 0
    got = _capture(cfg)
    for key in ("gold_signals", "eur_signals", "gold_messages_sha256", "eur_messages_sha256",
                "event_messages_sha256", "fixture_signal_text"):
        assert got[key] == EXPECTED[key], key


def test_strategy_label_is_the_only_change_to_smc_messages(cfg):
    """SMC/ICT decisions are pinned above; here: without the new label line every message is byte-identical."""
    import copy
    from integrations import telegram_messages as tm

    def stripped_hash(cands, spec):
        texts = [tm.signal_message(c, spec, n) for n, c in enumerate(cands, 1)]
        assert all(t.startswith(LABEL) for t in texts)
        return hashlib.sha256("\n\x00".join(t[len(LABEL):] for t in texts).encode("utf-8")).hexdigest()

    gold = _engine_signals(copy.deepcopy(cfg), GOLD, 3, 864)
    eur = _engine_signals(copy.deepcopy(cfg), EUR, 5, 864)
    assert stripped_hash(gold, GOLD) == PRE_LABEL["gold_messages_sha256"]
    assert stripped_hash(eur, EUR) == PRE_LABEL["eur_messages_sha256"]
    from tests.test_telegram_db import candidate
    first = tm.signal_message(candidate(), GOLD, 7)
    assert first.startswith(LABEL)
    ev_hash, fixture = _event_texts()
    assert fixture == first
    rec_texts = [first[len(LABEL):]] + _event_only_texts()
    assert hashlib.sha256("\n\x00".join(rec_texts).encode("utf-8")).hexdigest() == PRE_LABEL["event_messages_sha256"]

