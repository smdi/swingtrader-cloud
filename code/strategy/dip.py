"""Dip experiment (31 Dec 2026): a separate paper portfolio that buys stocks after a sharp fall
below their 25-day average and sells on the way back. An experiment, not a proven method.

The rules (the same as the test in strategy/dip_backtest.json, which tried 12 settings on
Aug 2024 - Dec 2026 prices; every setting lost money, the least bad one is used here):
  * Signal, at a session's close: the close is at least THR (10%) below its 25-day average.
  * Entry: at the next session's official open, if fewer than MAXPOS (10) positions are held.
    Size: RISK (1%) of the portfolio lost if the stop hits, capped at MAXW (20%) of it.
  * Exit, checked at a session's close, sold at the next open: the close is at or below the
    stop (5% under the entry), or back at or above the 25-day average, or HOLD (10) sessions held.
  * Charges and slippage as the stock book (strategy.strength.Costs.from_config). The test used
    slippage only (0.1% a side, no brokerage or STT), so the live book does a little worse.

Caveats, stated on the page: the test covers about 2.3 years, a single market phase; the
settings were picked from that same test (in-sample); the book trades every listed stock
with enough history, including illiquid ones; it is paper money only.

The book is replayed from its start on every evening update, so the result never depends on
how often the update ran. It touches only the dip_* tables and reads prices and NIFTY 50.
"""
from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CAPITAL = 100_000.0
THR = -0.10          # signal: close this far below the average (or further)
STOP = 0.05          # stop-loss under the entry price
HOLD = 10            # sessions, then sell
RISK = 0.01          # of the portfolio, lost if the stop hits
MAXPOS = 10
MAXW = 0.20          # largest single position, of the portfolio
MA_DAYS = 25
WARMUP_DAYS = 60     # calendar days of prices before the start, for the average
BACKTEST_FILE = Path(__file__).with_name("dip_backtest.json")


def _latest(conn):
    row = conn.execute("SELECT max(date) FROM prices WHERE source = 'nse'").fetchone()
    return date.fromisoformat(row[0]) if row and row[0] else None


def replay(conn, started: date, capital: float, costs) -> dict:
    """Runs the book from its first session on or after ``started`` to the latest price.
    Returns fills, one value per session, and the positions held at the end."""
    from pipeline.panel import load
    end = _latest(conn)
    P = load(conn, started - timedelta(days=WARMUP_DAYS), end, light=True)
    sess = P.sessions
    s0 = next((i for i, d in enumerate(sess) if d >= started), None)
    if s0 is None:
        return {"fills": [], "values": [], "positions": []}
    O, C = P.open, P.close
    ma = pd.DataFrame(C).rolling(MA_DAYS, min_periods=MA_DAYS).mean().values
    dev = C / ma - 1.0
    buy_rate, sell_rate, dp, slip = costs.buy_rate, costs.sell_rate, costs.dp_per_sell, costs.slippage
    cash = float(capital)
    pos = {}                       # stock index -> dict
    pending = []                   # stock indexes with a signal at the previous close
    fills, values = [], []

    for t in range(s0, len(sess)):
        d = sess[t].isoformat()
        # 1. entries at today's open, for yesterday's signals
        for s in pending:
            if s in pos or len(pos) >= MAXPOS or not (O[t, s] > 0):
                continue
            fill = O[t, s] * (1 + slip)
            mark = cash + sum(p["shares"] * (C[t - 1, k] if C[t - 1, k] > 0 else p["entry"]) for k, p in pos.items())
            stop_dist = fill * STOP
            shares = math.floor(min(mark * RISK / stop_dist, mark * MAXW / fill))
            value = shares * fill
            charges = value * buy_rate
            if shares <= 0 or value + charges > cash:
                continue
            cash -= value + charges
            pos[s] = {"shares": float(shares), "entry": fill, "stop": fill * (1 - STOP), "t0": t,
                      "opened_on": d, "exit_on": None, "exit_reason": None}
            fills.append({"date": d, "symbol": P.symbols[s], "side": "BUY", "shares": float(shares),
                          "price": float(O[t, s]), "fill_price": float(fill), "value": float(value),
                          "charges": float(charges), "reason": "signal"})
        pending = []
        # 2. exits: check at today's close, sell at the next open
        for s, p in pos.items():
            c = C[t, s]
            if p["exit_on"] is not None or not (c > 0):
                continue
            reason = None
            if c <= p["stop"]:
                reason = "stop"
            elif not math.isnan(ma[t, s]) and c >= ma[t, s]:
                reason = "back at average"
            elif t - p["t0"] >= HOLD:
                reason = "time limit"
            if reason:
                p["exit_on"] = t + 1
                p["exit_reason"] = reason
        # 3. sell at today's open whatever was due
        for s in list(pos):
            p = pos[s]
            if p["exit_on"] != t:
                continue
            if not (O[t, s] > 0):
                p["exit_on"] = t + 1          # no trade today: try the next session
                continue
            px = O[t, s] * (1 - slip)
            value = p["shares"] * px
            charges = value * sell_rate + dp
            cash += value - charges
            fills.append({"date": d, "symbol": P.symbols[s], "side": "SELL", "shares": p["shares"],
                          "price": float(O[t, s]), "fill_price": float(px), "value": float(value),
                          "charges": float(charges), "reason": p["exit_reason"]})
            del pos[s]
        # 4. signals at today's close: buy at tomorrow's open
        cand = np.where((dev[t] <= THR) & (C[t] > 0))[0]
        pending = [int(s) for s in cand if int(s) not in pos]
        # 5. value of the book at today's close
        held = sum(p["shares"] * (C[t, s] if C[t, s] > 0 else p["entry"]) for s, p in pos.items())
        values.append({"date": d, "value": float(cash + held), "cash": float(cash), "held": len(pos),
                       "nifty": float(P.index_close[t]) if np.isfinite(P.index_close[t]) else None})

    positions = [{"symbol": P.symbols[s], "shares": p["shares"], "entry": p["entry"], "stop": p["stop"],
                  "opened_on": p["opened_on"], "close": float(C[len(sess) - 1, s]) if C[len(sess) - 1, s] > 0 else None}
                 for s, p in pos.items()]
    return {"fills": fills, "values": values, "positions": positions}


def update(conn, log=print) -> dict:
    """Once per evening: start the book if needed, then replay it to the latest session and
    store the result. Commits."""
    latest = _latest(conn)
    if latest is None:
        return {"status": "no prices"}
    book = conn.execute("SELECT capital, started_on FROM dip_book WHERE id = 1").fetchone()
    if not book:
        conn.execute("INSERT INTO dip_book (id, capital, started_on) VALUES (1, ?, ?)", (CAPITAL, latest.isoformat()))
        conn.commit()
        log(f"dip experiment: started {latest.isoformat()}")
        return {"status": "started", "on": latest.isoformat()}
    capital, started = book[0], date.fromisoformat(book[1])
    from strategy import strength as st
    res = replay(conn, started, capital, st.Costs.from_config())
    for table in ("dip_fills", "dip_values", "dip_positions"):
        conn.execute(f"DELETE FROM {table}")
    conn.executemany(
        "INSERT INTO dip_fills (date, symbol, side, shares, price, fill_price, value, charges, reason) "
        "VALUES (:date, :symbol, :side, :shares, :price, :fill_price, :value, :charges, :reason)", res["fills"])
    conn.executemany(
        "INSERT INTO dip_values (date, value, cash, held, nifty) VALUES (:date, :value, :cash, :held, :nifty)",
        res["values"])
    conn.executemany(
        "INSERT INTO dip_positions (symbol, shares, entry, stop, opened_on, close) "
        "VALUES (:symbol, :shares, :entry, :stop, :opened_on, :close)", res["positions"])
    conn.commit()
    n_buy = sum(1 for f in res["fills"] if f["side"] == "BUY")
    log(f"dip experiment: {len(res['values'])} sessions, {n_buy} buys, {len(res['positions'])} held")
    return {"status": "ok", "sessions": len(res["values"]), "for": latest.isoformat()}


def view(conn, today: date) -> dict:
    """The Dip experiment page."""
    backtest = json.loads(BACKTEST_FILE.read_text(encoding="utf-8")) if BACKTEST_FILE.exists() else None
    settings = {"threshold_pct": THR * 100, "stop_pct": STOP * 100, "hold_sessions": HOLD,
                "risk_pct": RISK * 100, "max_positions": MAXPOS, "max_weight_pct": MAXW * 100,
                "average_days": MA_DAYS}
    out = {"capital": CAPITAL, "settings": settings, "backtest": backtest, "book": None}
    book = conn.execute("SELECT capital, started_on FROM dip_book WHERE id = 1").fetchone()
    if not book:
        return out
    capital, started = book
    out["book"] = {"capital": capital, "started_on": started}
    fills = [dict(zip(("date", "symbol", "side", "shares", "price", "fill_price", "value", "charges", "reason"), r))
             for r in conn.execute("SELECT date, symbol, side, shares, price, fill_price, value, charges, reason "
                                   "FROM dip_fills ORDER BY date, side, symbol")]
    out["fills"] = fills
    vals = [dict(zip(("date", "value", "cash", "held", "nifty"), r))
            for r in conn.execute("SELECT date, value, cash, held, nifty FROM dip_values ORDER BY date")]
    base = next((v["nifty"] for v in vals if v["nifty"]), None)
    for v in vals:
        v["book_idx"] = v["value"] / capital * 100
        v["nifty_idx"] = v["nifty"] / base * 100 if v["nifty"] and base else None
    out["series"] = vals
    last = vals[-1] if vals else None
    out["last"] = last
    if last:
        out["return_pct"] = (last["value"] / capital - 1) * 100
        out["nifty_pct"] = last["nifty_idx"] - 100 if last["nifty_idx"] else None
        peak = 0.0
        worst = 0.0
        for v in vals:
            peak = max(peak, v["value"])
            worst = min(worst, v["value"] / peak - 1)
        out["worst_fall"] = worst * 100
    # closed trades: pair each sell with the buy of the same stock
    open_buys, closed = {}, []
    for f in fills:
        if f["side"] == "BUY":
            open_buys[f["symbol"]] = f
        elif f["symbol"] in open_buys:
            b = open_buys.pop(f["symbol"])
            pnl = f["value"] - b["value"] - b["charges"] - f["charges"]
            closed.append({"symbol": f["symbol"], "bought": b["date"], "sold": f["date"], "pnl": pnl,
                           "reason": f["reason"]})
    out["closed"] = closed
    out["win_rate"] = (sum(1 for c in closed if c["pnl"] > 0) / len(closed) * 100) if closed else None
    out["positions"] = [dict(zip(("symbol", "shares", "entry", "stop", "opened_on", "close"), r))
                        for r in conn.execute("SELECT symbol, shares, entry, stop, opened_on, close FROM dip_positions "
                                              "ORDER BY opened_on, symbol")]
    return out
