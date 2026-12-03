"""Balanced (3 Dec 2026): a separate paper portfolio across shares, gold and government bonds.

Research (strategy/balanced_backtest.json, made by scratchpad idx/bal_bt.py): Nifty Next 50
(total return), gold (GOLDBEES's own prices) and the Nifty 8-13 yr G-Sec index, fees and
trading charges included. Weights tried: shares 50/60/70%, gold 10/20/30%, bonds the rest
(at least 10%); rebalanced each January or whenever an asset drifts 5 points. The rule, fixed
before looking at 2019-2026: the best return per unit of worst fall over May 2014 - Dec 2018
(bonds' NSE history starts May 2014), kept only if 2019-2026 also gives more return per unit
of worst fall than Nifty Next 50 alone and a worst fall at least a third smaller.
  Chosen: 50% shares / 10% gold / 40% bonds, rebalanced each January.
  2014-18: +12.5%/yr, worst fall -9.4% (Next 50 alone +16.5%, -20.9%).
  2019-26: +11.8%/yr, worst fall -18.2% (Next 50 alone +14.2%, -36.4%; Nifty 50 +12.7%, -38.3%).

The portfolio: CAPITAL decided at the close of its first evening; each ETF bought with its
weight at the next session's official open; held. At the first open of each new year the
book is set back to the weights (sales first, then buys). Slippage 0.1% and NSE charges per
trade as the stock book; STT only on selling the equity ETF (0.001%), none on gold or gilt
ETFs; the DP charge per ETF sold. A split is carried over as in strategy/index_funds.py.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

CAPITAL = 100_000.0
# The book was set up on the evening of 3 Dec 2026: its first buy is at the open after that
# close (4 Dec), never at an open that had already happened when it was set up.
EARLIEST_START = "2026-12-03"
MIX = [
    {"asset": "Shares", "symbol": "JUNIORBEES", "weight": 0.5, "tracks": "Nifty Next 50",
     "name": "Nippon India ETF Nifty Next 50 Junior BeES", "stt": True},
    {"asset": "Gold", "symbol": "GOLDBEES", "weight": 0.1, "tracks": "Gold",
     "name": "Nippon India ETF Gold BeES", "stt": False},
    {"asset": "Government bonds", "symbol": "LTGILTBEES", "weight": 0.4, "tracks": "Nifty 8-13 yr G-Sec",
     "name": "Nippon India ETF Nifty 8-13 yr G-Sec Long Term Gilt", "stt": False},
]
BACKTEST_FILE = Path(__file__).with_name("balanced_backtest.json")


def _rates(stt: bool) -> tuple:
    from strategy.index_funds import charge_rates, ETF_STT_SELL
    buy, sell = charge_rates()
    return buy, sell if stt else sell - ETF_STT_SELL


def _costs():
    from strategy import strength as st
    return st.Costs.from_config()


def _sessions(conn, symbols, after: str) -> list:
    q = ",".join("?" * len(symbols))
    return [r[0] for r in conn.execute(
        f"SELECT DISTINCT date FROM prices WHERE symbol IN ({q}) AND date > ? AND source = 'nse' ORDER BY date",
        (*symbols, after))]


def _trade(conn, d, sym, side, qty, opn, reason, stt, slip, dp) -> float:
    """Records one fill; returns the cash it moves (+ received, - paid)."""
    buy_rate, sell_rate = _rates(stt)
    if side == "BUY":
        fill = opn * (1 + slip)
        charges = qty * fill * buy_rate
        cash = -(qty * fill + charges)
    else:
        fill = opn * (1 - slip)
        charges = qty * fill * sell_rate + dp
        cash = qty * fill - charges
    conn.execute("INSERT OR REPLACE INTO bal_fills (date, symbol, side, shares, price, fill_price, value, charges, reason) "
                 "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", (d, sym, side, qty, opn, fill, abs(cash), charges, reason))
    return cash


def update(conn, log=print) -> dict:
    """Once per evening after NSE's prices: start the book, buy at the first open, rebalance at
    the first open of each year, mark each close. Catches up on missed sessions. Commits."""
    from strategy import strength as st
    latest = conn.execute("SELECT max(date) FROM prices WHERE source = 'nse'").fetchone()[0]
    if not latest:
        return {"status": "no prices"}
    if not conn.execute("SELECT 1 FROM bal_fills LIMIT 1").fetchone():
        conn.execute("UPDATE bal_book SET started_on = ? WHERE started_on < ?", (EARLIEST_START, EARLIEST_START))
    book = conn.execute("SELECT capital, started_on, mix FROM bal_book WHERE id = 1").fetchone()
    if not book:
        latest = max(latest, EARLIEST_START)
        conn.execute("INSERT INTO bal_book (id, capital, started_on, mix) VALUES (1, ?, ?, ?)",
                     (CAPITAL, latest, json.dumps(MIX)))
        conn.commit()
        log(f"balanced: started {latest}, buying {', '.join(m['symbol'] for m in MIX)} at the next open")
        return {"status": "started", "on": latest}
    capital, started, mix = book[0], book[1], json.loads(book[2])
    syms = [m["symbol"] for m in mix]
    weight = {m["symbol"]: m["weight"] for m in mix}
    stt = {m["symbol"]: m.get("stt", False) for m in mix}
    c = _costs()
    last = conn.execute("SELECT date, cash FROM bal_values ORDER BY date DESC LIMIT 1").fetchone()
    after, cash = (last[0], last[1]) if last else (started, capital)
    shares = {s: 0.0 for s in syms}
    close = {}
    for s, q, cl in conn.execute("SELECT symbol, shares, close FROM bal_positions"):
        shares[s], close[s] = q, cl
    for s in syms:                                   # the last close known for marking and split checks
        if s not in close or close[s] is None:
            row = conn.execute("SELECT close FROM prices WHERE symbol = ? AND date <= ? ORDER BY date DESC LIMIT 1",
                               (s, after)).fetchone()
            close[s] = row[0] if row else None
    bought = {r[0] for r in conn.execute("SELECT DISTINCT symbol FROM bal_fills WHERE reason = 'start'")}
    prev_day = date.fromisoformat(after)
    done = 0
    for d in _sessions(conn, syms, after):
        today = {s: (o, cl) for s, o, cl in conn.execute(
            f"SELECT symbol, open, close FROM prices WHERE date = ? AND source = 'nse' AND symbol IN "
            f"({','.join('?' * len(syms))})", (d, *syms))}
        for s in syms:                               # splits of an ETF held
            if s in today and today[s][1] and shares[s] > 0 and close.get(s):
                ratio = today[s][1] / close[s]
                if not (st.JUMP_LOW < ratio < st.JUMP_HIGH):
                    shares[s] /= ratio
                    log(f"balanced: {s} close moved x{ratio:.3f} on {d}: shares adjusted")
        opens = {s: today[s][0] for s in syms if s in today and today[s][0] and today[s][0] > 0}
        # the first buy: each ETF with its weight of the starting capital, at its first open
        for s in syms:
            if s not in bought and s in opens:
                budget = min(cash, capital * weight[s])
                buy_rate, _ = _rates(stt[s])
                qty = budget / (opens[s] * (1 + c.slippage) * (1 + buy_rate))
                cash += _trade(conn, d, s, "BUY", qty, opens[s], "start", stt[s], c.slippage, c.dp_per_sell)
                shares[s] += qty
                bought.add(s)
                log(f"balanced: bought {qty:.2f} {s} at the open of {d} ({opens[s]:.2f})")
        # each new year: back to the weights at the first open (only when every ETF has an open)
        dd = date.fromisoformat(d)
        if dd.year > prev_day.year and len(bought) == len(syms) and all(s in opens for s in syms):
            total = cash + sum(shares[s] * opens[s] for s in syms)
            traded = 0
            target = {s: total * weight[s] / opens[s] for s in syms}
            for s in syms:                           # sales first
                if shares[s] - target[s] > 1e-9 and (shares[s] - target[s]) * opens[s] > 0.005 * total:
                    q = shares[s] - target[s]
                    cash += _trade(conn, d, s, "SELL", q, opens[s], "rebalance", stt[s], c.slippage, c.dp_per_sell)
                    shares[s] -= q
                    traded += 1
            for s in syms:
                if target[s] - shares[s] > 1e-9 and (target[s] - shares[s]) * opens[s] > 0.005 * total:
                    buy_rate, _ = _rates(stt[s])
                    q = min(target[s] - shares[s], cash / (opens[s] * (1 + c.slippage) * (1 + buy_rate)))
                    if q > 0:
                        cash += _trade(conn, d, s, "BUY", q, opens[s], "rebalance", stt[s], c.slippage, c.dp_per_sell)
                        shares[s] += q
                        traded += 1
            log(f"balanced: rebalanced at the open of {d}" if traded else f"balanced: {d}: weights within 0.5%, no trade")
        for s in syms:
            if s in today and today[s][1]:
                close[s] = today[s][1]
        parts = {s: shares[s] * close[s] if close.get(s) else 0.0 for s in syms}
        nifty = conn.execute("SELECT close FROM index_prices WHERE index_key = 'NIFTY 50' AND date = ?", (d,)).fetchone()
        real = conn.execute("SELECT value FROM paper_values WHERE date = ?", (d,)).fetchone()
        conn.execute("INSERT OR REPLACE INTO bal_values (date, value, cash, parts, nifty, real) VALUES (?, ?, ?, ?, ?, ?)",
                     (d, cash + sum(parts.values()), cash, json.dumps(parts), nifty[0] if nifty else None,
                      real[0] if real else None))
        prev_day = dd
        done += 1
    conn.execute("DELETE FROM bal_positions")
    conn.executemany("INSERT INTO bal_positions (symbol, shares, close) VALUES (?, ?, ?)",
                     [(s, shares[s], close.get(s)) for s in syms if shares[s] > 0])
    conn.commit()
    return {"status": "ok", "sessions": done, "for": latest}


def view(conn, today: date) -> dict:
    """The Balanced page."""
    from core import market_calendar as cal
    bt = json.loads(BACKTEST_FILE.read_text(encoding="utf-8")) if BACKTEST_FILE.exists() else None
    out = {"mix": MIX, "capital": CAPITAL, "backtest": bt, "book": None}
    book = conn.execute("SELECT capital, started_on, mix FROM bal_book WHERE id = 1").fetchone()
    if not book:
        return out
    capital, started, mix = book[0], book[1], json.loads(book[2])
    out["mix"] = mix
    next_year = date(today.year + 1, 1, 1)
    out["book"] = {"capital": capital, "started_on": started,
                   "buy_on": cal.next_trading_day(date.fromisoformat(started)),
                   "next_rebalance": next_year if cal.is_trading_day(next_year) else cal.next_trading_day(next_year)}
    out["fills"] = [dict(zip(("date", "symbol", "side", "shares", "price", "fill_price", "value", "charges", "reason"), r))
                    for r in conn.execute("SELECT date, symbol, side, shares, price, fill_price, value, charges, reason "
                                          "FROM bal_fills ORDER BY date, side DESC, symbol")]
    vals = [dict(zip(("date", "value", "cash", "parts", "nifty", "real"), r))
            for r in conn.execute("SELECT date, value, cash, parts, nifty, real FROM bal_values ORDER BY date")]
    base_nifty = conn.execute("SELECT close FROM index_prices WHERE index_key = 'NIFTY 50' AND date = ?",
                              (started,)).fetchone()
    base_real = conn.execute("SELECT value FROM paper_values WHERE date = ?", (started,)).fetchone()
    for v in vals:
        v["parts"] = json.loads(v["parts"])
        v["bal_idx"] = v["value"] / capital * 100
        v["nifty_idx"] = v["nifty"] / base_nifty[0] * 100 if v["nifty"] and base_nifty else None
        v["real_idx"] = v["real"] / base_real[0] * 100 if v["real"] and base_real else None
    out["series"] = vals
    last = vals[-1] if vals else None
    out["last"] = last
    if last:
        out["return_pct"] = (last["value"] / capital - 1) * 100
        out["nifty_pct"] = last["nifty_idx"] - 100 if last["nifty_idx"] else None
        out["real_pct"] = last["real_idx"] - 100 if last["real_idx"] else None
        worst, peak = 0.0, 0.0
        for v in vals:
            peak = max(peak, v["value"])
            worst = min(worst, v["value"] / peak - 1)
        out["worst_fall"] = worst * 100
        pos = {s: (q, cl) for s, q, cl in conn.execute("SELECT symbol, shares, close FROM bal_positions")}
        paid = {}
        for f in out["fills"]:
            paid[f["symbol"]] = paid.get(f["symbol"], 0.0) + (f["value"] if f["side"] == "BUY" else -f["value"])
        out["holdings"] = [{**m, "shares": pos.get(m["symbol"], (0, None))[0], "close": pos.get(m["symbol"], (0, None))[1],
                            "value": last["parts"].get(m["symbol"], 0.0),
                            "now_weight": last["parts"].get(m["symbol"], 0.0) / last["value"] * 100 if last["value"] else None,
                            "paid": paid.get(m["symbol"])} for m in mix]
    return out
