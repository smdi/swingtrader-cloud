"""Index funds (3 Dec 2026): a separate paper portfolio that buys one index ETF and holds it.

Which fund: research on NSE's daily index files, 2012-2026 (strategy/index_funds_backtest.json,
made by scratchpad idx/index_bt.py): every index with an ETF, as total return (the dividend
yield in NSE's file added daily) less a yearly fee, bought and held. The rule, fixed before
looking at 2019-2026: pick the index with the best return per unit of worst fall over
Jun 2012 - Dec 2018 among those with that whole history, and keep it only if it also beats
Nifty 50 on both return and worst fall over 2019-2026.
  Nifty Next 50 won: 2012-18 +19.4%/yr, worst fall -20.9% (Nifty 50 +14.4%, -21.5%);
  2019-26 +14.2%/yr, -36.4% (Nifty 50 +12.7%, -38.3%).
Its ETF JUNIORBEES (Nippon India) followed the index within about 1%/yr (its own price
history, 2012-2026).

The portfolio: CAPITAL decided at the close of its first evening, all of it bought at the
next session's official open (slippage and charges as the stock book, except an equity
ETF pays STT only on the sale, 0.001%), then held. A split of the ETF is carried over
(the close jumping outside strength.JUMP_LOW..JUMP_HIGH in a day). Never touches the
stock portfolio or the experiments.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

CAPITAL = 100_000.0
# The book was set up on the evening of 3 Dec 2026: its first buy is at the open after that
# close (4 Dec), never at an open that had already happened when it was set up.
EARLIEST_START = "2026-12-03"
FUND = {
    "index": "Nifty Next 50",
    "symbol": "JUNIORBEES",
    "name": "Nippon India ETF Nifty Next 50 Junior BeES",
    "why": "Best return per unit of worst fall in 2012-18 among indices with ETFs, and it beat "
           "Nifty 50 on both return and worst fall in 2019-26.",
}
ETF_STT_SELL = 0.00001           # 0.001% of the sale; nothing on the buy
STT_DELIVERY = 0.001             # what core.charges adds for shares, removed for the ETF
LTCG_RATE, STCG_RATE, LTCG_FREE = 0.125, 0.20, 125_000.0
BACKTEST_FILE = Path(__file__).with_name("index_funds_backtest.json")


def charge_rates() -> tuple:
    """(buy, sell) charges as fractions of the traded value, for an equity ETF."""
    from core.charges import buy_charge_rate, sell_charge_rate
    return buy_charge_rate() - STT_DELIVERY, sell_charge_rate() - STT_DELIVERY + ETF_STT_SELL


def _costs():
    from strategy import strength as st
    return st.Costs.from_config()


def update(conn, log=print) -> dict:
    """Once per evening, after NSE's prices: start the book, buy at the first open, mark each
    session's close. Catches up on missed sessions. Commits."""
    from strategy import strength as st
    latest = conn.execute("SELECT max(date) FROM prices WHERE source = 'nse'").fetchone()[0]
    if not latest:
        return {"status": "no prices"}
    if not conn.execute("SELECT 1 FROM idx_fills LIMIT 1").fetchone():
        conn.execute("UPDATE idx_book SET started_on = ? WHERE started_on < ?", (EARLIEST_START, EARLIEST_START))
    book = conn.execute("SELECT capital, started_on, fund FROM idx_book WHERE id = 1").fetchone()
    if not book:
        latest = max(latest, EARLIEST_START)
        conn.execute("INSERT INTO idx_book (id, capital, started_on, fund) VALUES (1, ?, ?, ?)",
                     (CAPITAL, latest, json.dumps(FUND)))
        conn.commit()
        log(f"index funds: started {latest}, buying {FUND['symbol']} at the next open")
        return {"status": "started", "on": latest}
    capital, started, fund = book[0], book[1], json.loads(book[2])
    sym = fund["symbol"]
    last = conn.execute("SELECT date, cash, shares, close FROM idx_values ORDER BY date DESC LIMIT 1").fetchone()
    if last:
        after, cash, shares, prev_close = last
    else:
        after, cash, shares = started, capital, 0.0
        row = conn.execute("SELECT close FROM prices WHERE symbol = ? AND date <= ? ORDER BY date DESC LIMIT 1",
                           (sym, started)).fetchone()
        prev_close = row[0] if row else None
    filled = conn.execute("SELECT 1 FROM idx_fills WHERE side = 'BUY' LIMIT 1").fetchone() is not None
    buy_rate, _ = charge_rates()
    slip = _costs().slippage
    done = 0
    for d, opn, close in conn.execute(
            "SELECT date, open, close FROM prices WHERE symbol = ? AND date > ? AND source = 'nse' "
            "AND close IS NOT NULL ORDER BY date", (sym, after)).fetchall():
        if shares > 0 and prev_close:
            ratio = close / prev_close
            if not (st.JUMP_LOW < ratio < st.JUMP_HIGH):          # a split or consolidation of the ETF
                shares /= ratio
                log(f"index funds: {sym} close moved x{ratio:.3f} on {d}: shares adjusted")
        if not filled and opn and opn > 0:
            fill = opn * (1 + slip)
            qty = cash / (fill * (1 + buy_rate))
            charges = qty * fill * buy_rate
            conn.execute("INSERT INTO idx_fills (date, symbol, side, shares, price, fill_price, value, charges) "
                         "VALUES (?, ?, 'BUY', ?, ?, ?, ?, ?)", (d, sym, qty, opn, fill, cash, charges))
            shares, cash, filled = qty, 0.0, True
            log(f"index funds: bought {qty:.2f} {sym} at the open of {d} ({opn:.2f})")
        nifty = conn.execute("SELECT close FROM index_prices WHERE index_key = 'NIFTY 50' AND date = ?", (d,)).fetchone()
        real = conn.execute("SELECT value FROM paper_values WHERE date = ?", (d,)).fetchone()
        conn.execute("INSERT OR REPLACE INTO idx_values (date, value, cash, shares, close, nifty, real) "
                     "VALUES (?, ?, ?, ?, ?, ?, ?)",
                     (d, cash + shares * close, cash, shares, close, nifty[0] if nifty else None,
                      real[0] if real else None))
        prev_close = close
        done += 1
    conn.commit()
    return {"status": "ok", "sessions": done, "for": latest}


def after_tax(cost: float, value_net: float, bought_on: str | None, today: date) -> dict:
    """What selling everything at ``value_net`` (after sale charges) would leave after tax:
    over a year held, 12.5% on the gain above Rs 1.25 lakh (the yearly allowance, assumed
    unused elsewhere); otherwise 20%. Losses: no tax."""
    gain = value_net - cost
    held = (today - date.fromisoformat(bought_on)).days if bought_on else 0
    long_term = held > 365
    tax = 0.0 if gain <= 0 else (max(0.0, gain - LTCG_FREE) * LTCG_RATE if long_term else gain * STCG_RATE)
    return {"gain": gain, "tax": tax, "after_tax": value_net - tax, "long_term": long_term, "days_held": held,
            "long_term_from": None if not bought_on else date.fromordinal(date.fromisoformat(bought_on).toordinal() + 366).isoformat()}


def view(conn, today: date) -> dict:
    """The Index funds page."""
    from core import market_calendar as cal
    backtest = json.loads(BACKTEST_FILE.read_text(encoding="utf-8")) if BACKTEST_FILE.exists() else None
    out = {"fund": FUND, "capital": CAPITAL, "backtest": backtest, "book": None}
    book = conn.execute("SELECT capital, started_on, fund FROM idx_book WHERE id = 1").fetchone()
    if not book:
        return out
    capital, started, fund = book[0], book[1], json.loads(book[2])
    out["fund"] = fund
    out["book"] = {"capital": capital, "started_on": started, "buy_on": cal.next_trading_day(date.fromisoformat(started))}
    fills = [dict(zip(("date", "symbol", "side", "shares", "price", "fill_price", "value", "charges"), r))
             for r in conn.execute("SELECT date, symbol, side, shares, price, fill_price, value, charges "
                                   "FROM idx_fills ORDER BY date")]
    out["fills"] = fills
    vals = [dict(zip(("date", "value", "cash", "shares", "close", "nifty", "real"), r))
            for r in conn.execute("SELECT date, value, cash, shares, close, nifty, real FROM idx_values ORDER BY date")]
    base_nifty = conn.execute("SELECT close FROM index_prices WHERE index_key = 'NIFTY 50' AND date = ?",
                              (started,)).fetchone()
    base_real = conn.execute("SELECT value FROM paper_values WHERE date = ?", (started,)).fetchone()
    for v in vals:                                   # each line = 100 at the start day's close
        v["fund_idx"] = v["value"] / capital * 100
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
    buy = next((f for f in fills if f["side"] == "BUY"), None)
    if buy and last:
        _, sell_rate = charge_rates()
        slip = _costs().slippage
        gross = last["shares"] * last["close"] * (1 - slip)
        net = gross * (1 - sell_rate) - _costs().dp_per_sell
        out["position"] = {"symbol": fund["symbol"], "shares": last["shares"], "bought_on": buy["date"],
                           "buy_price": buy["fill_price"] * buy["shares"] / last["shares"],
                           "cost": buy["value"], "close": last["close"], "value": last["shares"] * last["close"],
                           "gain_pct": (last["shares"] * last["close"] / buy["value"] - 1) * 100}
        out["tax"] = after_tax(buy["value"], net, buy["date"], today)
    return out
