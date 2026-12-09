"""Group v2 decision logic: the bid that maximises expected profit, then BID / NO BID.

    expected profit per unit at bid b = P(win at b) x (b - landed cost)
The win chance only changes at the cell's percentiles, so the candidates are one cent under each of the 99
percentile prices (never below landed cost + 5%). NO BID if the line is approved-source-only and you cannot supply
an approved source's part, or if the best expected profit for the whole line is under EFFORT_COST (the time it
takes to prepare a quote). Standard library only.
"""
try:
    from .price_model import TABLE, price_at_percentile, win_probability  # inside the app (model/ package)
except ImportError:
    from price_model import TABLE, price_at_percentile, win_probability   # run from ml/v2 in the model repo

MIN_MARGIN = 0.05   # never bid below landed cost + 5%
EFFORT_COST = 50.0  # dollars: a line whose expected profit is below this is not worth quoting


def decide(last_price, cell_name, landed_cost, quantity, restricted=False):
    """restricted: the line is approved-source-only and you cannot supply an approved source's part.
    Returns decision ('BID' or 'NO BID'), reason, recommended_bid, p_win and expected profit (per unit and line)."""
    best = None  # (bid, p_win, expected profit per unit)
    for pct in range(1, len(TABLE[cell_name]) + 1):
        b = round(price_at_percentile(last_price, cell_name, pct) - 0.01, 2)
        if b < landed_cost * (1 + MIN_MARGIN):
            continue
        p = win_probability(b, last_price, cell_name)
        if best is None or p * (b - landed_cost) > best[2]:
            best = (b, p, p * (b - landed_cost))
    if restricted:
        reason = "approved source only: you cannot supply a listed approved source's part"
    elif best is None or best[2] * quantity < EFFORT_COST:
        reason = f"no bid at or above your cost + 5% is expected to make at least ${EFFORT_COST:.0f} on this line"
    else:
        reason = None
    ok = reason is None
    return {
        "decision": "BID" if ok else "NO BID",
        "reason": reason,
        "recommended_bid": best[0] if ok else None,
        "p_win": round(best[1], 2) if ok else None,
        "expected_profit_per_unit": round(best[2], 2) if ok else None,
        "expected_profit_line": round(best[2] * quantity, 2) if ok else None,
    }
