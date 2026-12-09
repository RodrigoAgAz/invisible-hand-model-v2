"""Group v2 decision logic: the bid that maximises expected profit, then BID / NO BID.

    expected profit per unit at bid b = P(win at b) x (b - landed cost)
Search b on a 200-point grid from landed cost x 1.05 up to 2 x the predicted price. BID if the best expected
profit is positive, otherwise NO BID. Standard library only.
"""
import math

try:
    from .price_model import win_probability  # inside the app, where model/ is imported as a package
except ImportError:
    from price_model import win_probability   # run from ml/v2 in the model repo

MIN_MARGIN = 0.05  # never bid below landed cost + 5%
GRID_POINTS = 200


def decide(predicted_log_price, landed_cost):
    """Return decision ('BID' or 'NO BID'), recommended_bid, p_win and expected_profit_per_unit."""
    lo, hi = landed_cost * (1 + MIN_MARGIN), 2 * math.exp(predicted_log_price)
    best_bid, best_p, best_ep = None, None, 0.0
    if lo < hi:
        for i in range(GRID_POINTS):
            b = lo + (hi - lo) * i / (GRID_POINTS - 1)
            p = win_probability(b, predicted_log_price)
            if p * (b - landed_cost) > best_ep:
                best_bid, best_p, best_ep = b, p, p * (b - landed_cost)
    ok = best_bid is not None
    return {
        "decision": "BID" if ok else "NO BID",
        "recommended_bid": round(best_bid, 2) if ok else None,
        "p_win": round(best_p, 4) if ok else None,
        "expected_profit_per_unit": round(best_ep, 2) if ok else None,
    }


if __name__ == "__main__":
    from datetime import date

    from price_model import adjusted_last_price, predict_log_price

    adj = adjusted_last_price(1250, "2530", date(2025, 3, 1), date(2026, 12, 1))
    pred = predict_log_price(adj, 10, False, 2)
    print(f"example: last award $1,250 in Mar 2025, qty 10, 2 approved sources -> predicted ${math.exp(pred):,.2f}")
    print(f"  landed cost $1,000 -> {decide(pred, 1000)}")
    print(f"  landed cost $1,900 -> {decide(pred, 1900)}")
