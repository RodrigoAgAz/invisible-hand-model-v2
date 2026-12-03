"""Group v1 decision logic: turn the predicted winning price into bid / no bid.

Rule: bid 3% under the predicted winning unit price, but only if that bid is at least the
supplier's landed cost + 5%. Otherwise, no bid. Standard library only.
"""
BID_SHADE = 0.97   # bid 3% under the predicted winning price
MIN_MARGIN = 0.05  # never bid below landed cost + 5% (same floor as the team backtest)


def decide(predicted_price, landed_cost):
    """Return decision ('BID' or 'NO BID'), recommended_bid, floor and margin_per_unit."""
    bid = round(predicted_price * BID_SHADE, 2)
    floor = round(landed_cost * (1 + MIN_MARGIN), 2)
    ok = bid >= floor
    return {
        "decision": "BID" if ok else "NO BID",
        "recommended_bid": bid if ok else None,
        "floor": floor,
        "margin_per_unit": round(bid - landed_cost, 2) if ok else None,
    }


if __name__ == "__main__":
    from price_model import predict_price

    price = predict_price(1250, 10, False, 2)
    print(f"example: last award $1,250, qty 10, 2 approved sources, landed cost $1,000")
    print(f"  predicted winning unit price ${price:,.2f} -> {decide(price, 1000)}")
    print(f"  same line, landed cost $1,200 -> {decide(price, 1200)}")
