"""Group v1 fitted model: predicted winning unit price for one DIBBS line.

The fitted coefficients are written into this file as plain numbers (from fit_v1.py, which the app
never runs). One function, predict_price. Standard library only: no numpy, no pandas.

    log(winning unit price) = INTERCEPT
                              + b1 * log(last award unit price for the same NSN)
                              + b2 * log(quantity)
                              + b3 * approved_source_only (1 or 0)
                              + b4 * n_approved_sources
"""
import math

INTERCEPT = 0.5476528422801221
COEFFICIENTS = {
    "log_last_price": 0.9454221252243228,
    "log_quantity": -0.07210250971721437,
    "approved_source_only": -0.015536171462060395,
    "n_approved_sources": 0.0036415546365251112,
}


def predict_price(last_price, quantity, approved_source_only, n_approved_sources):
    """Predicted winning unit price in dollars. last_price and quantity must be > 0."""
    log_price = (
        INTERCEPT
        + COEFFICIENTS["log_last_price"] * math.log(last_price)
        + COEFFICIENTS["log_quantity"] * math.log(quantity)
        + COEFFICIENTS["approved_source_only"] * (1.0 if approved_source_only else 0.0)
        + COEFFICIENTS["n_approved_sources"] * float(n_approved_sources)
    )
    return math.exp(log_price)
