"""Group v1 model: predict the winning unit price of a DIBBS line, then decide bid / no bid.

Data: the team's synthetic DIBBS award history (dibbs_ml.synthetic.generate, fixed seed), so the
numbers show the pipeline works; they are not evidence about real DIBBS prices.

Model: linear regression on log prices (fitted with numpy least squares)
    log(winning unit price) = b0 + b1*log(last award unit price for the same NSN)
                              + b2*log(quantity) + b3*approved_source_only + b4*n_approved_sources
Baseline: the winning price equals the last award price for the NSN.
Split: random 70/30, seed 42. Fitted coefficients are written to ml/v1/v1_model.json (a record of the fit)
and saved as plain numbers in ml/v1/price_model.py, the file the app uses; the end of this script checks
that price_model.py reproduces the fit on every row. The decision logic is ml/v1/bid_rules.py.

Run from ml/:  python v1/fit_v1.py
"""
import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # ml/, so dibbs_ml imports
from dibbs_ml.synthetic import generate  # noqa: E402

SEED = 42
FEATURES = ["log_last_price", "log_quantity", "approved_source_only", "n_approved_sources"]
OUT = Path(__file__).with_name("v1_model.json")


def build_rows() -> pd.DataFrame:
    a = generate(end=date(2026, 11, 30)).awards.sort_values(["nsn", "award_date"]).copy()
    a["last_price"] = a.groupby("nsn")["unit_price"].shift(1)
    a = a.dropna(subset=["last_price"])
    a = a[(a.unit_price > 0) & (a.last_price > 0) & (a.quantity > 0)]
    return pd.DataFrame({
        "y": np.log(a.unit_price.values),
        "log_last_price": np.log(a.last_price.values),
        "log_quantity": np.log(a.quantity.values),
        "approved_source_only": a.approved_source_only.astype(float).values,
        "n_approved_sources": a.n_approved_sources.astype(float).values,
    })


def mape(actual_log, pred_log):
    a, p = np.exp(actual_log), np.exp(pred_log)
    return float(np.mean(np.abs(p - a) / a))


def main():
    rows = build_rows()
    rng = np.random.default_rng(SEED)
    test_mask = np.zeros(len(rows), bool)
    test_mask[rng.choice(len(rows), size=round(0.3 * len(rows)), replace=False)] = True
    tr, te = rows[~test_mask], rows[test_mask]

    X = np.column_stack([np.ones(len(tr))] + [tr[f].values for f in FEATURES])
    coef, *_ = np.linalg.lstsq(X, tr.y.values, rcond=None)
    Xte = np.column_stack([np.ones(len(te))] + [te[f].values for f in FEATURES])
    pred = Xte @ coef
    resid = tr.y.values - X @ coef
    r2_train = 1 - resid.var() / tr.y.var(ddof=0)

    print(f"rows with a previous award for the same NSN: {len(rows)} ({len(tr)} train / {len(te)} test)")
    print("coefficients:", dict(zip(["intercept"] + FEATURES, np.round(coef, 4))))
    print(f"train R2 (log price): {r2_train:.3f}")
    print(f"test MAPE: v1 {mape(te.y.values, pred):.1%} vs baseline (last award price) "
          f"{mape(te.y.values, te.log_last_price.values):.1%}")

    model = {
        "name": "Invisible Hand group v1: winning unit price",
        "features": FEATURES,
        "intercept": float(coef[0]),
        "coefficients": {f: float(c) for f, c in zip(FEATURES, coef[1:])},
        "train_rows": int(len(tr)),
        "test_rows": int(len(te)),
        "test_mape_v1": round(mape(te.y.values, pred), 4),
        "test_mape_baseline": round(mape(te.y.values, te.log_last_price.values), 4),
        "data": "team synthetic DIBBS award history (dibbs_ml.synthetic, end 2026-11-30)",
    }
    OUT.write_text(json.dumps(model, indent=2) + "\n")
    print(f"wrote {OUT}")

    # price_model.py is the packaged model the app uses: its saved numbers must reproduce this fit.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from price_model import predict_price  # noqa: E402

    fitted = np.exp(np.column_stack([np.ones(len(rows))] + [rows[f].values for f in FEATURES]) @ coef)
    packaged = np.array([
        predict_price(math.exp(r.log_last_price), math.exp(r.log_quantity), r.approved_source_only, r.n_approved_sources)
        for r in rows.itertuples()
    ])
    matches = int(np.sum(np.isclose(packaged, fitted, rtol=1e-9)))
    print(f"price_model.predict_price matches the fit on {matches} of {len(rows)} rows")


if __name__ == "__main__":
    main()
