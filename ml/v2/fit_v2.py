"""Group v2 model on real DIBBS awards: one regression, one spread, one bid rule.

  1. Price model (least squares on log prices):
       log(winning unit price) = b0 + b1*log(last price) + b2*log(quantity) + b3*approved_source_only
                                 + b4*n_approved_sources + [terms kept by step B1]
     Candidate terms: inflation-adjusted last price (replaces the raw last price), log(days since last award),
     log(1 + number of prior awards), one adjustment per weapon supply class (2530, 1005, 1010, 1055, 5855).
  2. Spread: sigma = standard deviation of the log-price errors on the validation months.
  3. P(win at bid b) = P(winning price > b) = 1 - Phi((ln b - predicted log price) / sigma).
  4. Recommended bid = the b that maximises P(win) * (b - landed cost), on a grid from cost*1.05 to 2x the prediction.

Split by award date (never random): test = last 3 months, validation = the 2 months before, train = the rest.
Terms are chosen on validation only; test is scored once. Rows come from build_rows.py (strictly-prior features).

Run from ml/:  python v2/fit_v2.py   (needs ml/v2/data/awards.csv from export_awards.py)
"""
import importlib.util
import json
import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
from bid_rules import decide as v2_decide  # noqa: E402  (the packaged v2 files the app uses)
from build_rows import DATA, WEAPON_FSCS, build_rows  # noqa: E402
import price_model  # noqa: E402
from price_model import adjusted_last_price, predict_log_price  # noqa: E402

_spec = importlib.util.spec_from_file_location("v1_bid_rules", HERE.parent / "v1" / "bid_rules.py")
v1_rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1_rules)  # ml/v1/bid_rules.py, unchanged (same file name as v2's, so loaded by path)

OUT = HERE / "v2_model.json"
V1 = json.loads((HERE.parent / "v1" / "v1_model.json").read_text())
MIN_GAIN = 0.002  # keep a term only if it lowers validation median abs % error by >= 0.2 points
BASE = ["log_last_price", "log_quantity", "approved_source_only", "n_approved_sources"]
CANDIDATES = {  # name -> columns it adds (the inflation term swaps the raw last price for the adjusted one)
    "inflation-adjusted last price": ["log_last_price_adj"],
    "days since last award": ["log_days_since_last"],
    "prior-award count": ["log1p_n_prior"],
    "supply-class adjustments": [f"fsc_{f}" for f in WEAPON_FSCS],
}
Z = {0.5: 0.6745, 0.8: 1.2816, 0.9: 1.6449}  # two-sided normal interval half-widths
TIERS = {"1": (1, 1), "2-4": (2, 4), "5+": (5, 10**9)}


def features(r: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame({
        "y": np.log(r.unit_price), "log_last_price": np.log(r.last_price),
        "log_last_price_adj": np.log(r.last_price_adj), "log_quantity": np.log(r.quantity),
        "approved_source_only": r.approved_source_only, "n_approved_sources": r.n_approved_sources,
        "log_days_since_last": np.log(r.days_since_last), "log1p_n_prior": np.log1p(r.n_prior),
    })
    for c in WEAPON_FSCS:
        f[f"fsc_{c}"] = (r.fsc == c).astype(float)
    return f


def fit(f, cols):
    X = np.column_stack([np.ones(len(f))] + [f[c] for c in cols])
    return np.linalg.lstsq(X, f.y.to_numpy(), rcond=None)[0]


def predict(f, cols, coef):
    return np.column_stack([np.ones(len(f))] + [f[c] for c in cols]) @ coef


def mdape(y, p):
    return float(np.median(np.abs(np.exp(p) - np.exp(y)) / np.exp(y)))


def mape(y, p):
    return float(np.mean(np.abs(np.exp(p) - np.exp(y)) / np.exp(y)))


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def tier_of(n_prior):
    return next(k for k, (lo, hi) in TIERS.items() if lo <= n_prior <= hi)


def coverage(y, p, s):
    return {lvl: float(np.mean(np.abs(y - p) <= z * s)) for lvl, z in Z.items()}


def table(rows, title):
    print(f"\n{title}")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    rows = build_rows(pd.read_csv(DATA, dtype={"nsn": str, "fsc": str}))
    f = features(rows)
    end = rows.award_date.max()
    t_test, t_val = end - pd.DateOffset(months=3), end - pd.DateOffset(months=5)
    tr, va, te = rows.award_date <= t_val, (rows.award_date > t_val) & (rows.award_date <= t_test), rows.award_date > t_test
    split = {k: {"from": str(rows.award_date[m].min().date()), "to": str(rows.award_date[m].max().date()),
                 "rows": int(m.sum())} for k, m in (("train", tr), ("validation", va), ("test", te))}
    table([{"split": k, **v} for k, v in split.items()], "Split by award date")

    # B1. Forward selection on validation only.
    cols, sel = list(BASE), []
    cur = mdape(f.y[va], predict(f[va], cols, fit(f[tr], cols)))
    for name, add in CANDIDATES.items():
        trial = [c for c in cols if not (name.startswith("inflation") and c == "log_last_price")] + add
        new = mdape(f.y[va], predict(f[va], trial, fit(f[tr], trial)))
        keep = cur - new >= MIN_GAIN
        sel.append({"term": name, "val error without": f"{cur:.2%}", "val error with": f"{new:.2%}",
                    "kept": "yes" if keep else "no"})
        if keep:
            cols, cur = trial, new
    table(sel, "B1. Feature selection (validation median absolute % error)")

    # B2. One sigma from validation residuals of the train-only fit (the per-tier sigmas are recorded only).
    coef_tr = fit(f[tr], cols)
    res_va = f.y[va] - predict(f[va], cols, coef_tr)
    sigma = float(res_va.std())
    tier_va = rows.n_prior[va].map(tier_of)
    sig3 = {k: float(res_va[tier_va == k].std()) for k in TIERS}
    print(f"\nB2. sigma = {sigma:.4f} (for reference, by prior awards: "
          f"{', '.join(f'{k}: {v:.4f}' for k, v in sig3.items())}; not used)")
    coef = fit(f[tr | va], cols)  # final fit on train + validation; test is used below, once
    print("    final coefficients:", {c: round(float(b), 4) for c, b in zip(["intercept"] + cols, coef)})

    # Test predictions: baseline (last award price), v1 (unchanged synthetic-data coefficients), v2.
    T = rows[te].reset_index(drop=True)
    y = f.y[te].to_numpy()
    p_base = f.log_last_price[te].to_numpy()
    p_v1 = V1["intercept"] + sum(V1["coefficients"][c] * f[c][te].to_numpy() for c in V1["features"])
    p_v2 = predict(f[te], cols, coef)
    s_te = np.full(len(T), sigma)

    # B3. Accuracy, overall and by group.
    groups = {"all test rows": np.ones(len(T), bool)}
    groups |= {f"{k} prior awards": T.n_prior.map(tier_of).eq(k).to_numpy() for k in TIERS}
    groups |= {f"FSC {c}": (T.fsc == c).to_numpy() for c in WEAPON_FSCS}
    groups["all 5 weapon FSCs"] = T.fsc.isin(WEAPON_FSCS).to_numpy()
    groups["other FSCs"] = ~T.fsc.isin(WEAPON_FSCS).to_numpy()
    acc = []
    for g, m in groups.items():
        row = {"group": g, "n": int(m.sum()), "note": "too small to conclude" if m.sum() < 30 else ""}
        for k, p in (("baseline", p_base), ("v1", p_v1), ("v2", p_v2)):
            row[f"{k} MdAPE"] = round(mdape(y[m], p[m]), 4) if m.sum() else None
        for k, p in (("baseline", p_base), ("v1", p_v1), ("v2", p_v2)):
            row[f"{k} MAPE"] = round(mape(y[m], p[m]), 4) if m.sum() else None
        for k, p in (("baseline", p_base), ("v1", p_v1), ("v2", p_v2)):
            row[f"{k} R2"] = round(r2(y[m], p[m]), 3) if m.sum() > 1 else None
        acc.append(row)
    table(acc, "B3. Test accuracy (MdAPE = median absolute % error, MAPE = mean absolute % error, R2 on log price)")

    # B4. Calibration of the ranges and of P(win).
    cov = {f"{int(l * 100)}%": round(float(np.mean(np.abs(y - p_v2) <= z * s_te)), 4) for l, z in Z.items()}
    pw = {}
    for p in (0.4, 0.5, 0.6):  # the bid at which v2 says P(win) = p: ln b = pred + sigma * z, Phi(z) = 1 - p
        z = {0.4: 0.2533, 0.5: 0.0, 0.6: -0.2533}[p]
        pw[f"P(win)={p:.0%}"] = round(float(np.mean(y > p_v2 + s_te * z)), 4)
    table([{"interval": k, "share of winning prices inside": v} for k, v in cov.items()], "B4. Range coverage on test")
    table([{"v2 said": k, "winning price was above the bid": v} for k, v in pw.items()],
          "B4. P(win) check on test")

    # B5. Value in user terms (assumed costs).
    value = []
    price, qty = np.exp(y), T.quantity.to_numpy()
    for c in (0.7, 0.8, 0.9):
        cost = c * T.last_price_adj.to_numpy()
        bids = {
            "(a) last price - 2%": 0.98 * T.last_price.to_numpy(),
            "(b) v1 rule": np.array([v1_rules.decide(math.exp(p), k)["recommended_bid"] or np.nan for p, k in zip(p_v1, cost)],
                                    dtype=float),
            "(c) v2 profit-max": np.array([v2_decide(p, k)["recommended_bid"] or np.nan for p, k in zip(p_v2, cost)],
                                          dtype=float),
        }
        for name, b in bids.items():
            placed = ~np.isnan(b)
            won = placed & (b < price)
            profit = np.where(won, (b - cost) * qty, 0.0)
            value.append({"cost": f"{c:.0%} of last price", "policy": name, "lines bid": int(placed.sum()),
                          "win rate": round(float(won.sum() / placed.sum()), 4) if placed.any() else None,
                          "wins at a loss": int((won & (b < cost)).sum()),
                          "total profit $": round(float(profit.sum())),
                          "profit per line bid $": round(float(profit.sum() / placed.sum()), 2) if placed.any() else None})
    print("\nB5. Assumption: landed cost = 70/80/90% of the inflation-adjusted last award price (known before the award);"
          " a bid wins if it is below the actual winning price; profit = (bid - cost) x quantity when won.")
    table(value, "B5. Value backtest on test")

    # B6. Retrain frequency: monthly error, fresh model vs the same model fitted on data ending 3 months earlier.
    coef_stale = fit(f[rows.award_date <= t_test - pd.DateOffset(months=3)], cols)  # final fit ends at t_test
    p_stale = predict(f[te], cols, coef_stale)
    month = T.award_date.dt.to_period("M").astype(str).to_numpy()
    drift = [{"month": m, "n": int((month == m).sum()), "v2 MdAPE": round(mdape(y[month == m], p_v2[month == m]), 4),
              "v2 fitted 3 months earlier": round(mdape(y[month == m], p_stale[month == m]), 4),
              "baseline": round(mdape(y[month == m], p_base[month == m]), 4)} for m in sorted(set(month))]
    table(drift, "B6. Test error by month")

    # B8. Record.
    model = {
        "name": "Invisible Hand group v2: winning unit price, spread and profit-maximising bid",
        "data": f"real DIBBS awards exported {date.today()} (production award_history, production price filter)",
        "features": cols, "intercept": float(coef[0]),
        "coefficients": {c: float(b) for c, b in zip(cols, coef[1:])},
        "sigma": sigma, "sigma_by_prior_awards_not_used": sig3,
        "split": split, "feature_selection": sel, "test_accuracy": acc, "test_interval_coverage": cov,
        "test_pwin_check": pw, "value_backtest": value, "monthly_error": drift,
        "notes": ["PPI from ml/data/ppi.csv: months after Aug 2026 use Aug 2026, months before Jan 2015 use Jan 2015.",
                  "v1 = coefficients from ml/v1/v1_model.json (fitted on synthetic data), unchanged.",
                  "Baseline = winning price equals the last award price for the NSN."],
    }
    OUT.write_text(json.dumps(model, indent=2) + "\n")
    print(f"\nwrote {OUT}")

    # price_model.py is the packaged model the app uses: its saved numbers must reproduce this fit on every row.
    fitted = predict(f, cols, coef)
    packaged = np.array([predict_log_price(adjusted_last_price(r.last_price, r.fsc, r.last_date, r.award_date),
                                           r.quantity, r.approved_source_only, r.n_approved_sources)
                         for r in rows.itertuples()])
    ok_pred = int(np.sum(np.isclose(packaged, fitted, rtol=0, atol=1e-9)))
    ok_sigma = math.isclose(price_model.SIGMA, sigma, rel_tol=1e-12)
    print(f"price_model.predict_log_price matches the fit on {ok_pred:,} of {len(rows):,} rows; "
          f"SIGMA matches: {ok_sigma}")


if __name__ == "__main__":
    main()
