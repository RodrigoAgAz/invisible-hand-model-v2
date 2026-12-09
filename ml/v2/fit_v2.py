"""Group v2 model on real DIBBS awards: a lookup table of past price moves, and a profit-maximising bid.

  x (known before the award, from the NSN's earlier awards only, plus this order's quantity):
      last_price and last_quantity (most recent earlier award date), volatility (median absolute log price change
      between earlier award dates), age (days since the last award), quantity / last_quantity
  y = log(winning unit price / last_price): how far the winning price moves from the last award.

  1. Cell: 5 volatility groups (never moved, <5%, 5-15%, >15%, only one earlier award date) x 4 age groups
     (<3 months, 3-12 months, 1-3 years, >3 years) x 3 order sizes (under half, half to double, over double the
     last order) = 60 cells.
  2. Table: for each cell, the 99 percentiles of y over the training awards in that cell, stretched around the
     cell's median by one factor K chosen on validation (recent prices move more than the long history).
  3. P(win at bid b) = share of the cell's percentiles above log(b / last_price). Predicted price = 50th percentile.
  4. Bid (bid_rules.py): one cent under the percentile price that maximises P(win) x (bid - landed cost);
     NO BID if the expected profit for the line is under $50.

Split by award date (never random): test = last 3 months, validation = the 2 months before, train = the rest.
The cell design and K are chosen on validation only. Rows come from build_rows.py. Two rounds, both scored on test:
round 1 = 20 cells, no stretch; round 2 = order-size groups + stretch (this file); a third idea, training on recent
years only, did not help on validation and was dropped. The first v2 attempt (regression on log price + one
bell-curve spread) is kept as a comparison row.

Run from ml/:  python v2/fit_v2.py   (needs ml/v2/data/awards.csv from export_awards.py)
"""
import importlib.util
import json
import math
import sys
from datetime import date
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import price_model  # noqa: E402
from bid_rules import decide as v2_decide  # noqa: E402  (the packaged v2 files the app uses)
from build_rows import DATA, WEAPON_FSCS, build_rows, contract_base  # noqa: E402

_spec = importlib.util.spec_from_file_location("v1_bid_rules", HERE.parent / "v1" / "bid_rules.py")
v1_rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1_rules)  # ml/v1/bid_rules.py, unchanged (same file name as v2's, so loaded by path)

OUT = HERE / "v2_model.json"
V1 = json.loads((HERE.parent / "v1" / "v1_model.json").read_text())
PCTS = np.arange(1, 100) / 100
REG_COLS = ["log_quantity", "approved_source_only", "n_approved_sources", "log_last_price_adj"]  # first attempt
INTERVALS = {"50%": (25, 75), "80%": (10, 90), "90%": (5, 95)}  # percentile pairs (1-99)


def vol_group(r):
    v = r.volatility
    g = np.select([v <= 1e-9, v <= 0.05, v <= 0.15], ["never moved", "moves <5%", "moves 5-15%"], "moves >15%")
    return pd.Series(np.where(v.isna(), "only 1 earlier award date", g), index=r.index)


def age_group(r):
    d = r.days_since_last
    return pd.Series(np.select([d <= 90, d <= 365, d <= 1095], ["<3 months", "3-12 months", "1-3 years"], ">3 years"),
                     index=r.index)


def size_group(r):
    q = r.quantity / r.last_quantity
    return pd.Series(np.select([q <= 0.5, q <= 2], ["smaller order", "similar order"], "larger order"), index=r.index)


DESIGNS = {  # candidate cell designs, compared on validation
    "one cell (all parts)": lambda r: pd.Series("all", index=r.index),
    "volatility groups only": vol_group,
    "age groups only": age_group,
    "volatility x age (20 cells)": lambda r: vol_group(r) + " | " + age_group(r),
    "volatility x age x order size (60 cells)": lambda r: vol_group(r) + " | " + age_group(r) + " | " + size_group(r),
}
STRETCHES = [round(1 + 0.1 * i, 1) for i in range(11)]  # 1.0 .. 2.0


def stretch(tab, k):
    """Widen each cell's percentiles around its median by factor k (k = 1: unchanged)."""
    return {c: q[49] + k * (q - q[49]) for c, q in tab.items()}


def moves(r):
    return np.log(r.unit_price / r.last_price).to_numpy()


def fit_table(r, cells):
    y = moves(r)
    return {k: np.quantile(y[(cells == k).to_numpy()], PCTS) for k in sorted(cells.unique())}


def pinball(y, q):
    """Average pinball loss over the 99 percentiles (lower = the whole predicted range fits better)."""
    return float(np.mean([np.mean(np.maximum(p * (y - q[:, i]), (p - 1) * (y - q[:, i]))) for i, p in enumerate(PCTS)]))


def mdape(y, p):
    return float(np.median(np.abs(np.exp(p) - np.exp(y)) / np.exp(y)))


def mape(y, p):
    return float(np.mean(np.abs(np.exp(p) - np.exp(y)) / np.exp(y)))


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def reg_features(r):
    return pd.DataFrame({"y": np.log(r.unit_price), "log_quantity": np.log(r.quantity),
                         "approved_source_only": r.approved_source_only, "n_approved_sources": r.n_approved_sources,
                         "log_last_price_adj": np.log(r.last_price_adj)})


def reg_fit(f):
    X = np.column_stack([np.ones(len(f))] + [f[c] for c in REG_COLS])
    return np.linalg.lstsq(X, f.y.to_numpy(), rcond=None)[0]


def reg_predict(f, coef):
    return np.column_stack([np.ones(len(f))] + [f[c] for c in REG_COLS]) @ coef


def bell_bid(pred_log, sigma, cost):
    """First attempt's rule: maximise P(win) x (bid - cost) on a 200-point grid, P(win) from a bell curve."""
    lo, hi = cost * 1.05, 2 * math.exp(pred_log)
    if lo >= hi:
        return np.nan
    grid = np.linspace(lo, hi, 200)
    ep = (1 - np.array([0.5 * (1 + math.erf((math.log(b) - pred_log) / (sigma * math.sqrt(2)))) for b in grid])) \
        * (grid - cost)
    return float(grid[ep.argmax()]) if ep.max() > 0 else np.nan


def table(rows, title):
    print(f"\n{title}")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    rows = build_rows(pd.read_csv(DATA, dtype={"nsn": str, "fsc": str}))
    end = rows.award_date.max()
    t_test, t_val = end - pd.DateOffset(months=3), end - pd.DateOffset(months=5)
    tr, va, te = rows.award_date <= t_val, (rows.award_date > t_val) & (rows.award_date <= t_test), rows.award_date > t_test
    split = {k: {"from": str(rows.award_date[m].min().date()), "to": str(rows.award_date[m].max().date()),
                 "rows": int(m.sum())} for k, m in (("train", tr), ("validation", va), ("test", te))}
    table([{"split": k, **v} for k, v in split.items()], "Split by award date")
    y_va = moves(rows[va])

    # B1. Cell design chosen on validation only; the first attempt (regression + bell curve) for reference.
    f = reg_features(rows)
    coef_tr = reg_fit(f[tr])
    pred_va = reg_predict(f[va], coef_tr)
    sigma = float((f.y[va] - pred_va).std())
    z = np.array([NormalDist().inv_cdf(p) for p in PCTS])
    q_bell = (pred_va - np.log(rows.last_price[va]).to_numpy())[:, None] + sigma * z[None, :]
    sel = [{"design": "first attempt: regression + one bell curve", "validation pinball loss": round(pinball(y_va, q_bell), 4)}]
    for name, design in DESIGNS.items():
        tab = fit_table(rows[tr], design(rows[tr]))
        cv = design(rows[va])
        q = np.vstack([tab[k] for k in cv])  # every cell has training rows
        sel.append({"design": name, "validation pinball loss": round(pinball(y_va, q), 4)})
    best = min(sel[1:], key=lambda d: d["validation pinball loss"])["design"]
    for d in sel:
        d["chosen"] = "yes" if d["design"] == best else ""
    table(sel, "B1. Design selection (pinball loss = average error across the whole predicted range; lower is better)")
    cells = DESIGNS[best]
    tab_tr = fit_table(rows[tr], cells(rows[tr]))
    q_va = np.vstack([tab_tr[k] for k in cells(rows[va])])
    st = [{"stretch K": k, "validation pinball loss": round(pinball(y_va, q_va[:, [49]] + k * (q_va - q_va[:, [49]])), 5)}
          for k in STRETCHES]
    K = min(st, key=lambda d: d["validation pinball loss"])["stretch K"]
    table(st, f"B1. Stretch chosen on validation: K = {K}")

    # B2. Final table on train + validation, stretched by K. Test is scored once below.
    final = stretch(fit_table(rows[tr | va], cells(rows[tr | va])), K)
    T = rows[te].reset_index(drop=True)
    cT = cells(T)
    y_move = moves(T)
    qT = np.vstack([final[k] for k in cT])
    y = np.log(T.unit_price.to_numpy())
    log_last = np.log(T.last_price.to_numpy())
    coef = reg_fit(f[tr | va])
    fT = reg_features(T)
    preds = {"baseline (last award price)": log_last,
             "v1": V1["intercept"] + sum(V1["coefficients"][c] * fT_v1 for c, fT_v1 in
                                         zip(V1["features"], [np.log(T.last_price), np.log(T.quantity),
                                                               T.approved_source_only, T.n_approved_sources])),
             "first attempt (regression)": reg_predict(fT, coef),
             "v2 (table, 50th percentile)": log_last + qT[:, 49]}
    preds["v1"] = preds["v1"].to_numpy()
    print(f"\nB2. {len(final)} cells; train + validation rows per cell: "
          f"{cells(rows[tr | va]).value_counts().sort_index().to_dict()}")

    # B3. Accuracy of the point price, overall and by group.
    groups = {"all test rows": np.ones(len(T), bool)}
    groups |= {f"{k} prior awards": T.n_prior.between(lo, hi).to_numpy() for k, lo, hi in
               (("1", 1, 1), ("2-4", 2, 4), ("5+", 5, 10**9))}
    groups |= {f"FSC {c}": (T.fsc == c).to_numpy() for c in WEAPON_FSCS}
    groups["all 5 weapon FSCs"] = T.fsc.isin(WEAPON_FSCS).to_numpy()
    groups["other FSCs"] = ~T.fsc.isin(WEAPON_FSCS).to_numpy()
    acc = []
    for g, m in groups.items():
        row = {"group": g, "n": int(m.sum()), "note": "too small to conclude" if m.sum() < 30 else ""}
        for metric, fn in (("MdAPE", mdape), ("MAPE", mape), ("R2", r2)):
            for k, p in preds.items():
                row[f"{k.split(' (')[0]} {metric}"] = round(fn(y[m], p[m]), 4) if m.sum() > 1 else None
        acc.append(row)
    table(acc, "B3. Test accuracy of the predicted price (MdAPE / MAPE = median / mean absolute % error; R2 on log price)")

    # B4. Calibration: ranges and win chances.
    cov = {k: round(float(np.mean((y_move >= qT[:, lo - 1]) & (y_move <= qT[:, hi - 1]))), 4)
           for k, (lo, hi) in INTERVALS.items()}
    table([{"interval": k, "share of winning prices inside": v} for k, v in cov.items()], "B4. Range coverage on test")
    said, won = [], []
    for pct in (10, 30, 50, 70, 90):  # bids one cent under the 10th..90th percentile price of each line
        x = np.log((T.last_price.to_numpy() * np.exp(qT[:, pct - 1]) - 0.01) / T.last_price.to_numpy())
        said.append((qT > x[:, None]).mean(axis=1))
        won.append(y_move > x)
    said, won = np.concatenate(said), np.concatenate(won)
    bins = pd.cut(said, [0, .2, .4, .6, .8, 1.0], include_lowest=True)
    cal = (pd.DataFrame({"said": said, "won": won}).groupby(bins, observed=True)
           .agg(bids=("said", "size"), said=("said", "mean"), won=("won", "mean")).round(3).reset_index())
    cal["P(win) band"] = cal.pop("index" if "index" in cal else cal.columns[0]).astype(str)
    table(cal.to_dict("records"), "B4. Win-chance check on test: what v2 said vs how often the bid would have won")

    # B5. Value in user terms (assumed costs).
    value = []
    price, qty, last = T.unit_price.to_numpy(), T.quantity.to_numpy(), T.last_price.to_numpy()
    for c in (0.7, 0.8, 0.9):
        cost = c * T.last_price_adj.to_numpy()
        bids = {
            "(a) last price - 2%": 0.98 * last,
            "(b) v1 rule": np.array([v1_rules.decide(math.exp(p), k)["recommended_bid"] or np.nan
                                     for p, k in zip(preds["v1"], cost)], float),
            "(c) first attempt": np.array([bell_bid(p, sigma, k) for p, k in
                                           zip(preds["first attempt (regression)"], cost)], float),
            "(d) v2": np.array([v2_decide(l, k, co, q)["recommended_bid"] or np.nan
                                for l, k, co, q in zip(last, cT, cost, qty)], float),
        }
        for name, b in bids.items():
            placed = ~np.isnan(b)
            w = placed & (b < price)
            profit = np.where(w, (b - cost) * qty, 0.0)
            value.append({"cost": f"{c:.0%} of last price", "policy": name, "lines bid": int(placed.sum()),
                          "win rate": round(float(w.sum() / placed.sum()), 4) if placed.any() else None,
                          "wins at a loss": int((w & (b < cost)).sum()), "total profit $": round(float(profit.sum())),
                          "profit per line bid $": round(float(profit.sum() / placed.sum()), 2) if placed.any() else None})
    print("\nB5. Assumption: landed cost = 70/80/90% of the inflation-adjusted last award price (known before the award);"
          " a bid wins if it is below the actual winning price; profit = (bid - cost) x quantity when won.")
    table(value, "B5. Value backtest on test")

    # B6. Retrain frequency: the same table fitted on data ending 3 months earlier, on the same test rows.
    old = rows.award_date <= t_test - pd.DateOffset(months=3)
    stale = stretch(fit_table(rows[old], cells(rows[old])), K)
    qS = np.vstack([stale[k] for k in cT])
    month = T.award_date.dt.to_period("M").astype(str).to_numpy()
    drift = []
    for m in sorted(set(month)):
        k = month == m
        drift.append({"month": m, "n": int(k.sum()), "v2 pinball": round(pinball(y_move[k], qT[k]), 4),
                      "v2 fitted 3 months earlier": round(pinball(y_move[k], qS[k]), 4),
                      "v2 MdAPE": round(mdape(y[k], preds["v2 (table, 50th percentile)"][k]), 4),
                      "baseline MdAPE": round(mdape(y[k], log_last[k]), 4)})
    table(drift, "B6. Test error by month")

    # B8. Record.
    model = {
        "name": "Invisible Hand group v2: table of past price moves by part volatility x age x order size, profit-maximising bid",
        "data": f"real DIBBS awards exported 2026-12-08 (production award_history, production price filter); fitted {date.today()}",
        "design": best, "stretch_K": K, "stretch_selection": st,
        "cells": {k: [float(v) for v in q] for k, q in final.items()},
        "first_attempt": {"features": REG_COLS, "intercept": float(coef[0]),
                          "coefficients": dict(zip(REG_COLS, map(float, coef[1:]))), "sigma": sigma},
        "split": split, "design_selection": sel, "test_accuracy": acc, "test_interval_coverage": cov,
        "test_pwin_check": cal.to_dict("records"), "value_backtest": value, "monthly_error": drift,
        "notes": ["Costs in B5 use the inflation-adjusted last price: PPI from ml/data/ppi.csv, months after Aug 2026 "
                  "use Aug 2026, months before Jan 2015 use Jan 2015.",
                  "v1 = coefficients from ml/v1/v1_model.json (fitted on synthetic data), unchanged.",
                  "Baseline = winning price equals the last award price for the NSN."],
    }
    OUT.write_text(json.dumps(model, indent=2) + "\n")
    print(f"\nwrote {OUT}")

    # price_model.py is the packaged model the app uses: its numbers and its feature code must reproduce this fit.
    same_table = set(price_model.TABLE) == set(final) and all(
        np.allclose(price_model.TABLE[k], final[k], rtol=0, atol=5e-6) for k in final)  # stored to 5 decimals
    a = pd.read_csv(DATA, dtype={"nsn": str})
    a["award_date"] = pd.to_datetime(a.award_date).dt.date
    a["cbase"] = a.contract_number.map(contract_base)
    a = a.drop_duplicates(["nsn", "cbase", "award_date", "quantity", "unit_price"])
    hist = {n: list(zip(g.award_date, g.unit_price, g.quantity)) for n, g in a.groupby("nsn")}
    ok = 0
    for r, c in zip(rows.itertuples(), cells(rows)):
        lp, lq, ld, vol = price_model.part_facts(hist[r.nsn], r.award_date.date())
        ok += math.isclose(lp, r.last_price) and price_model.cell(vol, (r.award_date.date() - ld).days, r.quantity, lq) == c
    print(f"price_model.TABLE matches the fit: {same_table}; part_facts + cell reproduce last price and cell on "
          f"{ok:,} of {len(rows):,} rows")


if __name__ == "__main__":
    main()
