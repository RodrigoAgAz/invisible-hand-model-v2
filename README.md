# The Invisible Hand: model repo

Where the team's models are built. The app (`invisible-hand-app_GROUP2`) never runs anything here: it only
receives the finished model files.

## Group v2 model (`ml/v2/`, tag `v2`): the one the app uses

Real DIBBS awards (production `award_history`, production price filter), time-ordered split (train / 2
validation months / 3 test months). Each line is put in one of 60 part types: how much the part's price has
moved between its earlier awards (5 groups) x how old its last award is (4 groups) x this order's size against the
last one (3 groups). For each type, a table of how far past winning prices landed from the last award price
(stretched by 1.3, measured on validation) gives the predicted price, the 80% range and P(win); the bid maximises
P(win) x (bid - landed cost), and the rule says NO BID if the line is approved-source-only and you cannot supply
an approved source's part, or if it is expected to make under $50.
The first v2 attempt (regression on log price + one bell-curve spread) is kept in `fit_v2.py` as a comparison.

| File | What it is |
|---|---|
| `SPEC.md` | Full technical specification: data, model, decision rule, evaluation, app, deployment |
| `export_awards.py` | Reads the award history (SELECT only; `DATABASE_PUBLIC_URL` from the environment) into `ml/v2/data/` (git-ignored) |
| `build_rows.py` | One row per award with strictly-earlier features (last price, volatility, days since last award) |
| `fit_v2.py` | Design selection on validation, final table, all test results, `v2_model.json`, and the check that the packaged model reproduces the fit |
| `compare_lgbm.py` | Scores production's held-out LightGBM on the same test rows |
| `price_model.py`, `bid_rules.py`, `INTEGRATION.md` | The packaged model and decision logic for the app (standard library only) |

Run from `ml/`: `python v2/export_awards.py`, then `python v2/fit_v2.py`, then `python v2/compare_lgbm.py`.

## Group v1 model (`ml/v1/`, tag `v1`): synthetic data, kept for comparison

Predicts the winning unit price of one DIBBS line, then decides bid / no bid.

| File | What it is |
|---|---|
| `fit_v1.py` | Fits the model (linear regression on log prices, 70/30 split, seed 42) and checks the packaged model reproduces it |
| `price_model.py` | The fitted model: coefficients as plain numbers + `predict_price(...)`. Standard library only |
| `bid_rules.py` | The decision logic: `decide(predicted_price, landed_cost)` |
| `INTEGRATION.md` | Instructions for moving the two files into the app |
| `v1_model.json` | Record of the last fit (coefficients and test scores) |

Data: the team's synthetic DIBBS award history (`dibbs_ml.synthetic`), so the numbers show the pipeline
works; they are not evidence about real DIBBS prices.

### Run it

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd ml
python v1/fit_v1.py
```

Expected: 5,955 rows (4,169 train / 1,786 test), test error (MAPE) 24.5% vs 25.7% for the
last-award-price baseline, and "price_model.predict_price matches the fit on 5955 of 5955 rows".

### Changing the model

Refit here, update the numbers in `price_model.py` (the check at the end of `fit_v1.py` must still
match every row), then copy `price_model.py` and `bid_rules.py` unchanged into the app's `model/` folder.

## The rest of `ml/`

`dibbs_ml/` is Rodrigo's DIBBS pricing package (LightGBM quantile model, backtests). Its training and
research scripts need more packages than v1: `pip install lightgbm scipy joblib matplotlib`.
