# The Invisible Hand: model repo

Where the team's models are built. The app (`invisible-hand-app_GROUP2`) never runs anything here: it only
receives the finished model files.

## Group v1 model (`ml/v1/`)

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
