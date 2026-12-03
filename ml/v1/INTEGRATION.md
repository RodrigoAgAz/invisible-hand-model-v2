# Integrating the group v1 model into the app

For an agent working inside the app repo (`invisible-hand-app_GROUP2`) that has not seen this repo.

## 1. What these two files do

`price_model.py` is the fitted v1 model: it predicts the winning unit price of one DIBBS line from its last award price, quantity and approved-source facts. `bid_rules.py` is the decision logic: it turns that predicted price and the supplier's landed cost into BID (with a recommended bid) or NO BID. Fitting happens only in this repo (`fit_v1.py`); the app never fits anything.

## 2. Files to copy

| From (this repo) | To (app repo) |
|---|---|
| `ml/v1/price_model.py` | `model/price_model.py` |
| `ml/v1/bid_rules.py` | `model/bid_rules.py` |
| `ml/v1/INTEGRATION.md` | `model/INTEGRATION.md` |

Do not edit the two `.py` files to fit the app; the app adapts to them. Both use only the Python standard library, so the app needs no new packages.

## 3. The two functions

`predict_price(last_price, quantity, approved_source_only, n_approved_sources) -> float`
- `last_price`: last award unit price for the same NSN, dollars, > 0
- `quantity`: quantity on this solicitation, > 0
- `approved_source_only`: True or False
- `n_approved_sources`: integer, 0 or more
- Example: `predict_price(1250, 10, False, 2)` → `1249.66` (rounded)

`decide(predicted_price, landed_cost) -> dict`
- Bids 3% under the predicted price, only if that is at least landed cost + 5%.
- Example: `decide(1249.66, 1000)` → `{"decision": "BID", "recommended_bid": 1212.17, "floor": 1050.0, "margin_per_unit": 212.17}`
- Example: `decide(1249.66, 1200)` → `{"decision": "NO BID", "recommended_bid": None, "floor": 1260.0, "margin_per_unit": None}`

## 4. Where the data comes from

The model was fitted on the team's synthetic DIBBS award history (`dibbs_ml.synthetic.generate`, end 2026-11-30), not on the app's database. In v1 every model input comes from the user, typed into the page for one DIBBS line: last award price, quantity, approved-source-only, number of approved sources, and landed cost. The app's Postgres `companies` table (`cage_code`, `name`, `state`) is not a model input; it only feeds the page's database sample. If a later version looks up the last award price from the database, map it to the award history table's unit price for the same NSN, most recent award first.

## 5. Backend

Add `POST /api/predict`. Request JSON:

```json
{"last_price": 1250, "quantity": 10, "approved_source_only": false, "n_approved_sources": 2, "landed_cost": 1000}
```

`n_approved_sources` defaults to 1 and `approved_source_only` to false. It calls `predict_price`, then `decide`, and returns:

```json
{"predicted_price": 1249.66, "decision": "BID", "recommended_bid": 1212.17, "floor": 1050.0, "margin_per_unit": 212.17}
```

On a missing or invalid input (last price or quantity not above 0, negative landed cost or source count) it returns HTTP 400 with `{"error": "..."}`.

## 6. Frontend

One form on the existing single page: the five inputs above and one button. It posts JSON to `/api/predict` and shows the predicted winning price and the decision (with the recommended bid and margin for BID, or the floor for NO BID). Plain HTML and JavaScript.

## 7. Packaging

The Dockerfile must copy the `model/` folder into the image next to `app.py`. No new packages.

## 8. Test

With the app running locally (port 5000 by default):

```
curl -s -X POST http://localhost:5000/api/predict -H "Content-Type: application/json" \
  -d '{"last_price": 1250, "quantity": 10, "n_approved_sources": 2, "landed_cost": 1000}'
```

Expected: `predicted_price` 1249.66, `decision` BID, `recommended_bid` 1212.17. With `"landed_cost": 1200`: NO BID, floor 1260.0.
