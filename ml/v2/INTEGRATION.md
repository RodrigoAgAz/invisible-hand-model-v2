# Integrating the group v2 model into the app

Copy `price_model.py`, `bid_rules.py` and this file from `ml/v2/` into the app's `model/` folder, unchanged.
Both are standard library only. Fitting happens only in the model repo (`fit_v2.py`).

## The functions

| Function | Does |
|---|---|
| `part_facts(history, today)` | from `[(award_date, unit_price, quantity), ...]`: last price, last quantity, last award date, volatility |
| `cell(volatility, days_since_last, quantity, last_quantity)` | the line's part type, e.g. `"never moved \| <3 months \| similar order"` (one of 60) |
| `price_at_percentile(last_price, cell, pct)` | winning-price percentile; 50 = predicted price, 10 and 90 = 80% range |
| `win_probability(bid, last_price, cell)` | P(winning price > bid) |
| `bid_rules.decide(last_price, cell, landed_cost, quantity, restricted)` | profit-maximising bid, P(win), expected profit, BID / NO BID and the reason; `restricted` = approved-source-only line you cannot supply |

## History the app must supply

The NSN's awards before today from `award_history`, with the training filter: rows from `rfq_pdf_history` and
`award_pdf`, plus other rows only within 5x of the NSN's median verified price; skip `synthetic`; count an award
listed with a modification suffix (13 characters + `P` + 5 digits) once.
