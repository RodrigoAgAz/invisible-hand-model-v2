# Integrating the group v2 model into the app

Copy `price_model.py`, `bid_rules.py` and this file from `ml/v2/` into the app's `model/` folder, unchanged.
Both are standard library only. Fitting happens only in the model repo (`fit_v2.py`).

## The functions

| Function | Does |
|---|---|
| `adjusted_last_price(last_price, fsc, last_award_date, award_date)` | last award price x PPI(award month) / PPI(last award month) |
| `predict_log_price(last_price_adj, quantity, approved_source_only, n_approved_sources)` | predicted log winning unit price |
| `price_range_80(predicted_log_price)` | (low, high) 80% range for the winning price |
| `win_probability(bid, predicted_log_price)` | P(winning price > bid) |
| `bid_rules.decide(predicted_log_price, landed_cost)` | profit-maximising bid, P(win), expected profit per unit, BID / NO BID |

## Inputs the app must supply

From the NSN's award history (table `award_history`): the most recent award date before today and the median
unit price on that date. Use the same price filter as training: rows from `rfq_pdf_history` and `award_pdf`,
plus other rows only within 5x of the NSN's median verified price; skip `synthetic`; count an award listed with
a modification suffix (13 characters + `P` + 5 digits) once. `fsc` = first 4 digits of the NSN; the award date is
today. Approved-source fields default to 0 and 1 (the training fill values) when unknown.
