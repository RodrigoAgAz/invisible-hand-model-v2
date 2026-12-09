# Invisible Hand v2: technical specification

How the v2 bid recommender works end to end: data, model, decision rule, evaluation, app and deployment.
Every number below comes from `v2_model.json` or the scripts in this folder (fit run 9 Dec 2026, data exported
8 Dec 2026).

## 1. What it does

For one DLA DIBBS solicitation line (an NSN, a quantity and the bidder's landed cost per unit), v2:

1. looks up the NSN's past awards;
2. predicts where the winning unit price is likely to land: a predicted price, an 80% range, and the chance of
   winning at any bid;
3. recommends the bid that maximises expected profit, or NO BID.

The app never submits anything to DIBBS.

## 2. System overview

```
 Production Postgres (Railway, project "affectionate-magic")
   award_history, solicitation_lines, solicitations          <- filled by the dibbs-bid-copilot scrapers
        |                                     |
        | SELECT only (one-off export)        | SELECT only (every request)
        v                                     v
 Model repo  invisible-hand-model-v2          App repo  invisible-hand-app-v2
   ml/v2/export_awards.py  -> data/awards.csv   app.py (Flask): /, /api/predict, /api/winprob
   ml/v2/build_rows.py     -> modelling rows    model/price_model.py, model/bid_rules.py  (copied unchanged)
   ml/v2/fit_v2.py         -> table, metrics    frontend/src (React, Vite)
   ml/v2/price_model.py, bid_rules.py  ------copy------^
```

Fitting and evaluation live only in the model repo. The app holds only the fitted numbers (`price_model.py`) and
the decision logic (`bid_rules.py`), both standard-library Python.

## 3. Data

### 3.1 Source

Table `award_history` in the production database: one row per past DLA award of an NSN (`nsn`, `award_date`,
`contract_number`, `unit_price`, `quantity`, `source`). Read with `SET TRANSACTION READ ONLY` on a connection
opened with `default_transaction_read_only=on`; the connection string comes from the `DATABASE_PUBLIC_URL`
environment variable and is never printed or stored.

### 3.2 Price filter (same as production training, `data_quality.py` in dibbs-bid-copilot)

- Rows with `source = 'synthetic'`, `unit_price <= 0` or `quantity <= 0` are excluded.
- Rows from verified sources (`rfq_pdf_history`: the award table printed in RFQ PDFs; `award_pdf`: the award
  document itself) are kept.
- Rows from derived sources (`award_listing`, `record_page`: contract total / quantity) are kept only if their unit
  price is within 5x of the NSN's median verified price.

Exported: 215,454 rows, 21,924 NSNs (rfq_pdf_history 207,106; award_pdf 5,650; record_page 1,360;
award_listing 1,338).

### 3.3 Modelling rows (`build_rows.py`)

1. **Duplicates:** the same award is sometimes stored twice, with and without a modification suffix
   (`SPE7L327P0942` and `SPE7L327P0942P00001`). Contract numbers of 19 characters with `P` + 5 digits at
   position 14 are cut to their first 13 characters, and rows equal on (NSN, contract, date, quantity, price) are
   kept once. 493 removed.
2. **History per NSN:** awards are grouped by (NSN, award date). For each date: the median unit price, the median
   quantity and the number of awards.
3. **One row per award with at least one earlier award date for its NSN** (192,437). Every feature uses only award
   dates strictly before the row's date (no leakage):

   | Feature | Definition |
   |---|---|
   | `last_price` | median unit price on the most recent earlier award date |
   | `last_quantity` | median quantity on that date |
   | `days_since_last` | days between that date and the row's award date |
   | `volatility` | median of \|log(price on date i / price on date i-1)\| over the NSN's earlier dates; missing if there is only one earlier date |
   | `n_prior` | number of earlier awards (reported only) |

4. **Unit-of-issue errors:** rows whose price is more than 10x or less than 1/10 of `last_price` are dropped
   (2,949, 1.5%).

Final: **189,488 rows, 18,505 NSNs, award dates 21 Mar 2002 to 8 Dec 2026.** Weapon classes: 2530 (tank parts)
5,578; 1005 (rifles) 3,239; 1010 219; 1055 174; 5855 239; all other classes 180,039.

Inflation (PPI, `ml/data/ppi.csv`) is used only for the assumed costs in the value backtest (section 7.4) and for
the first-attempt comparison model; v2 itself works on raw prices, because the table of price moves (section 4)
already contains the typical drift for each age group.

## 4. The model

### 4.1 Inputs and output

- **x:** `last_price`, `volatility`, `days_since_last` (from the NSN's earlier awards) and this order's quantity
  relative to `last_quantity`.
- **y:** `log(winning unit price / last_price)`: how far the winning price moves from the last award.
  0 means an exact repeat of the last price (27% of training rows).

### 4.2 Step 1: part type (cell)

Each line falls into one of **60 cells** = 5 x 4 x 3:

| Dimension | Groups (boundaries are inclusive upper bounds) |
|---|---|
| Volatility | never moved (<= 1e-9), moves <5% (<= 0.05), moves 5-15% (<= 0.15), moves >15%, only 1 earlier award date (volatility missing) |
| Age of last award | <3 months (<= 90 days), 3-12 months (<= 365), 1-3 years (<= 1,095), >3 years |
| Order size = quantity / last_quantity | smaller order (<= 0.5), similar order (<= 2), larger order (> 2) |

Example: `never moved | <3 months | similar order`. Smallest cell in train + validation: 323 rows; largest 11,012.

### 4.3 Step 2: table of price moves

For each cell, the 99 percentiles (1st to 99th) of y over the training rows in that cell, then **stretched**
around the cell's median by K = 1.3:

```
stored percentile_p = median + K x (percentile_p - median)
```

Why the stretch: prices in recent months move more than in the 24-year history, so the raw table's ranges were too
narrow on validation. K was chosen on the validation months (section 6). Exact repeats (y = 0) are not moved when
the median is 0, which it is for the stable cells.

The table (60 x 99 numbers, 5 decimals) is stored in `price_model.py` as `TABLE`.

### 4.4 Outputs for a line

With `q_p` = the cell's stored percentile p:

| Output | Formula |
|---|---|
| Predicted price | `last_price x exp(q_50)` |
| 80% range | `last_price x exp(q_10)` to `last_price x exp(q_90)` |
| P(win at bid b) | share of the cell's 99 percentiles `> log(b / last_price)` |

"Win" means the bid is below the price that actually won, assuming the other bidders bid as they did.

### 4.5 Step 3: the bid (`bid_rules.py`)

- **Candidates:** P(win) only changes at the cell's percentiles, so the candidate bids are one cent under each
  percentile price: `round(last_price x exp(q_p) - 0.01, 2)`, p = 1..99.
- **Floor:** candidates below landed cost x 1.05 are skipped.
- **Choice:** the candidate with the highest expected profit per unit, `P(win) x (bid - landed cost)`.
- **NO BID** if either:
  1. the line is restricted: the NSN's latest RFQ is approved-source-only and the user has not ticked that they
     can supply a listed approved source's part; or
  2. the best expected profit for the line, `expected profit per unit x quantity`, is under **$50**
     (`EFFORT_COST`, an assumed cost of preparing a quote).
- **Returns:** decision, reason (for NO BID), recommended bid, P(win), expected profit per unit and per line.

Example (live app): NSN 1005-01-608-7572 won at $287.20 on its last five awards. Cell
`never moved | <3 months | smaller order`; predicted $287.20; recommended bid $287.19, P(win) 97%.

## 5. How to explain it on a board

```
x: last price, how much the part's price has moved, how old the last award is, this order vs the last one
y: log(winning price / last price)

1. part type  = volatility group x age group x order-size group      (60 types)
2. look-up    = the type's 99 percentiles of past y, stretched by 1.3  -> predicted price, range, P(win)
3. bid        = argmax over candidates of P(win) x (bid - cost); NO BID if restricted or < $50 expected
```

## 6. Training and model selection

### 6.1 Time-ordered split (never random)

| Set | Award dates | Rows |
|---|---|---|
| Train | 21 Mar 2002 - 8 Jul 2026 | 179,658 |
| Validation | 9 Jul 2026 - 8 Sep 2026 (2 months) | 3,056 |
| Test | 9 Sep 2026 - 8 Dec 2026 (3 months) | 6,774 |

All design choices were made on validation. The final table is fitted on train + validation.

### 6.2 Selection metric

**Pinball loss** over the 99 percentiles: for each percentile p and actual y, `max(p x (y - q_p), (p - 1) x (y - q_p))`,
averaged. It scores the whole predicted range at once; lower is better. Also checked: range coverage and win-chance
calibration.

### 6.3 Design selection (validation pinball loss)

| Design | Validation pinball loss |
|---|---|
| First attempt: regression on log price + one bell-curve spread | 0.1346 |
| One cell (all parts) | 0.1350 |
| Volatility groups only | 0.1342 |
| Age groups only | 0.1274 |
| Volatility x age (20 cells), round 1 | 0.1268 |
| **Volatility x age x order size (60 cells), round 2** | **0.1195** |

Stretch K, from 1.0 to 2.0 in steps of 0.1, on the 60-cell design: best at **K = 1.3** (0.11860; K = 1.0
gives 0.11945, K = 2.0 gives 0.12201).

Tried and dropped on validation: training on the last 2, 3, 5 or 10 years only (no improvement in pinball loss
or calibration).

### 6.4 History of the model

| Version | Design | Status |
|---|---|---|
| v1 | Linear regression on log price, fitted on synthetic data; bid 3% under the prediction | Kept for comparison (tag `v1`) |
| v2 first attempt | Regression on real data + one bell-curve spread + profit-maximising bid | Replaced: worse than the last price on accuracy; win chances wrong for stable parts; said BID on every line |
| v2 round 1 | Volatility x age table (20 cells) | Replaced by round 2 on validation |
| **v2 round 2** | Volatility x age x order size (60 cells), stretch 1.3, approved-source rule | **Live** |

The test months were scored twice in total, once after round 1 and once after round 2. Round 2 was chosen on
validation, not on test.

## 7. Evaluation on test (6,774 awards, 9 Sep - 8 Dec 2026)

Definitions: **MdAPE** = median absolute % error of the predicted price; **MAPE** = mean absolute % error;
**baseline** = the winning price equals the last award price.

### 7.1 Price accuracy

| Rows | n | Baseline MdAPE | v1 | First attempt | **v2** | Baseline MAPE | **v2 MAPE** |
|---|---|---|---|---|---|---|---|
| All test rows | 6,774 | 14.0% | 20.6% | 16.5% | **14.0%** | 33.9% | **32.2%** |
| 1 prior award | 430 | 26.0% | 31.2% | 25.7% | **22.7%** | 48.8% | 45.3% |
| 2-4 prior awards | 1,173 | 22.4% | 29.0% | 24.5% | **21.0%** | 43.9% | 41.1% |
| 5+ prior awards | 5,171 | 11.6% | 18.2% | 14.7% | 11.8% | 30.4% | 29.1% |
| FSC 2530 (tank) | 173 | 4.8% | 12.4% | 9.2% | 4.8% | 19.4% | 17.9% |
| FSC 1005 (rifle) | 97 | 5.8% | 12.1% | 10.6% | 5.9% | 18.6% | 16.8% |
| FSC 1010 / 1055 / 5855 | 5 / 3 / 12 | too small to conclude | | | | | |

Production LightGBM (held-out copy trained to 15 Jun 2026, never retrained here), on 6,577 matched rows:
MdAPE 14.1%, MAPE 32.4%; v2 on the same rows 14.1% and 32.2%.

Reading: v2 ties the last price on the typical error and beats it on the average error, which is driven by the
lines with few earlier awards. Nothing tested beats the last price by much: DIBBS prices are sticky.

### 7.2 Ranges and win chances

| Range | Should hold | Holds on test |
|---|---|---|
| 50% | 50% | 52.1% |
| 80% | 80% | 78.2% |
| 90% | 90% | 88.7% |

Win-chance check: for each test line, bids one cent under its 10th, 30th, 50th, 70th and 90th percentile prices.

| v2 said (band average) | Bids | Won |
|---|---|---|
| 10% | 6,245 | 11.0% |
| 31% | 5,241 | 30.6% |
| 52% | 5,374 | 51.7% |
| 71% | 7,339 | 70.3% |
| 91% | 9,671 | **86.0%** |

The top band is about 5 points too confident.

### 7.3 Retraining

| Month | n | v2 pinball | Same table fitted 3 months earlier | v2 MdAPE | Baseline MdAPE |
|---|---|---|---|---|---|
| Sep 2026 | 2,228 | 0.1142 | 0.1143 | 12.5% | 12.0% |
| Oct 2026 | 2,732 | 0.1179 | 0.1181 | 13.5% | 14.3% |
| Nov 2026 | 1,470 | 0.1256 | 0.1258 | 16.2% | 15.7% |
| Dec 2026 | 344 | 0.1290 | 0.1291 | 19.2% | 19.5% |

A table three months older scores the same, so **retrain quarterly**. The error climbs month by month for every
method, the baseline included. What goes stale is each part's last price, and the app reads that live on every
request.

### 7.4 Value backtest (assumed costs)

Assumption: landed cost = 70%, 80% or 90% of the inflation-adjusted last award price (known before the award).
A bid wins if it is below the actual winning price; profit = (bid - cost) x quantity when won. Approved-source
restrictions are not applied (the backtest assumes the bidder can supply every line).

| Cost | Policy | Lines bid | Win rate | Wins at a loss | Total profit | Profit per line bid |
|---|---|---|---|---|---|---|
| 70% | Last price - 2% | 6,774 | 69.2% | 541 | $10.13M | $1,496 |
| 70% | v1 rule | 6,150 | 49.8% | 1 | $5.94M | $965 |
| 70% | First attempt | 6,774 | 18.8% | 0 | $5.21M | $769 |
| 70% | **v2** | 5,612 | 46.7% | **0** | **$10.31M** | **$1,837** |
| 80% | Last price - 2% | 6,774 | 69.2% | 1,012 | $5.60M | $826 |
| 80% | v1 rule | 5,422 | 45.9% | 0 | $2.03M | $374 |
| 80% | First attempt | 6,774 | 16.3% | 0 | $4.42M | $652 |
| 80% | **v2** | 5,373 | 38.1% | **0** | **$6.47M** | **$1,205** |
| 90% | Last price - 2% | 6,774 | 69.2% | 1,490 | $1.06M | $157 |
| 90% | v1 rule | 4,028 | 37.3% | 0 | $0.35M | $88 |
| 90% | First attempt | 6,774 | 14.4% | 0 | $3.93M | $581 |
| 90% | **v2** | 4,984 | 26.1% | **0** | **$4.18M** | **$838** |

## 8. Packaged model and reproduction check

`price_model.py` (standard library):

| Function | Does |
|---|---|
| `part_facts(history, today)` | `[(award_date, unit_price, quantity), ...]` -> (last_price, last_quantity, last_date, volatility), using awards before `today` only |
| `cell(volatility, days_since_last, quantity, last_quantity)` | the cell name |
| `price_at_percentile(last_price, cell, p)` | `last_price x exp(TABLE[cell][p-1])` |
| `win_probability(bid, last_price, cell)` | share of `TABLE[cell]` above `log(bid / last_price)` |

`bid_rules.py`: `decide(last_price, cell, landed_cost, quantity, restricted=False)`, as in section 4.5.

At the end of `fit_v2.py`, a check confirms that `TABLE` equals the fitted table (to 5 decimals) and that
`part_facts` + `cell`, run on each NSN's raw award history, reproduce the last price and the cell of every
modelling row. Last run: **189,488 of 189,488 rows**.

## 9. The app (`invisible-hand-app-v2`)

### 9.1 Routes

| Route | Input | Output |
|---|---|---|
| `GET /` | | the React page (built by Vite into `frontend/dist/`) |
| `POST /api/predict` | JSON `{nsn, quantity, landed_cost, can_supply_approved_source?}` | `nsn`, `part_type`, `approved_source_only` (true / false / null = no RFQ on file), `predicted_price`, `range_80`, `last_award_price`, `last_award_date`, `prior_awards`, `decision`, `reason`, `recommended_bid`, `p_win`, `expected_profit_per_unit`, `expected_profit_line`, `last_5_awards` |
| `GET /api/winprob` | `?nsn=...&quantity=...` | 25 points `{bid, p_win}` evenly spaced from the 1st to the 99th percentile price (for the chart) |

Errors: 400 for a malformed NSN (anything but 13 digits after removing dashes), a quantity <= 0 or a landed cost
<= 0; 404 `"No price history for this NSN: get a supplier quote first."`; 503 if the database cannot be read.

### 9.2 Database reads per request (read-only session, 5-second statement timeout)

1. **History:** the NSN's `award_history` rows dated before today, with the training filter applied in SQL
   (verified sources, plus derived rows within 5x of the verified median), the modification suffix stripped from
   the contract number, and `DISTINCT` rows. The result feeds `part_facts`, the cell and the last-5-awards table.
2. **Approved source:** `approved_source_only` on the NSN's most recent real RFQ line (`solicitation_lines` joined
   to `solicitations`, excluding synthetic `SPEZZ` solicitations, latest `issue_date` first).

### 9.3 Page

Inputs: NSN, quantity, landed cost, and the checkbox "I can supply a listed approved source's part". Outputs:
the predicted price and 80% range, the decision with its bid, P(win) and expected profit (or the NO BID reason),
the last award, part type and approved-source status, a win-probability curve (inline SVG, recommended bid
marked), and the last 5 awards. No chart library, no new packages.

## 10. Deployment

- Railway project `affectionate-magic` (the dibbs-bid-copilot project), service `invisible-hand-app-v2`, built from
  `RodrigoAgAz/invisible-hand-app-v2` branch `main` using the repo's `Dockerfile` (Node builds the page, then
  Python runs gunicorn on `$PORT`).
- Variable: `DATABASE_URL = ${{Postgres.DATABASE_URL}}` (the same Postgres; the app only reads).
- Public URL: https://invisible-hand-app-v2-production.up.railway.app
- Every push to `main` redeploys.
- The older service `invisible-hand-app_GROUP2` (a teammate's repo) in the same project is separate and untouched.

## 11. How to rerun or retrain

From `ml/` in the model repo, with `DATABASE_PUBLIC_URL` set in the environment:

```
python v2/export_awards.py      # read-only export to ml/v2/data/awards.csv (git-ignored)
python v2/fit_v2.py             # selection, final table, all test results, v2_model.json, reproduction check
python v2/compare_lgbm.py       # optional: production LightGBM on the same test rows
```

To publish a refit: write the new table into `price_model.py` (60 cells x 99 numbers, 5 decimals) and set
`STRETCH_K`; rerun `fit_v2.py` until the check matches every row; copy `price_model.py` and `bid_rules.py`
unchanged into the app's `model/` folder; push the app's `main`.

Retrain quarterly. When the split moves forward, the newest three months become the new test set.

## 12. Assumptions and known limitations

1. **Assumed costs.** The value backtest uses costs set as a share of the last price, not real supplier quotes.
   The dollar figures show the policy's shape, not real profit.
2. **No competitor reaction.** A win is counted when the bid is under the price that won. In reality other bidders
   may change their price.
3. **Lowest price is not always the award.** DLA can weigh delivery, past performance and small-business status.
4. **The top win-chance band is optimistic** by about 5 points (says 91%, won 86%).
5. **Approved-source data.** The flag comes from the NSN's most recent RFQ on file; it can be missing (null) or
   out of date. The backtest does not apply it.
6. **Small weapon classes.** 1010, 1055 and 5855 have too few test rows to judge.
7. **Not yet tested with real bids.** The next step is to log the app's recommendations next to a real firm's bids,
   costs and outcomes.

## 13. Data handling rules

- The production database is read with SELECT only, in read-only sessions.
- The connection string is never printed, logged or committed. Exported data (`ml/v2/data/`) is git-ignored.
- `ml/dibbs_ml/` and `ml/v1/` are unchanged. Tags: `v1` (previous version), `v2` (this one).

## 14. Files

| File | Role |
|---|---|
| `ml/v2/export_awards.py` | read-only export and production price filter |
| `ml/v2/build_rows.py` | deduplication, strictly-prior features, unit-of-issue filter |
| `ml/v2/fit_v2.py` | split, design and stretch selection, final table, every test result, `v2_model.json`, reproduction check |
| `ml/v2/compare_lgbm.py` | production LightGBM on the same test rows |
| `ml/v2/price_model.py` | packaged model (table and functions), standard library only |
| `ml/v2/bid_rules.py` | packaged decision logic, standard library only |
| `ml/v2/v2_model.json` | record of the fit: design, K, table, splits, every metric |
| `ml/v2/INTEGRATION.md` | how the app uses the two packaged files |
| app `app.py` | Flask routes and the two SQL reads |
| app `frontend/src/BidForm.jsx`, `WinCurve.jsx`, `App.jsx` | the page |
