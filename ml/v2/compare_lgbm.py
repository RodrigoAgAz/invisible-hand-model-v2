"""v2 step B7: production LightGBM vs baseline, v1 and v2 on the same test rows.

The LightGBM predictions come from production's held-out model (run 6's eval_model: trained on awards up to
2026-06-15, calibrated to 2026-07-15, so before this test window), scored with production's own feature code
(dibbs-bid-copilot .github/v2_export/score_lgbm.py, read-only). Its point prediction is its median quantile.
Nothing is retrained. Rows are matched on (nsn, award date, unit price, quantity); the result is added to
v2_model.json under "lgbm_comparison".

Run from ml/ after fit_v2.py:  python v2/compare_lgbm.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import fit_v2 as F  # noqa: E402

LGBM = HERE / "data" / "lgbm_test_predictions.csv"


def main():
    rec = json.loads(F.OUT.read_text())
    rows = F.build_rows(pd.read_csv(F.DATA, dtype={"nsn": str, "fsc": str}))
    te = rows.award_date > pd.Timestamp(rec["split"]["test"]["from"]) - pd.Timedelta(days=1)
    T = rows[te].reset_index(drop=True)
    y = np.log(T.unit_price.to_numpy())
    log_last = np.log(T.last_price.to_numpy())
    v1_x = [log_last, np.log(T.quantity.to_numpy()), T.approved_source_only.to_numpy(), T.n_approved_sources.to_numpy()]
    preds = {"baseline": log_last,
             "v1": F.V1["intercept"] + sum(F.V1["coefficients"][c] * x for c, x in zip(F.V1["features"], v1_x)),
             "v2": log_last + np.array([rec["cells"][k][49] for k in F.DESIGNS[rec["design"]](T)])}

    lg = pd.read_csv(LGBM, dtype={"nsn": str}, parse_dates=["award_date"])
    key = ["nsn", "award_date", "unit_price", "quantity"]
    lg = lg.drop_duplicates(key, keep=False)
    m = T[key].merge(lg, on=key, how="left")
    ok = m.lgbm_median.notna().to_numpy() & ~m.is_cold.astype("boolean").fillna(False).to_numpy(dtype=bool)
    preds["LightGBM (production, held-out)"] = np.log(m.lgbm_median.to_numpy(dtype=float))
    print(f"test rows {len(T):,}; matched to a LightGBM prediction: {int(ok.sum()):,}")

    groups = {"matched test rows": ok, "all 5 weapon FSCs": ok & T.fsc.isin(F.WEAPON_FSCS).to_numpy(),
              "other FSCs": ok & ~T.fsc.isin(F.WEAPON_FSCS).to_numpy()}
    out = []
    for g, mask in groups.items():
        for name, p in preds.items():
            out.append({"rows": g, "n": int(mask.sum()), "model": name, "MdAPE": round(F.mdape(y[mask], p[mask]), 4),
                        "MAPE": round(F.mape(y[mask], p[mask]), 4), "R2": round(F.r2(y[mask], p[mask]), 3)})
    print(pd.DataFrame(out).to_string(index=False))
    rec["lgbm_comparison"] = {"source": "production run 6 eval_model (train to 2026-06-15, calibrated to 2026-07-15)",
                              "matched_rows": int(ok.sum()), "results": out}
    F.OUT.write_text(json.dumps(rec, indent=2) + "\n")
    print(f"added lgbm_comparison to {F.OUT}")


if __name__ == "__main__":
    main()
