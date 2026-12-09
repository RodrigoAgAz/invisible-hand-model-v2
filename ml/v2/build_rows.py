"""v2 step A3: one modelling row per award that has at least one earlier award for the same NSN.

Every feature uses only awards for that NSN dated strictly before the row's award date (no leakage):
  last_price       median unit price on the most recent earlier award date (usually a single award)
  last_price_adj   last_price x PPI(month of this award) / PPI(month of the last award)
  days_since_last  days between the last award and this one
  n_prior          number of earlier awards for the NSN
  last_quantity    median quantity on that most recent earlier award date
  volatility       median absolute log change in price between the NSN's earlier award dates (NaN if only one)
Approved-source facts are per part: missing values are filled with approved_source_only=0, n_approved_sources=1.

PPI: ml/data/ppi.csv with the FSC -> series map of dibbs_ml/inflation.py. The CSV runs Jan 2015 - Aug 2026: months
after Aug 2026 use the Aug 2026 value, months before Jan 2015 use the Jan 2015 value.

Run from ml/:  python v2/build_rows.py   (prints the A3 report)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # ml/, for the FSC -> PPI series map
from dibbs_ml.inflation import DEFAULT_SERIES, FSC_SERIES  # noqa: E402

DATA = Path(__file__).with_name("data") / "awards.csv"
PPI_CSV = Path(__file__).resolve().parents[1] / "data" / "ppi.csv"
WEAPON_FSCS = ["2530", "1005", "1010", "1055", "5855"]


def ppi_table() -> dict[str, pd.Series]:
    """series id -> monthly index (Series indexed by month start)."""
    p = pd.read_csv(PPI_CSV, parse_dates=["date"])
    return {sid: g.set_index("date").value.sort_index() for sid, g in p.groupby("series_id")}


def ppi_at(table: dict, fsc: pd.Series, when: pd.Series) -> np.ndarray:
    """PPI value for each row's FSC series in the month of `when` (clamped to the CSV's first/last month)."""
    out = np.empty(len(fsc))
    month = when.dt.to_period("M").dt.to_timestamp()
    sid = fsc.map(lambda f: FSC_SERIES.get(f, DEFAULT_SERIES))
    for s in sid.unique():
        m = (sid == s).to_numpy()
        series = table[s]
        clamped = month[m].clip(series.index.min(), series.index.max())
        out[m] = series.reindex(series.index.union(clamped.unique())).ffill().loc[clamped].to_numpy()
    return out


def contract_base(c: str) -> str:
    """The same award is sometimes listed with a modification suffix (SPE7L327P0942 and SPE7L327P0942P00001)."""
    c = str(c or "").upper()
    return c[:13] if len(c) == 19 and c[13] == "P" and c[14:].isdigit() else c


def build_rows(awards: pd.DataFrame, report: bool = False) -> pd.DataFrame:
    a = awards.copy()
    a["award_date"] = pd.to_datetime(a.award_date)
    a["fsc"] = a.nsn.str[:4]

    # 1. The same award stored twice (modification suffix) would hand the model its own price as "last price".
    a["cbase"] = a.contract_number.map(contract_base)
    before = len(a)
    a = a.drop_duplicates(["nsn", "cbase", "award_date", "quantity", "unit_price"])
    n_dupes = before - len(a)

    # 2. Strictly-earlier history per NSN: collapse to one entry per (NSN, date), then shift by one date.
    days = (a.groupby(["nsn", "award_date"])
              .agg(day_price=("unit_price", "median"), day_count=("unit_price", "size"), day_qty=("quantity", "median"))
              .reset_index().sort_values(["nsn", "award_date"]))
    g = days.groupby("nsn")
    days["last_price"] = g.day_price.shift(1)
    days["last_date"] = g.award_date.shift(1)
    days["last_quantity"] = g.day_qty.shift(1)
    days["n_prior"] = g.day_count.cumsum() - days.day_count
    days["abs_change"] = np.abs(np.log(days.day_price / days.last_price))  # change INTO this date
    days["volatility"] = days.groupby("nsn").abs_change.transform(lambda s: s.expanding().median().shift(1))
    rows = a.merge(days[["nsn", "award_date", "last_price", "last_date", "last_quantity", "n_prior", "volatility"]],
                   on=["nsn", "award_date"])
    rows = rows[rows.n_prior > 0].copy()
    n_with_prior = len(rows)

    # 3. Inflation-adjusted last price and days since the last award.
    table = ppi_table()
    rows["last_price_adj"] = rows.last_price * (ppi_at(table, rows.fsc, rows.award_date)
                                                / ppi_at(table, rows.fsc, rows.last_date))
    rows["days_since_last"] = (rows.award_date - rows.last_date).dt.days

    # 4. Approved-source facts: fill missing.
    miss_aso = rows.approved_source_only.isna()
    miss_n = rows.n_approved_sources.isna()
    rows["approved_source_only"] = rows.approved_source_only.map(
        lambda v: 0.0 if pd.isna(v) else float(str(v).lower() in ("true", "1", "t")))
    rows["n_approved_sources"] = rows.n_approved_sources.fillna(1).astype(float)

    # 5. Drop likely unit-of-issue errors: price more than 10x or less than 1/10 of the last price.
    ratio = rows.unit_price / rows.last_price
    extreme = (ratio > 10) | (ratio < 0.1)
    rows = rows[~extreme]

    if report:
        print(f"A3. awards after removing {n_dupes:,} duplicate listings of the same award: {before - n_dupes:,}")
        print(f"rows with at least one earlier award for the same NSN: {n_with_prior:,}")
        print(f"approved_source_only missing -> filled 0: {int(miss_aso.sum()):,} ({miss_aso.mean():.1%}); "
              f"n_approved_sources missing -> filled 1: {int(miss_n.sum()):,} ({miss_n.mean():.1%})")
        print(f"dropped, price / last price above 10 or below 0.1: {int(extreme.sum()):,} ({extreme.mean():.1%})")
        print(f"final rows: {len(rows):,}; NSNs {rows.nsn.nunique():,}; "
              f"dates {rows.award_date.min():%Y-%m-%d} .. {rows.award_date.max():%Y-%m-%d}")
        print("final rows per weapon FSC:", {f: int((rows.fsc == f).sum()) for f in WEAPON_FSCS},
              f"| other FSCs: {int((~rows.fsc.isin(WEAPON_FSCS)).sum()):,}")
        print("prior awards per row:", pd.cut(rows.n_prior, [0, 1, 4, np.inf], labels=["1", "2-4", "5+"])
              .value_counts().sort_index().to_dict())
        late = (rows.award_date >= "2026-09-01").sum()
        print(f"rows dated after Aug 2026 (PPI carried forward from Aug 2026): {late:,}; "
              f"rows whose last award is before Jan 2015 (PPI held at Jan 2015): {(rows.last_date < '2015-01-01').sum():,}")
    return rows.reset_index(drop=True)


if __name__ == "__main__":
    build_rows(pd.read_csv(DATA, dtype={"nsn": str, "fsc": str}), report=True)
