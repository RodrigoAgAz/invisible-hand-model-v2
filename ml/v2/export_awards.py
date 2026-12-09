"""v2 step A1-A2: read the real DIBBS award history from the production database (SELECT only) into
ml/v2/data/awards.csv.

The connection string comes from the DATABASE_PUBLIC_URL environment variable and is never printed.
The session is read-only (default_transaction_read_only + SET TRANSACTION READ ONLY).

Price filter: the same one production training uses (dibbs-bid-copilot backend/app/services/data_quality.py):
    keep every row from a verified source (RFQ-PDF procurement history, award PDF);
    keep a derived row (award listing, record page: contract total / quantity) only if its unit price is
    within 5x of the median verified price for the same NSN; drop the rest.

Run from ml/:  python v2/export_awards.py
"""
import os
import sys
from pathlib import Path

import pandas as pd
import psycopg

OUT = Path(__file__).with_name("data") / "awards.csv"
VERIFIED = ("rfq_pdf_history", "award_pdf")
MAX_RATIO = 5.0
TABLES = ("award_history", "solicitation_lines", "solicitations", "approved_sources")


def connect():
    url = os.environ.get("DATABASE_PUBLIC_URL", "")
    if not url:
        sys.exit("Set the DATABASE_PUBLIC_URL environment variable first.")
    url = url.replace("postgresql+psycopg://", "postgresql://", 1)
    try:
        return psycopg.connect(url, connect_timeout=15, options="-c default_transaction_read_only=on")
    except psycopg.Error as exc:  # never echo the connection string
        sys.exit(f"Could not connect to the database ({type(exc).__name__}).")


def query(cur, sql):
    cur.execute(sql)
    return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])


def main():
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SET TRANSACTION READ ONLY")

        print("A1. Schema")
        for t in TABLES:
            cols = query(cur, "SELECT column_name, data_type FROM information_schema.columns "
                              f"WHERE table_name = '{t}' ORDER BY ordinal_position")
            n = query(cur, f"SELECT count(*) AS n FROM {t}").n[0]
            print(f"\n{t}: {n:,} rows")
            print("  " + ", ".join(f"{c} ({d})" for c, d in cols.itertuples(index=False)))

        awards = query(cur, """
            SELECT nsn, substr(nsn, 1, 4) AS fsc, award_date, contract_number, unit_price, quantity, source
            FROM award_history
            WHERE source <> 'synthetic' AND unit_price > 0 AND quantity > 0""")
        # Approved-source facts are per part (NSN), not per award: award rows from the PDF history carry no
        # solicitation number. approved_source_only = the flag on the NSN's most recent RFQ line;
        # n_approved_sources = distinct approved CAGE codes listed for the NSN.
        aso = query(cur, """
            SELECT DISTINCT ON (l.nsn) l.nsn, l.approved_source_only
            FROM solicitation_lines l JOIN solicitations s ON s.id = l.solicitation_id
            WHERE s.solicitation_number NOT LIKE 'SPEZZ%'
            ORDER BY l.nsn, s.issue_date DESC NULLS LAST, s.id DESC""")
        nsrc = query(cur, "SELECT nsn, count(DISTINCT cage_code) AS n_approved_sources "
                          "FROM approved_sources GROUP BY nsn")
        by_source_all = query(cur, "SELECT source, count(*) AS rows FROM award_history GROUP BY source ORDER BY 2 DESC")

    print("\nA1. award_history rows per source (all rows, before any filter)")
    print(by_source_all.to_string(index=False))

    # Production price filter (see module docstring)
    verified = awards[awards.source.isin(VERIFIED)]
    derived = awards[~awards.source.isin(VERIFIED)]
    med = verified.groupby("nsn").unit_price.median()
    ratio = derived.unit_price / derived.nsn.map(med)
    keep = ratio.between(1 / MAX_RATIO, MAX_RATIO)
    print(f"\nFilter: {len(verified):,} verified rows kept; derived rows: {int(keep.sum()):,} kept, "
          f"{int((~keep).sum()):,} quarantined")
    df = pd.concat([verified, derived[keep]])

    df = df.merge(aso, on="nsn", how="left").merge(nsrc, on="nsn", how="left")
    df["award_date"] = pd.to_datetime(df.award_date)
    df = df.sort_values(["nsn", "award_date"])
    OUT.parent.mkdir(exist_ok=True)
    df[["nsn", "fsc", "award_date", "contract_number", "unit_price", "quantity", "source",
        "approved_source_only", "n_approved_sources"]].to_csv(OUT, index=False)

    print(f"\nA2. Wrote {OUT} (git-ignored)")
    print(f"rows {len(df):,}; NSNs {df.nsn.nunique():,}; award dates {df.award_date.min():%Y-%m-%d} .. "
          f"{df.award_date.max():%Y-%m-%d}")
    print("rows per source:", df.source.value_counts().to_dict())
    print(f"missing approved_source_only: {df.approved_source_only.isna().mean():.1%}; "
          f"missing n_approved_sources: {df.n_approved_sources.isna().mean():.1%}")
    weapons = ["2530", "1005", "1010", "1055", "5855"]
    print("rows per weapon FSC:", {f: int((df.fsc == f).sum()) for f in weapons},
          f"| all other FSCs: {int((~df.fsc.isin(weapons)).sum()):,}")


if __name__ == "__main__":
    main()
