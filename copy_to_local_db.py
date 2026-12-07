"""
Copy selected stocks and dates from the big NAS database into a small
local SQLite file.

Run:  python copy_to_local_db.py
Output: local_stocks.sqlite (same folder as this script)

The NAS database is only READ. The local file is rebuilt on every run.
"""
import sqlite3
import time
from pathlib import Path

# ----------------------------- SETTINGS -----------------------------------
NAS_PATH = Path(r"\\192.168.1.95\CS-CLASSROOM\intraday_5m.sqlite")
NAS_URI = "file:////192.168.1.95/CS-CLASSROOM/intraday_5m.sqlite?mode=ro&immutable=1"
LOCAL_PATH = Path(__file__).with_name("local_stocks.sqlite")

# Stocks to copy.
STOCKS = ["MCD", "ASND", "BIIB", "BIO", "CELC"]

# Date range to copy. End date is exclusive, so 2025-05-02 includes all of May 1.
START_DATE = "2025-01-01"
END_DATE = "2025-05-02"
# ---------------------------------------------------------------------------


def main():
    if not NAS_PATH.is_file():
        raise FileNotFoundError(
            f"Cannot see {NAS_PATH}. Connect to the NAS using the CS-Students "
            "account in PowerShell first."
        )

    if LOCAL_PATH.exists():
        LOCAL_PATH.unlink()

    # URI mode lets us attach the NAS file read-only.
    local = sqlite3.connect(f"file:{LOCAL_PATH.as_posix()}", uri=True)
    local.execute("""
        CREATE TABLE bars_5m (
            symbol TEXT NOT NULL,
            ts_utc TEXT NOT NULL,
            open   REAL,
            high   REAL,
            low    REAL,
            close  REAL,
            volume REAL,
            PRIMARY KEY (symbol, ts_utc)
        ) WITHOUT ROWID
    """)
    local.execute("ATTACH DATABASE ? AS nas", (NAS_URI,))

    # One combined query = at most one pass over the NAS table
    # (instead of one pass per stock).
    print(f"Copying {len(STOCKS)} stocks from {START_DATE} to {END_DATE}... "
          "this can take a while over the network. Please wait.")
    t0 = time.time()
    marks = ",".join("?" * len(STOCKS))
    cur = local.execute(
        f"""
        INSERT OR IGNORE INTO main.bars_5m
        SELECT symbol, ts_utc, open, high, low, close, volume
        FROM nas.bars_5m
        WHERE symbol IN ({marks}) AND ts_utc >= ? AND ts_utc < ?
        """,
        (*STOCKS, START_DATE, END_DATE),
    )
    local.commit()
    total = cur.rowcount
    print(f"Query finished in {time.time() - t0:.1f}s")

    counts = dict(local.execute(
        "SELECT symbol, COUNT(*) FROM main.bars_5m GROUP BY symbol"
    ).fetchall())
    for sym in STOCKS:
        n = counts.get(sym, 0)
        print(f"  {sym}: {n:,} bars")
        if n == 0:
            print(f"    Warning: no rows found for {sym} in that date range.")

    local.execute("DETACH DATABASE nas")
    local.execute("VACUUM")
    local.close()

    size_mb = LOCAL_PATH.stat().st_size / 1_048_576
    print(f"\nCopied {total:,} rows to {LOCAL_PATH} ({size_mb:.1f} MB)")
    print("In your model, use:")
    print(f'    conn = sqlite3.connect(r"{LOCAL_PATH}")')
    print("Same table (bars_5m) and columns as the NAS database.")


if __name__ == "__main__":
    main()