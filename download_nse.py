from io import BytesIO
from time import sleep
from requests.exceptions import ConnectionError, Timeout
from pathlib import Path

import pandas as pd
import requests

SYMBOLS = {"RELIANCE", "TCS", "INFY", "HDFCBANK", "SBIN"}
START_DATE = "2025-01-01"
END_DATE = "2025-01-31"  # Inclusive
OUTPUT = "nse_daily_prices.csv"

ARCHIVE = "https://nsearchives.nseindia.com/content/cm"
COLUMNS = {
    "TckrSymb": "symbol",
    "OpnPric": "open",
    "HghPric": "high",
    "LwPric": "low",
    "ClsPric": "close",
    "TtlTradgVol": "volume",
}


def download_prices():
    from pathlib import Path

    project_dir = Path(__file__).resolve().parent
    zip_path = (
        project_dir / "bhavcopy"
        / "BhavCopy_NSE_CM_0_0_0_20250101_F_0000.csv.zip"
    )

    if not zip_path.is_file():
        raise SystemExit(f"ZIP file missing: {zip_path}")

    print(f"Reading local file: {zip_path}")
    report = pd.read_csv(
        zip_path, compression="zip", usecols=[*COLUMNS, "SctySrs"]
    )
    prices = report.loc[
        report["SctySrs"].eq("EQ") & report["TckrSymb"].isin(SYMBOLS),
        list(COLUMNS),
    ].rename(columns=COLUMNS)

    if prices.empty:
        raise SystemExit("The report contained no rows for your selected symbols.")

    prices.insert(0, "date", "2025-01-01")
    output = project_dir / "nse_daily_prices.csv"
    prices.sort_values("symbol").to_csv(output, index=False)
    print(f"Saved {len(prices)} rows to {output}")

if __name__ == "__main__":
    download_prices()