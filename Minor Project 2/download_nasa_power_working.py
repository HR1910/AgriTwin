"""
NASA POWER Downloader -- Working Version
Uses /daily/point endpoint (confirmed working).
Downloads RH2M, T2M_MAX, T2M_MIN, ALLSKY_SFC_SW_DWN for a grid
of lat/lon points covering UP, MP, Punjab then merges into one CSV per state.
"""

import os
import time
import requests
import pandas as pd
import numpy as np
from io import StringIO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DAILY_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMS    = "RH2M,T2M_MAX,T2M_MIN,ALLSKY_SFC_SW_DWN"
START     = "20150101"
END       = "20231231"

# Grid of representative lat/lon points per state
# (one point per ~major district cluster)
STATE_GRIDS = {
    "UP": [
        (26.8, 80.9, "Lucknow"),
        (27.2, 78.0, "Agra"),
        (25.3, 82.9, "Varanasi"),
        (29.0, 77.7, "Meerut"),
        (26.5, 80.3, "Kanpur"),
        (25.4, 81.8, "Allahabad"),
        (26.8, 83.4, "Gorakhpur"),
        (28.3, 79.4, "Bareilly"),
        (27.9, 78.1, "Aligarh"),
        (28.8, 78.8, "Moradabad"),
    ],
    "MP": [
        (23.3, 77.4, "Bhopal"),
        (22.7, 75.8, "Indore"),
        (23.1, 79.9, "Jabalpur"),
        (26.2, 78.2, "Gwalior"),
        (23.8, 78.7, "Sagar"),
        (24.5, 81.3, "Rewa"),
        (24.6, 80.8, "Satna"),
        (23.2, 75.8, "Ujjain"),
        (22.9, 76.1, "Dewas"),
        (22.9, 77.7, "Hoshangabad"),
    ],
    "Punjab": [
        (30.9, 75.8, "Ludhiana"),
        (31.6, 74.9, "Amritsar"),
        (31.3, 75.6, "Jalandhar"),
        (30.3, 76.4, "Patiala"),
        (30.2, 74.9, "Bathinda"),
        (32.0, 75.4, "Gurdaspur"),
        (31.5, 75.9, "Hoshiarpur"),
        (30.9, 74.6, "Firozpur"),
        (30.2, 75.8, "Sangrur"),
        (30.2, 75.2, "Moga"),
    ],
}


def fetch_point(lat, lon, label):
    """Fetch daily data for one lat/lon point, return DataFrame."""
    try:
        r = requests.get(DAILY_URL, params={
            "parameters": PARAMS,
            "community":  "AG",
            "latitude":   lat,
            "longitude":  lon,
            "format":     "CSV",
            "start":      START,
            "end":        END,
        }, timeout=120)

        if r.status_code != 200:
            print(f"    FAIL HTTP {r.status_code} for {label}")
            return None

        # Skip NASA header (lines until -END HEADER-)
        lines = r.text.splitlines()
        data_start = next(
            (i + 1 for i, l in enumerate(lines) if l.strip() == "-END HEADER-"),
            None
        )
        if data_start is None:
            print(f"    FAIL: No -END HEADER- found for {label}")
            return None

        csv_text = "\n".join(lines[data_start:])
        df = pd.read_csv(StringIO(csv_text))
        df["LAT"]      = lat
        df["LON"]      = lon
        df["DISTRICT"] = label
        return df

    except Exception as e:
        print(f"    ERROR for {label}: {e}")
        return None


def download_all():
    print("NASA POWER -- Daily Point Download (Working Version)")
    print("="*60)
    print(f"Parameters: {PARAMS}")
    print(f"Period:     {START} to {END}")
    print()

    for state, grid in STATE_GRIDS.items():
        out_path = os.path.join(BASE_DIR,
                   f"{state.replace(' ', '_')}_weather_RH_Temp_Solar.csv")
        if os.path.exists(out_path):
            print(f"[{state}] Already exists -- skipping.")
            continue

        print(f"[{state}] Downloading {len(grid)} district points ...")
        frames = []

        for lat, lon, label in grid:
            print(f"  -> {label} ({lat}, {lon}) ...", end=" ", flush=True)
            df = fetch_point(lat, lon, label)
            if df is not None:
                frames.append(df)
                print(f"OK ({len(df)} days)")
            time.sleep(1.5)  # rate limit

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            combined["STATE"] = state

            # Convert DOY + YEAR to a date column
            combined["DATE"] = pd.to_datetime(
                combined["YEAR"].astype(str) + combined["DOY"].astype(str).str.zfill(3),
                format="%Y%j"
            )
            combined["MONTH"] = combined["DATE"].dt.month
            combined["MONTH_NAME"] = combined["DATE"].dt.strftime("%b")

            # Replace -999 (missing) with NaN
            for col in ["RH2M", "T2M_MAX", "T2M_MIN", "ALLSKY_SFC_SW_DWN"]:
                if col in combined.columns:
                    combined[col] = combined[col].replace(-999, np.nan)

            # Also save monthly aggregated version
            monthly = combined.groupby(
                ["STATE", "DISTRICT", "YEAR", "MONTH", "MONTH_NAME", "LAT", "LON"]
            ).agg(
                RH2M_mean          = ("RH2M",           "mean"),
                T2M_MAX_mean       = ("T2M_MAX",        "mean"),
                T2M_MIN_mean       = ("T2M_MIN",        "mean"),
                ALLSKY_SFC_SW_DWN_mean = ("ALLSKY_SFC_SW_DWN", "mean"),
            ).reset_index().round(3)

            combined.to_csv(out_path, index=False)
            monthly_path = out_path.replace(".csv", "_monthly_agg.csv")
            monthly.to_csv(monthly_path, index=False)

            print(f"\n  Saved: {os.path.basename(out_path)} ({len(combined):,} daily rows)")
            print(f"  Saved: {os.path.basename(monthly_path)} ({len(monthly):,} monthly rows)")
            print(f"  Columns: {list(combined.columns)}")
            print()
        else:
            print(f"  [{state}] No data downloaded.\n")

    print("Done!")


if __name__ == "__main__":
    download_all()
