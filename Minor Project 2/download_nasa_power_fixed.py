"""
NASA POWER Weather Downloader -- Fixed Version
Issues fixed:
  1. Date format must be YYYYMMDD as integer (not string with dashes)
  2. Regional API only allows 1 parameter per request -- loop over params
  3. Merge all params into one CSV per state at the end
"""

import os
import time
import requests
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REGIONS = {
    "UP": {
        "lat_min": 23.5, "lat_max": 30.4,
        "lon_min": 77.0, "lon_max": 84.6,
    },
    "MP": {
        "lat_min": 21.0, "lat_max": 26.9,
        "lon_min": 74.0, "lon_max": 82.8,
    },
    "Punjab": {
        "lat_min": 29.3, "lat_max": 32.6,
        "lon_min": 73.8, "lon_max": 76.9,
    },
}

# NASA POWER regional API allows only 1 parameter per request
PARAMS = ["RH2M", "T2M_MAX", "T2M_MIN", "ALLSKY_SFC_SW_DWN"]

NASA_BASE = "https://power.larc.nasa.gov/api/temporal/monthly/regional"

START = 20150101   # integer YYYYMMDD
END   = 20251231


def download_nasa_power():
    print("NASA POWER Weather Download -- Fixed")
    print("="*60)

    for state, cfg in REGIONS.items():
        out_final = os.path.join(BASE_DIR, f"{state.replace(' ', '_')}_weather_RH_Temp_Solar.csv")
        if os.path.exists(out_final):
            print(f"[{state}] Already exists -- skipping.")
            continue

        frames = []
        for param in PARAMS:
            print(f"  [{state}] Downloading {param} ...", end=" ", flush=True)
            url_params = {
                "latitude-min":  cfg["lat_min"],
                "latitude-max":  cfg["lat_max"],
                "longitude-min": cfg["lon_min"],
                "longitude-max": cfg["lon_max"],
                "parameters":    param,
                "community":     "AG",
                "format":        "CSV",
                "start":         START,
                "end":           END,
                "user":          "AgriMultiAgent",
                "header":        "true",
            }
            try:
                r = requests.get(NASA_BASE, params=url_params, timeout=180)
                if r.status_code == 200:
                    # Skip the 9-line NASA header
                    lines = r.text.splitlines()
                    data_start = next(i for i, l in enumerate(lines) if l.startswith("PARAMETER,"))
                    csv_text = "\n".join(lines[data_start:])
                    from io import StringIO
                    df = pd.read_csv(StringIO(csv_text))
                    df["PARAM"] = param
                    frames.append(df)
                    print(f"OK ({len(df)} rows)")
                else:
                    print(f"FAILED HTTP {r.status_code}: {r.text[:200]}")
            except Exception as e:
                print(f"ERROR: {e}")
            time.sleep(3)  # rate limit courtesy

        if frames:
            # Pivot: one row per (YEAR, LAT, LON, MONTH), one col per param
            all_df = pd.concat(frames, ignore_index=True)
            # Melt month columns Jan-Dec into long form
            month_cols = [c for c in all_df.columns
                          if c not in ("PARAMETER", "PARAM", "YEAR", "LAT", "LON", "ANN")]
            melted = all_df.melt(
                id_vars=["PARAM", "YEAR", "LAT", "LON"],
                value_vars=month_cols,
                var_name="MONTH", value_name="VALUE"
            )
            pivoted = melted.pivot_table(
                index=["YEAR", "LAT", "LON", "MONTH"],
                columns="PARAM", values="VALUE"
            ).reset_index()
            pivoted.columns.name = None
            pivoted["STATE"] = state
            pivoted.to_csv(out_final, index=False)
            print(f"\n  Saved: {os.path.basename(out_final)} ({len(pivoted)} rows)")
        else:
            print(f"  [{state}] No data downloaded.")

    print("\nDone!")


if __name__ == "__main__":
    download_nasa_power()
