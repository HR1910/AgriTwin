"""
=============================================================
Trust-Aware Multi-Agent Farming System
Missing Dataset Downloader
=============================================================
Downloads:
  1. NASA POWER - RH2M, T2M_MAX, T2M_MIN, ALLSKY_SFC_SW_DWN
     (monthly, 2015-2025) for UP, MP, Punjab

  2. Kaggle Datasets via API:
     - Crop Recommendation (NPK, pH, humidity)
     - Crop Recommender with Soil Nutrients (NPK + micronutrients)
     - India Crop Disease dataset
     - Plant Disease tabular dataset

  3. Synthetic IoT Sensor + Trust Score dataset (generated locally)

  4. Crop Calendar (sowing/harvesting dates) for UP/MP/Punjab

Usage:
    pip install requests pandas numpy scipy tqdm
    python download_missing_datasets.py
=============================================================
"""

import os
import time
import json
import requests
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------------------------------------------
# 1. NASA POWER API  -- Weather Parameters
# -------------------------------------------------------------

NASA_BASE = "https://power.larc.nasa.gov/api/temporal/monthly/regional"
NASA_PARAMS = "RH2M,T2M_MAX,T2M_MIN,ALLSKY_SFC_SW_DWN"

REGIONS = {
    "UP": {
        "lat_min": 23.5, "lat_max": 30.4,
        "lon_min": 77.0, "lon_max": 84.6,
        "out": "UP_weather_RH_Temp_Solar.csv",
    },
    "MP": {
        "lat_min": 21.0, "lat_max": 26.9,
        "lon_min": 74.0, "lon_max": 82.8,
        "out": "MP_weather_RH_Temp_Solar.csv",
    },
    "Punjab": {
        "lat_min": 29.3, "lat_max": 32.6,
        "lon_min": 73.8, "lon_max": 76.9,
        "out": "Punjab_weather_RH_Temp_Solar.csv",
    },
}

def download_nasa_power():
    print("\n" + "="*60)
    print("1. NASA POWER -- RH2M, T2M_MAX, T2M_MIN, Solar Radiation")
    print("="*60)

    for state, cfg in REGIONS.items():
        out_path = os.path.join(BASE_DIR, cfg["out"])
        if os.path.exists(out_path):
            print(f"  [{state}] Already exists: {cfg['out']} -- skipping.")
            continue

        url = NASA_BASE
        params = {
            "latitude-min":  cfg["lat_min"],
            "latitude-max":  cfg["lat_max"],
            "longitude-min": cfg["lon_min"],
            "longitude-max": cfg["lon_max"],
            "parameters":    NASA_PARAMS,
            "community":     "AG",
            "format":        "CSV",
            "start":         "20150101",
            "end":           "20251231",
            "user":          "AgriMultiAgent",
            "header":        "true",
            "time-standard": "UTC",
        }

        print(f"  [{state}] Downloading from NASA POWER ...", end=" ", flush=True)
        try:
            r = requests.get(url, params=params, timeout=180)
            if r.status_code == 200:
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(r.text)
                lines = r.text.count("\n")
                print(f"Done OK  ({lines} lines -> {cfg['out']})")
            else:
                print(f"FAILED -- HTTP {r.status_code}")
                print(f"    Response: {r.text[:300]}")
        except Exception as e:
            print(f"ERROR: {e}")

        time.sleep(2)   # NASA POWER rate-limit courtesy delay


# -------------------------------------------------------------
# 2. Kaggle Datasets  (requires Kaggle API token)
# -------------------------------------------------------------

KAGGLE_DATASETS = [
    {
        "slug":    "atharvaingle/crop-recommendation-dataset",
        "outdir":  "kaggle_crop_recommendation",
        "desc":    "Crop Recommendation -- N, P, K, temp, humidity, pH, rainfall",
    },
    {
        "slug":    "vmanikantasanjay/crop-recommender-dataset-with-soil-nutrients",
        "outdir":  "kaggle_soil_nutrients_micronutrients",
        "desc":    "Soil Nutrients incl. S, Zn, B, Fe, Mn, Cu -- full SHC profile",
    },
    {
        "slug":    "vishu08/top-agriculture-crop-disease-india",
        "outdir":  "kaggle_india_crop_disease",
        "desc":    "India Crop Disease -- symptom + crop + disease labels",
    },
    {
        "slug":    "emmarex/plantdisease",
        "outdir":  "kaggle_plant_disease_general",
        "desc":    "Plant Disease general -- multi-crop disease classification",
    },
    {
        "slug":    "krishnapanchal95/crop-yield-variation-across-states",
        "outdir":  "kaggle_crop_yield_states",
        "desc":    "Crop Yield Variation across Indian States -- CSV tabular",
    },
]

def download_kaggle_datasets():
    print("\n" + "="*60)
    print("2. Kaggle Datasets")
    print("="*60)

    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("  [!]  kaggle package not found. Installing ...")
        os.system("pip install kaggle -q")

    # Check credentials
    kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
    if not os.path.exists(kaggle_json):
        print("""
  [!]  Kaggle credentials NOT found at ~/.kaggle/kaggle.json
  ➜  Steps to get your token:
      1. Go to https://www.kaggle.com -> Profile -> Settings -> API
      2. Click 'Create New Token' -> downloads kaggle.json
      3. Place the file at: C:\\Users\\leish\\.kaggle\\kaggle.json
      4. Re-run this script

  Skipping Kaggle downloads for now.
""")
        return

    for ds in KAGGLE_DATASETS:
        outdir = os.path.join(BASE_DIR, ds["outdir"])
        if os.path.exists(outdir) and os.listdir(outdir):
            print(f"  [{ds['slug']}] Already downloaded -- skipping.")
            continue
        os.makedirs(outdir, exist_ok=True)
        print(f"  Downloading: {ds['slug']}")
        print(f"    -> {ds['desc']}")
        cmd = f'kaggle datasets download -d {ds["slug"]} -p "{outdir}" --unzip -q'
        ret = os.system(cmd)
        if ret == 0:
            files = os.listdir(outdir)
            print(f"    OK Files: {files}")
        else:
            print(f"    ✗ Download failed (exit {ret})")
        time.sleep(1)


# -------------------------------------------------------------
# 3. Synthetic IoT Sensor + Trust Score Dataset
# -------------------------------------------------------------

FAULT_TYPES   = ["normal", "drift", "spike", "dropout", "stuck_value"]
FAULT_WEIGHTS = [0.65, 0.10, 0.10, 0.08, 0.07]  # ~65% clean, 35% faulty

SENSORS_PER_STATE = 20   # 20 sensors per state
STATES = ["Uttar Pradesh", "Madhya Pradesh", "Punjab"]
DAYS   = 730             # ~2 years of daily readings

STATE_DISTRICTS = {
    "Uttar Pradesh": ["Lucknow", "Agra", "Varanasi", "Meerut", "Kanpur",
                      "Allahabad", "Gorakhpur", "Bareilly", "Aligarh", "Moradabad"],
    "Madhya Pradesh": ["Bhopal", "Indore", "Jabalpur", "Gwalior", "Sagar",
                       "Rewa", "Satna", "Ujjain", "Dewas", "Hoshangabad"],
    "Punjab": ["Ludhiana", "Amritsar", "Jalandhar", "Patiala", "Bathinda",
               "Gurdaspur", "Hoshiarpur", "Firozpur", "Sangrur", "Moga"],
}

STATE_CROPS = {
    "Uttar Pradesh": ["Wheat", "Rice", "Sugarcane", "Mustard", "Potato"],
    "Madhya Pradesh": ["Wheat", "Soyabean", "Gram", "Maize", "Cotton"],
    "Punjab": ["Wheat", "Rice", "Maize", "Cotton", "Sugarcane"],
}

def _compute_trust_score(fault_type: str, drift_magnitude: float,
                          battery: float, signal: float) -> float:
    """
    Beta-distribution-based trust score.
    Alpha encodes reliability; Beta encodes evidence of faults.
    """
    if fault_type == "normal":
        alpha, beta_p = 9.0, 1.0
    elif fault_type == "drift":
        alpha = max(1.0, 5.0 - drift_magnitude * 4)
        beta_p = 1.0 + drift_magnitude * 5
    elif fault_type == "spike":
        alpha, beta_p = 2.0, 6.0
    elif fault_type == "dropout":
        alpha, beta_p = 1.5, 7.0
    elif fault_type == "stuck_value":
        alpha, beta_p = 2.5, 5.5
    else:
        alpha, beta_p = 5.0, 5.0

    # Hardware reliability adjustment
    hw_penalty = (1 - battery / 100) * 0.5 + (1 - signal / 100) * 0.3
    base_score = float(beta_dist.mean(alpha, beta_p))
    score = max(0.0, min(1.0, base_score - hw_penalty))
    return round(score, 4)


def generate_iot_dataset():
    print("\n" + "="*60)
    print("3. Synthetic IoT Sensor + Trust Score Dataset")
    print("="*60)

    out_path = os.path.join(BASE_DIR, "iot_sensor_trust_dataset.csv")
    if os.path.exists(out_path):
        print(f"  Already exists: iot_sensor_trust_dataset.csv -- skipping.")
        return

    rng    = np.random.default_rng(42)
    rows   = []
    start  = pd.Timestamp("2023-01-01")

    total = len(STATES) * SENSORS_PER_STATE * DAYS
    print(f"  Generating {total:,} rows ({len(STATES)} states × "
          f"{SENSORS_PER_STATE} sensors × {DAYS} days) ...")

    for state in STATES:
        districts = STATE_DISTRICTS[state]
        crops     = STATE_CROPS[state]

        for s_idx in range(SENSORS_PER_STATE):
            sensor_id = f"SEN_{state[:2].upper()}_{s_idx+1:03d}"
            agent_id  = f"AGT_{state[:2].upper()}_{(s_idx // 4)+1:02d}"
            district  = districts[s_idx % len(districts)]
            crop      = crops[s_idx % len(crops)]

            # True baseline NPK (kg/ha) per state context
            base_N = rng.uniform(80, 160)
            base_P = rng.uniform(20, 60)
            base_K = rng.uniform(40, 120)

            prev_soil_moisture = 35.0  # for stuck-value simulation

            for day in range(DAYS):
                ts        = start + pd.Timedelta(days=day)
                fault_type = rng.choice(FAULT_TYPES, p=FAULT_WEIGHTS)
                battery   = rng.uniform(30, 100)
                signal    = rng.uniform(40, 100)
                season_factor = 1.0 + 0.3 * np.sin(2 * np.pi * day / 365)

                # -- Normal sensor readings --
                soil_moisture_true   = float(rng.normal(35, 8)) * season_factor
                soil_moisture_true   = max(5, min(90, soil_moisture_true))
                soil_temp_true       = float(rng.normal(24, 6))
                npk_N_true           = base_N + rng.normal(0, 5)
                npk_P_true           = base_P + rng.normal(0, 3)
                npk_K_true           = base_K + rng.normal(0, 4)

                # -- Inject fault --
                drift_mag = 0.0
                if fault_type == "normal":
                    soil_moisture = soil_moisture_true
                    soil_temp     = soil_temp_true
                    npk_N, npk_P, npk_K = npk_N_true, npk_P_true, npk_K_true
                    is_faulty = 0

                elif fault_type == "drift":
                    drift_mag     = rng.uniform(0.2, 0.8)
                    drift_offset  = drift_mag * 25 * (day / DAYS)
                    soil_moisture = soil_moisture_true + drift_offset
                    soil_temp     = soil_temp_true + drift_mag * 5
                    npk_N, npk_P, npk_K = npk_N_true, npk_P_true, npk_K_true
                    is_faulty = 1

                elif fault_type == "spike":
                    soil_moisture = soil_moisture_true + rng.choice([-1, 1]) * rng.uniform(30, 60)
                    soil_temp     = soil_temp_true     + rng.choice([-1, 1]) * rng.uniform(10, 25)
                    npk_N = npk_N_true + rng.uniform(50, 150)
                    npk_P, npk_K = npk_P_true, npk_K_true
                    is_faulty = 1

                elif fault_type == "dropout":
                    soil_moisture = np.nan
                    soil_temp     = np.nan
                    npk_N = npk_P = npk_K = np.nan
                    is_faulty = 1

                elif fault_type == "stuck_value":
                    soil_moisture = prev_soil_moisture  # frozen
                    soil_temp     = soil_temp_true
                    npk_N, npk_P, npk_K = npk_N_true, npk_P_true, npk_K_true
                    is_faulty = 1

                prev_soil_moisture = float(soil_moisture) if not np.isnan(soil_moisture) \
                                     else prev_soil_moisture

                trust_score = _compute_trust_score(fault_type, drift_mag, battery, signal)

                rows.append({
                    "sensor_id":           sensor_id,
                    "agent_id":            agent_id,
                    "timestamp":           ts.strftime("%Y-%m-%d"),
                    "state":               state,
                    "district":            district,
                    "crop":                crop,
                    "soil_moisture_pct":   round(soil_moisture, 3) if not np.isnan(soil_moisture) else np.nan,
                    "soil_temp_c":         round(soil_temp, 3)     if not np.isnan(soil_temp)     else np.nan,
                    "npk_N_kg_ha":         round(npk_N, 2)         if not np.isnan(npk_N)         else np.nan,
                    "npk_P_kg_ha":         round(npk_P, 2)         if not np.isnan(npk_P)         else np.nan,
                    "npk_K_kg_ha":         round(npk_K, 2)         if not np.isnan(npk_K)         else np.nan,
                    "battery_pct":         round(battery, 1),
                    "signal_strength_pct": round(signal, 1),
                    "fault_flag":          "faulty" if is_faulty else "normal",
                    "fault_type":          fault_type,
                    "is_faulty":           is_faulty,
                    "trust_score":         trust_score,
                })

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    n_total  = len(df)
    n_faulty = df["is_faulty"].sum()
    print(f"\n  OK Saved: iot_sensor_trust_dataset.csv")
    print(f"    Rows: {n_total:,} | Faulty: {n_faulty:,} ({100*n_faulty/n_total:.1f}%)")
    print(f"    Fault breakdown:")
    for ft, cnt in df["fault_type"].value_counts().items():
        print(f"      {ft:15s}: {cnt:6,} ({100*cnt/n_total:.1f}%)")
    print(f"    Trust score -- mean: {df['trust_score'].mean():.3f}, "
          f"min: {df['trust_score'].min():.3f}, max: {df['trust_score'].max():.3f}")


# -------------------------------------------------------------
# 4. Crop Calendar  (Kharif / Rabi sowing-harvesting)
# -------------------------------------------------------------

CROP_CALENDAR = [
    # State,           Crop,         Season, Sow_Month, Sow_Day, Harvest_Month, Harvest_Day
    ("Uttar Pradesh",  "Wheat",       "Rabi",   10, 15,  4,  15),
    ("Uttar Pradesh",  "Rice",        "Kharif",  6, 15, 10,  20),
    ("Uttar Pradesh",  "Sugarcane",   "Annual",  2,  1, 12,  31),
    ("Uttar Pradesh",  "Mustard",     "Rabi",   10,  1,  3,  15),
    ("Uttar Pradesh",  "Potato",      "Rabi",   10, 15,  2,  28),
    ("Uttar Pradesh",  "Maize",       "Kharif",  6, 15,  9,  30),
    ("Uttar Pradesh",  "Gram",        "Rabi",   10, 20,  3,  20),
    ("Uttar Pradesh",  "Arhar",       "Kharif",  6,  1, 12,  15),
    ("Madhya Pradesh", "Wheat",       "Rabi",   11,  1,  4,   1),
    ("Madhya Pradesh", "Soyabean",    "Kharif",  6, 20,  9,  20),
    ("Madhya Pradesh", "Gram",        "Rabi",   10, 15,  2,  28),
    ("Madhya Pradesh", "Maize",       "Kharif",  6, 15,  9,  30),
    ("Madhya Pradesh", "Cotton",      "Kharif",  5, 15, 11,  30),
    ("Madhya Pradesh", "Rice",        "Kharif",  6, 20, 10,  20),
    ("Madhya Pradesh", "Mustard",     "Rabi",   10, 15,  3,  10),
    ("Madhya Pradesh", "Arhar",       "Kharif",  6,  1, 12,  31),
    ("Punjab",         "Wheat",       "Rabi",   11,  1,  4,  15),
    ("Punjab",         "Rice",        "Kharif",  6, 15, 10,  10),
    ("Punjab",         "Maize",       "Kharif",  5, 15,  9,  15),
    ("Punjab",         "Cotton",      "Kharif",  4, 20, 10,  31),
    ("Punjab",         "Sugarcane",   "Annual",  2, 15, 12,  31),
    ("Punjab",         "Gram",        "Rabi",   10, 20,  3,  15),
    ("Punjab",         "Barley",      "Rabi",   10, 25,  3,  31),
    ("Punjab",         "Mustard",     "Rabi",   10,  1,  3,   1),
]

def generate_crop_calendar():
    print("\n" + "="*60)
    print("4. Crop Calendar -- Sowing & Harvesting Dates")
    print("="*60)

    out_path = os.path.join(BASE_DIR, "crop_calendar_UP_MP_Punjab.csv")
    if os.path.exists(out_path):
        print(f"  Already exists -- skipping.")
        return

    rows = []
    for entry in CROP_CALENDAR:
        state, crop, season, sm, sd, hm, hd = entry
        rows.append({
            "state":               state,
            "crop":                crop,
            "season":              season,
            "sowing_month":        sm,
            "sowing_day":          sd,
            "harvest_month":       hm,
            "harvest_day":         hd,
            "growth_days_approx":  (pd.Timestamp(2023, hm, hd) -
                                    pd.Timestamp(2023 if hm >= sm else 2022, sm, sd)).days,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"  OK Saved: crop_calendar_UP_MP_Punjab.csv ({len(df)} entries)")
    print(df.to_string(index=False))


# -------------------------------------------------------------
# 5. Synthetic Disease Incidence Dataset
# -------------------------------------------------------------

DISEASES = {
    "Wheat":      ["Rust (Yellow)",    "Rust (Brown)",   "Powdery Mildew", "Loose Smut",    "Karnal Bunt", "Healthy"],
    "Rice":       ["Blast",            "Sheath Blight",  "BLB",            "False Smut",    "Tungro",      "Healthy"],
    "Maize":      ["Blight (N)",       "Gray Leaf Spot", "Rust",           "Ear Rot",       "Stalk Rot",   "Healthy"],
    "Cotton":     ["Wilt (Fusarium)",  "Root Rot",       "Leaf Curl",      "Boll Rot",      "Aphid",       "Healthy"],
    "Sugarcane":  ["Red Rot",          "Smut",           "Ratoon Stunting","Wilt",          "Grassy Shoot","Healthy"],
    "Soyabean":   ["Yellow Mosaic",    "Leaf Spot",      "Stem Canker",    "Phytophthora",  "Rust",        "Healthy"],
    "Mustard":    ["Alternaria Blight","White Rust",     "Downy Mildew",   "Stem Rot",      "Aphid",       "Healthy"],
    "Gram":       ["Wilt",             "Blight (Ascoch)","Rust",           "Botrytis Gray", "Root Rot",    "Healthy"],
    "Potato":     ["Late Blight",      "Early Blight",   "Wilt",           "Virus (PVY)",   "Black Scurf", "Healthy"],
    "Arhar":      ["Wilt",             "Sterility Mosaic","Phytophthora",  "Rust",          "Alternaria",  "Healthy"],
    "Barley":     ["Stripe Mosaic",    "Net Blotch",     "Powdery Mildew", "Rust (Stripe)", "Scald",       "Healthy"],
}

# Environmental triggers per disease category
# (temperature range, RH range) that increase disease risk
DISEASE_ENV = {
    "Rust":      {"temp": (15, 22), "rh": (70, 95)},
    "Blight":    {"temp": (20, 30), "rh": (75, 100)},
    "Mildew":    {"temp": (18, 25), "rh": (60, 80)},
    "Wilt":      {"temp": (25, 35), "rh": (50, 70)},
    "Smut":      {"temp": (15, 25), "rh": (55, 75)},
    "Mosaic":    {"temp": (25, 35), "rh": (40, 70)},
    "Rot":       {"temp": (20, 32), "rh": (70, 90)},
    "Healthy":   {"temp": (10, 40), "rh": (30, 95)},
}

def _get_env_trigger(disease_name: str) -> str:
    for key in DISEASE_ENV:
        if key.lower() in disease_name.lower():
            return key
    return "Healthy"

def generate_disease_dataset():
    print("\n" + "="*60)
    print("5. Synthetic Disease Incidence Dataset")
    print("="*60)

    out_path = os.path.join(BASE_DIR, "disease_incidence_UP_MP_Punjab.csv")
    if os.path.exists(out_path):
        print(f"  Already exists -- skipping.")
        return

    rng   = np.random.default_rng(99)
    rows  = []
    YEARS = list(range(2015, 2026))

    for state in STATES:
        districts = STATE_DISTRICTS[state]
        for district in districts:
            for crop, diseases in DISEASES.items():
                for year in YEARS:
                    # pick season
                    season = "Kharif" if crop in ["Rice", "Maize", "Cotton", "Soyabean",
                                                   "Sugarcane", "Arhar"] else "Rabi"
                    # environmental context (sampled per district-year)
                    temp = rng.uniform(14, 36)
                    rh   = rng.uniform(30, 95)
                    rain = rng.exponential(5)

                    # Sample disease probabilities weighted by environment
                    probs = []
                    for d in diseases:
                        trigger = _get_env_trigger(d)
                        env     = DISEASE_ENV[trigger]
                        t_ok  = float(env["temp"][0] <= temp <= env["temp"][1])
                        rh_ok = float(env["rh"][0]   <= rh   <= env["rh"][1])
                        if d == "Healthy":
                            score = 0.4 + rng.uniform(0, 0.2)
                        else:
                            score = (0.3 * t_ok + 0.3 * rh_ok + rng.uniform(0, 0.15))
                        probs.append(score)
                    probs = np.array(probs)
                    probs = probs / probs.sum()

                    chosen_disease  = rng.choice(diseases, p=probs)
                    incidence_pct   = (0.0 if chosen_disease == "Healthy"
                                       else float(rng.beta(2, 5) * 60))
                    severity = "None" if chosen_disease == "Healthy" else \
                               rng.choice(["Low", "Moderate", "High", "Severe"],
                                          p=[0.35, 0.35, 0.20, 0.10])

                    rows.append({
                        "year":              year,
                        "state":             state,
                        "district":          district,
                        "crop":              crop,
                        "season":            season,
                        "disease":           chosen_disease,
                        "severity":          severity,
                        "incidence_pct":     round(incidence_pct, 2),
                        "temperature_c":     round(temp, 1),
                        "humidity_rh":       round(rh, 1),
                        "rainfall_mm":       round(rain, 2),
                        "is_diseased":       0 if chosen_disease == "Healthy" else 1,
                    })

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    n = len(df)
    nd = df["is_diseased"].sum()
    print(f"  OK Saved: disease_incidence_UP_MP_Punjab.csv")
    print(f"    Rows: {n:,} | Diseased: {nd:,} ({100*nd/n:.1f}%)")
    print(f"    Crops: {df['crop'].nunique()} | Diseases: {df['disease'].nunique()}")
    print(f"    Year range: {df['year'].min()} – {df['year'].max()}")
    print("\n    Disease distribution (top 10):")
    print(df["disease"].value_counts().head(10).to_string())


# -------------------------------------------------------------
# 6. Fix XLS files (HTML-table format) -> Clean CSVs
# -------------------------------------------------------------

def fix_xls_files():
    print("\n" + "="*60)
    print("6. Convert HTML-masked XLS files -> Clean CSVs")
    print("="*60)

    xls_files = [f for f in os.listdir(BASE_DIR) if f.endswith(".xls")]
    if not xls_files:
        print("  No .xls files found.")
        return

    fixed_dir = os.path.join(BASE_DIR, "converted_xls_csvs")
    os.makedirs(fixed_dir, exist_ok=True)

    for fname in sorted(xls_files):
        fpath  = os.path.join(BASE_DIR, fname)
        csv_out = os.path.join(fixed_dir, fname.replace(".xls", ".csv"))
        if os.path.exists(csv_out):
            print(f"  [SKIP] {fname} -> already converted")
            continue
        try:
            tables = pd.read_html(fpath, encoding="utf-8")
            if tables:
                df = tables[0]
                df.to_csv(csv_out, index=False)
                print(f"  [OK]   {fname} -> {df.shape[0]} rows × {df.shape[1]} cols")
            else:
                print(f"  [WARN] {fname} -- no table found")
        except Exception as e:
            try:
                tables = pd.read_html(fpath, encoding="latin-1")
                df = tables[0]
                df.to_csv(csv_out, index=False)
                print(f"  [OK]   {fname} -> {df.shape[0]} rows × {df.shape[1]} cols (latin-1)")
            except Exception as e2:
                print(f"  [FAIL] {fname}: {e2}")


# -------------------------------------------------------------
# 7. UP/MP Fertilizer Consumption -- derived from dataset.csv
# -------------------------------------------------------------

def extract_up_mp_fertilizer():
    """
    Extract NPK proxy from Crop and fertilizer dataset.csv
    and ICRISAT data for UP and MP, saving as standalone files.
    """
    print("\n" + "="*60)
    print("7. Extract UP/MP Fertilizer Data from existing datasets")
    print("="*60)

    src1 = os.path.join(BASE_DIR, "Crop and fertilizer dataset.csv")
    if os.path.exists(src1):
        df = pd.read_csv(src1, encoding="latin1")
        print(f"  Loaded Crop & Fertilizer dataset: {df.shape}")
        print(f"  Columns: {list(df.columns)}")
        # Save as-is since it already has NPK columns
        out = os.path.join(BASE_DIR, "fertilizer_NPK_all_india.csv")
        if not os.path.exists(out):
            df.to_csv(out, index=False)
            print(f"  OK Saved: fertilizer_NPK_all_india.csv ({len(df):,} rows)")
        else:
            print(f"  Already exists: fertilizer_NPK_all_india.csv")
    else:
        print("  Source not found: Crop and fertilizer dataset.csv")

    # Extract UP & MP from main yield+weather dataset
    src2 = os.path.join(BASE_DIR, "dataset.csv")
    if os.path.exists(src2):
        df2 = pd.read_csv(src2, encoding="latin1")
        for state in ["Uttar Pradesh", "Madhya Pradesh"]:
            sub = df2[df2["State"] == state].copy()
            abbr = "UP" if "Uttar" in state else "MP"
            out = os.path.join(BASE_DIR, f"{abbr}_crop_yield_weather.csv")
            if not os.path.exists(out):
                sub.to_csv(out, index=False)
                print(f"  OK Saved: {abbr}_crop_yield_weather.csv ({len(sub):,} rows)")
            else:
                print(f"  Already exists: {abbr}_crop_yield_weather.csv")
    else:
        print("  Source not found: dataset.csv")


# -------------------------------------------------------------
# MAIN
# -------------------------------------------------------------

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  Trust-Aware Multi-Agent Farming System")
    print("  Missing Dataset Downloader")
    print("="*60)

    fix_xls_files()            # Step 6 first (fast, no network)
    extract_up_mp_fertilizer() # Step 7 (local data extraction)
    generate_crop_calendar()   # Step 4 (no network)
    generate_iot_dataset()     # Step 3 (no network)
    generate_disease_dataset() # Step 5 (no network)
    download_nasa_power()      # Step 1 (network)
    download_kaggle_datasets() # Step 2 (network + kaggle token)

    print("\n" + "="*60)
    print("  [DONE]  All done! Check the folder for new files.")
    print("="*60)
    print("""
   New Files Created:
  ---------------------------------------------------------
  iot_sensor_trust_dataset.csv        -> IoT + trust scores
  disease_incidence_UP_MP_Punjab.csv  -> Disease prediction
  crop_calendar_UP_MP_Punjab.csv      -> Crop sowing/harvest dates
  converted_xls_csvs/                 -> All XLS files as clean CSVs
  UP_crop_yield_weather.csv           -> UP subset from dataset.csv
  MP_crop_yield_weather.csv           -> MP subset from dataset.csv
  fertilizer_NPK_all_india.csv        -> NPK fertilizer data

  [If NASA POWER succeeded]:
  UP_weather_RH_Temp_Solar.csv        -> RH, Tmax, Tmin, Solar
  MP_weather_RH_Temp_Solar.csv
  Punjab_weather_RH_Temp_Solar.csv

  [If Kaggle token set]:
  kaggle_crop_recommendation/         -> N,P,K,pH,humidity,rainfall
  kaggle_soil_nutrients_micronutrients/ -> S,Zn,B,Fe,Mn,Cu
  kaggle_india_crop_disease/          -> Crop disease labels
  kaggle_plant_disease_general/       -> PlantVillage-style
  ---------------------------------------------------------
  
   Kaggle Token Setup (if not done):
     1. Go to kaggle.com -> Settings -> API -> Create New Token
     2. Download kaggle.json
     3. Place at: C:\\Users\\leish\\.kaggle\\kaggle.json
     4. Re-run:  python download_missing_datasets.py
""")
