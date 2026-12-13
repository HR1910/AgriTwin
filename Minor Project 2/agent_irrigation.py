"""
=============================================================================
IRRIGATION AGENT — Trust-Aware Multi-Agent Farming System
=============================================================================

ARCHITECTURE
============
                         ┌─────────────────────────────────────┐
                         │         IRRIGATION AGENT             │
                         │                                      │
  [Irrigation Source] ──►│  Layer 1: Data Ingestion & Merge    │
  [Weather RH+Temp  ] ──►│  Layer 2: Feature Engineering       │
  [Crop Calendar    ] ──►│  Layer 3: ET0 Calculation           │
  [Yield + Rainfall ] ──►│  Layer 4: Irrigation Need Score     │
  [IoT Trust Scores ] ──►│  Layer 5: XGBoost Predictor         │
                         │  Layer 6: SHAP Explainability        │
                         │  Layer 7: Recommendation Engine      │
                         └─────────────┬───────────────────────┘
                                       │
                         ┌─────────────▼───────────────────────┐
                         │  OUTPUT: IrrigationReport            │
                         │  - Irrigation source recommendation  │
                         │  - Water requirement (mm/week)       │
                         │  - Schedule (days between irrigations│
                         │  - Confidence score                  │
                         │  - SHAP feature importance           │
                         │  - Trust-adjusted recommendation     │
                         └─────────────────────────────────────┘

DATASETS USED
=============
1. up irrigation source.csv  / mp irrigation source.csv / punjab irrigation source.csv
   - Dist Code, Year, State Name, Dist Name
   - CANALS AREA (1000 ha)       → canal irrigation coverage
   - TUBE WELLS AREA (1000 ha)   → tube-well coverage
   - TANKS AREA (1000 ha)        → tank irrigation
   - OTHER WELLS AREA (1000 ha)  → other well types
   - NET AREA (1000 ha)          → total net irrigated area
   - GROSS AREA (1000 ha)        → total gross irrigated area

2. UP_weather_RH_Temp_Solar_monthly_agg.csv  (same for MP, Punjab)
   - STATE, DISTRICT, YEAR, MONTH
   - RH2M_mean (%)                → Relative humidity for ET0 calc
   - T2M_MAX_mean (°C)            → Max temperature
   - T2M_MIN_mean (°C)            → Min temperature
   - ALLSKY_SFC_SW_DWN_mean (W/m²)→ Solar radiation for ET0 calc

3. UP_crop_yield_weather.csv / MP_crop_yield_weather.csv
   - State, District, Crop, Season, Crop_Year, Area, Production, Yield
   - Rainfall (mm)                → effective rainfall
   - Temperature (°C)             → crop stress indicator

4. crop_calendar_UP_MP_Punjab.csv
   - state, crop, season
   - sowing_month, harvest_month, growth_days_approx → growth stage timing

5. iot_sensor_trust_dataset.csv
   - sensor_id, agent_id, state, district, crop
   - soil_moisture_pct            → real-time soil moisture
   - battery_pct, signal_strength_pct → sensor reliability
   - fault_type, is_faulty        → data quality flag
   - trust_score                  → Beta-distribution trust weight (0-1)

INFORMATION FLOW
================
Step 1: Load irrigation source data → compute irrigation_intensity per district
        (tube_well_area / (canal_area + tube_well_area + tank_area))

Step 2: Load monthly weather → calculate ET0 (Hargreaves equation):
        ET0 = 0.0023 * (Tmean + 17.8) * (Tmax - Tmin)^0.5 * Ra
        where Ra = extraterrestrial radiation from solar + lat

Step 3: Load crop calendar → get active growth stage for target month

Step 4: Load IoT trust scores → filter/weight soil_moisture readings
        weighted_moisture = sum(trust_score * soil_moisture) / sum(trust_score)

Step 5: Compute Net Irrigation Requirement (NIR):
        NIR = ET_crop - Effective_Rainfall - Soil_moisture_contribution

Step 6: Feature matrix → XGBoost regression → predict NIR (mm/week)

Step 7: SHAP → explain which factors drive the recommendation

Step 8: Rule-based source selection:
        if canal_coverage > 60% → recommend canal
        elif tube_well_coverage > 60% → recommend tube well
        else → recommend combined/drip

=============================================================================
"""

from __future__ import annotations
import os, warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, field, asdict
from typing import Optional
import json

warnings.filterwarnings("ignore")

# ── optional ML deps ───────────────────────────────────────────────────────
try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("[WARN] xgboost not installed. Using sklearn GBM fallback.")

try:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Hargreaves ET0 constants ────────────────────────────────────────────────
LATITUDES = {
    # State → approximate mean latitude (degrees)
    "Uttar Pradesh":  26.8,
    "Madhya Pradesh": 23.5,
    "Punjab":         30.7,
}

# Crop coefficient (Kc) mid-season values per crop (FAO-56)
CROP_KC = {
    "Wheat":       {"ini": 0.30, "dev": 0.90, "mid": 1.15, "late": 0.40},
    "Rice":        {"ini": 1.05, "dev": 1.10, "mid": 1.20, "late": 0.90},
    "Sugarcane":   {"ini": 0.40, "dev": 0.80, "mid": 1.25, "late": 0.75},
    "Maize":       {"ini": 0.30, "dev": 0.70, "mid": 1.20, "late": 0.60},
    "Cotton":      {"ini": 0.35, "dev": 0.75, "mid": 1.20, "late": 0.70},
    "Soyabean":    {"ini": 0.40, "dev": 0.80, "mid": 1.15, "late": 0.50},
    "Mustard":     {"ini": 0.35, "dev": 0.75, "mid": 1.15, "late": 0.40},
    "Gram":        {"ini": 0.40, "dev": 0.80, "mid": 1.15, "late": 0.50},
    "Potato":      {"ini": 0.50, "dev": 0.80, "mid": 1.15, "late": 0.75},
    "Barley":      {"ini": 0.30, "dev": 0.75, "mid": 1.15, "late": 0.40},
    "Groundnut":   {"ini": 0.40, "dev": 0.75, "mid": 1.15, "late": 0.60},
    "Arhar":       {"ini": 0.40, "dev": 0.75, "mid": 1.05, "late": 0.60},
    "Default":     {"ini": 0.40, "dev": 0.80, "mid": 1.15, "late": 0.60},
}

IRRIGATION_SOURCES = {
    "Canal":      "CANALS AREA (1000 ha)",
    "Tube Well":  "TUBE WELLS AREA (1000 ha)",
    "Tank":       "TANKS AREA (1000 ha)",
    "Other Well": "OTHER WELLS AREA (1000 ha)",
    "Net":        "NET AREA (1000 ha)",
    "Gross":      "GROSS AREA (1000 ha)",
}


# ══════════════════════════════════════════════════════════════════════════════
# DATACLASS OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class IrrigationReport:
    """Final output from the Irrigation Agent."""
    agent:                  str  = "IrrigationAgent"
    state:                  str  = ""
    district:               str  = ""
    crop:                   str  = ""
    season:                 str  = ""
    month:                  int  = 0
    year:                   int  = 0

    # ET0 & water need
    et0_mm_day:             float = 0.0   # Reference evapotranspiration (mm/day)
    et_crop_mm_day:         float = 0.0   # Crop evapotranspiration (Kc × ET0)
    effective_rainfall_mm:  float = 0.0   # Monthly rainfall ÷ 30
    net_irrigation_req_mm_week: float = 0.0  # Net weekly water need
    irrigation_frequency_days:  int   = 7    # Days between irrigations

    # Source recommendation
    dominant_source:        str  = ""       # Canal / Tube Well / Tank / Mixed
    canal_pct:              float = 0.0
    tubewell_pct:           float = 0.0
    tank_pct:               float = 0.0

    # IoT trust
    iot_trust_score:        float = 0.0    # Mean trust score of available sensors
    weighted_soil_moisture: float = 0.0    # Trust-weighted soil moisture (%)

    # ML output
    predicted_nir_mm_week:  float = 0.0   # XGBoost predicted NIR
    model_confidence:       str  = "Low"

    # Recommendation
    recommendation:         str  = ""
    shap_top_features:      dict = field(default_factory=dict)
    risk_level:             str  = "Low"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _hargreaves_et0(t_max: float, t_min: float,
                    solar_rad_wm2: float, lat_deg: float,
                    doy: int = 180) -> float:
    """
    Hargreaves-Samani ET0 (mm/day).
    ET0 = 0.0023 * Ra * (Tmean + 17.8) * (Tmax - Tmin)^0.5
    Ra estimated from solar radiation: Ra ≈ ALLSKY_SFC_SW_DWN * 0.0864  (MJ/m²/day)
    """
    if any(v is None or np.isnan(v) for v in [t_max, t_min, solar_rad_wm2]):
        return 5.0  # fallback default
    t_mean = (t_max + t_min) / 2.0
    # ALLSKY_SFC_SW_DWN from NASA POWER is already in MJ/m²/day
    Ra = max(0.1, solar_rad_wm2)         # already MJ/m²/day — use directly
    dt = max(0.0, t_max - t_min)
    et0 = 0.0023 * Ra * (t_mean + 17.8) * (dt ** 0.5)
    return max(0.0, round(et0, 3))


def _get_crop_stage(crop: str, month: int, sow_month: int, harv_month: int) -> str:
    """Determine crop growth stage from calendar month."""
    if sow_month <= harv_month:
        total = harv_month - sow_month
        elapsed = month - sow_month
    else:
        total = (12 - sow_month) + harv_month
        elapsed = (month - sow_month) % 12

    if total == 0:
        return "mid"
    frac = elapsed / total
    if frac < 0.20:  return "ini"
    if frac < 0.50:  return "dev"
    if frac < 0.80:  return "mid"
    return "late"


def _irrigation_frequency(nir_mm_week: float, soil_texture: str = "loamy") -> int:
    """
    Suggest irrigation interval (days) based on NIR and soil texture.
    Sandy: holds less water → more frequent
    Clay:  holds more water → less frequent
    """
    texture_factor = {"sandy": 0.6, "loamy": 1.0, "clay": 1.5,
                      "loamy clay": 1.2, "sandy loam": 0.8}.get(
                          soil_texture.lower(), 1.0)
    if nir_mm_week <= 0:
        return 14
    base_days = 7.0 * texture_factor * (25.0 / max(nir_mm_week, 1))
    return max(2, min(21, int(round(base_days))))


def _dominant_source(canal_pct: float, tubewell_pct: float, tank_pct: float) -> str:
    sources = {"Canal": canal_pct, "Tube Well": tubewell_pct, "Tank": tank_pct}
    dom = max(sources, key=sources.get)
    if sources[dom] > 55:
        return dom
    return "Mixed (Canal + Tube Well)"


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADERS
# ══════════════════════════════════════════════════════════════════════════════

class IrrigationDataLoader:
    """Loads and caches all datasets for the Irrigation Agent."""

    def __init__(self, base_dir: str = BASE_DIR):
        self.base = base_dir
        self._irr_cache: dict = {}
        self._weather_cache: dict = {}
        self._yield_cache: dict = {}
        self._calendar: Optional[pd.DataFrame] = None
        self._iot: Optional[pd.DataFrame] = None

    # ── 1. Irrigation Source ───────────────────────────────────────────────
    def load_irrigation(self, state: str) -> pd.DataFrame:
        if state in self._irr_cache:
            return self._irr_cache[state]
        fname_map = {
            "Uttar Pradesh":  "up irrigation source.csv",
            "Madhya Pradesh": "mp irrigation source.csv",
            "Punjab":         "punjab irrigation source.csv",
        }
        fname = fname_map.get(state)
        if not fname:
            raise ValueError(f"No irrigation data for state: {state}")
        path = os.path.join(self.base, fname)
        df = pd.read_csv(path, encoding="latin1")
        # Replace -1 (missing marker) with NaN
        for col in df.select_dtypes(include="number").columns:
            df[col] = df[col].replace(-1, np.nan)
        self._irr_cache[state] = df
        return df

    # ── 2. Weather (monthly aggregated) ───────────────────────────────────
    def load_weather(self, state: str) -> pd.DataFrame:
        if state in self._weather_cache:
            return self._weather_cache[state]
        abbr = {"Uttar Pradesh": "UP", "Madhya Pradesh": "MP",
                 "Punjab": "Punjab"}[state]
        path = os.path.join(self.base,
                            f"{abbr}_weather_RH_Temp_Solar_monthly_agg.csv")
        df = pd.read_csv(path, encoding="latin1")
        self._weather_cache[state] = df
        return df

    # ── 3. Yield + Rainfall ────────────────────────────────────────────────
    def load_yield(self, state: str) -> pd.DataFrame:
        if state in self._yield_cache:
            return self._yield_cache[state]
        abbr = {"Uttar Pradesh": "UP", "Madhya Pradesh": "MP"}
        if state in abbr:
            path = os.path.join(self.base, f"{abbr[state]}_crop_yield_weather.csv")
        else:
            # Punjab from main dataset
            path = os.path.join(self.base, "dataset.csv")
        df = pd.read_csv(path, encoding="latin1")
        if "State" in df.columns:
            df = df[df["State"] == state].copy()
        self._yield_cache[state] = df
        return df

    # ── 4. Crop Calendar ──────────────────────────────────────────────────
    def load_calendar(self) -> pd.DataFrame:
        if self._calendar is not None:
            return self._calendar
        path = os.path.join(self.base, "crop_calendar_UP_MP_Punjab.csv")
        self._calendar = pd.read_csv(path, encoding="latin1")
        return self._calendar

    # ── 5. IoT Trust Scores ───────────────────────────────────────────────
    def load_iot(self) -> pd.DataFrame:
        if self._iot is not None:
            return self._iot
        path = os.path.join(self.base, "iot_sensor_trust_dataset.csv")
        self._iot = pd.read_csv(path, encoding="latin1")
        return self._iot


# ══════════════════════════════════════════════════════════════════════════════
# ML MODEL TRAINER
# ══════════════════════════════════════════════════════════════════════════════

class IrrigationModelTrainer:
    """
    Builds a training dataset from historical irrigation + weather data
    and trains an XGBoost model to predict Net Irrigation Requirement.
    """

    def __init__(self, loader: IrrigationDataLoader):
        self.loader = loader
        self.model = None
        self.feature_names = []
        self.mae = None
        self.r2  = None

    def _build_training_data(self) -> pd.DataFrame:
        frames = []
        states = ["Uttar Pradesh", "Madhya Pradesh", "Punjab"]

        for state in states:
            try:
                irr_df    = self.loader.load_irrigation(state)
                wthr_df   = self.loader.load_weather(state)
                yield_df  = self.loader.load_yield(state)
            except Exception as e:
                print(f"  [WARN] Could not load data for {state}: {e}")
                continue

            # Normalise district names to uppercase for joining
            irr_df["DIST_KEY"]   = irr_df["Dist Name"].str.upper().str.strip()
            wthr_df["DIST_KEY"]  = wthr_df["DISTRICT"].str.upper().str.strip()

            dist_col = "District " if "District " in yield_df.columns else "District"
            yield_df["DIST_KEY"] = yield_df[dist_col].str.upper().str.strip()

            # Compute irrigation source percentages per district per year
            src_cols = [v for v in IRRIGATION_SOURCES.values()
                        if v in irr_df.columns]
            area_cols = [c for c in src_cols
                         if c not in ("NET AREA (1000 ha)", "GROSS AREA (1000 ha)")]

            irr_df["total_irr"] = irr_df[area_cols].sum(axis=1).replace(0, np.nan)
            for col, key in [
                ("canal_pct",    "CANALS AREA (1000 ha)"),
                ("tubewell_pct", "TUBE WELLS AREA (1000 ha)"),
                ("tank_pct",     "TANKS AREA (1000 ha)"),
            ]:
                if key in irr_df.columns:
                    irr_df[col] = (irr_df[key] / irr_df["total_irr"] * 100).fillna(0)

            irr_df["net_area"] = irr_df.get("NET AREA (1000 ha)", np.nan)

            # For each district-year in weather, compute ET0 for each month
            for _, wrow in wthr_df.iterrows():
                lat  = LATITUDES.get(state, 25.0)
                et0  = _hargreaves_et0(
                    wrow.get("T2M_MAX_mean", 30),
                    wrow.get("T2M_MIN_mean", 18),
                    wrow.get("ALLSKY_SFC_SW_DWN_mean", 200),
                    lat
                )
                month = int(wrow["MONTH"])
                year  = int(wrow["YEAR"])
                dist  = str(wrow["DIST_KEY"])

                # Match irrigation district
                irr_row = irr_df[
                    (irr_df["DIST_KEY"] == dist) &
                    (irr_df["Year"] == year)
                ]
                if irr_row.empty:
                    irr_row = irr_df[irr_df["DIST_KEY"] == dist]

                canal_pct    = float(irr_row["canal_pct"].mean())    if not irr_row.empty else 30.0
                tubewell_pct = float(irr_row["tubewell_pct"].mean()) if not irr_row.empty else 60.0
                tank_pct     = float(irr_row["tank_pct"].mean())     if not irr_row.empty else 5.0
                net_area     = float(irr_row["net_area"].mean())     if not irr_row.empty else 100.0

                # Match rainfall from yield data (annual → monthly approx)
                yield_row = yield_df[
                    (yield_df["DIST_KEY"] == dist) &
                    (yield_df["Crop_Year"] == year)
                ]
                annual_rain  = float(yield_row["Rainfall"].mean()) if not yield_row.empty else 800.0
                monthly_rain = annual_rain / 12.0
                eff_rain     = monthly_rain * 0.75  # 75% effective

                # NIR proxy (target): ET0 - effective_rain (clamped >= 0)
                nir = max(0.0, (et0 * 30) - eff_rain)   # monthly mm
                nir_week = nir / 4.0                      # weekly mm

                frames.append({
                    "state":           state,
                    "district":        dist,
                    "year":            year,
                    "month":           month,
                    "et0_mm_day":      et0,
                    "rh_mean":         wrow.get("RH2M_mean", 60),
                    "t_max":           wrow.get("T2M_MAX_mean", 30),
                    "t_min":           wrow.get("T2M_MIN_mean", 18),
                    "solar_rad":       wrow.get("ALLSKY_SFC_SW_DWN_mean", 200),
                    "effective_rain_mm": eff_rain,
                    "canal_pct":       canal_pct,
                    "tubewell_pct":    tubewell_pct,
                    "tank_pct":        tank_pct,
                    "net_area_1000ha": net_area,
                    "nir_mm_week":     nir_week,    # TARGET
                })

        return pd.DataFrame(frames)

    def train(self):
        print("  [IrrigationAgent] Building training dataset ...")
        df = self._build_training_data()
        print(f"  [IrrigationAgent] Training rows: {len(df)}")
        if len(df) < 10:
            print("  [WARN] Insufficient training data. Using rule-based fallback only.")
            return

        num_features = ["et0_mm_day", "rh_mean", "t_max", "t_min",
                         "solar_rad", "effective_rain_mm",
                         "canal_pct", "tubewell_pct", "tank_pct",
                         "net_area_1000ha", "month"]
        cat_features = ["state"]

        X = df[num_features + cat_features].copy()
        y = df["nir_mm_week"].values

        self.feature_names = num_features + cat_features

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)

        # Preprocessing pipeline
        num_pipe = Pipeline([("imp", SimpleImputer(strategy="median"))])
        cat_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        pre = ColumnTransformer([
            ("num", num_pipe, num_features),
            ("cat", cat_pipe, cat_features),
        ])

        if XGB_AVAILABLE:
            reg = XGBRegressor(n_estimators=200, max_depth=5,
                               learning_rate=0.05, random_state=42,
                               verbosity=0)
        else:
            reg = GradientBoostingRegressor(n_estimators=200, max_depth=5,
                                             learning_rate=0.05, random_state=42)

        self.model = Pipeline([("pre", pre), ("reg", reg)])
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        self.mae = mean_absolute_error(y_test, y_pred)
        self.r2  = r2_score(y_test, y_pred)
        print(f"  [IrrigationAgent] Model trained — MAE: {self.mae:.3f} mm/week | R²: {self.r2:.3f}")

    def predict(self, features: dict) -> float:
        if self.model is None:
            return features.get("et0_mm_day", 5.0) * 7 * 0.5  # fallback
        row = pd.DataFrame([features])
        return float(self.model.predict(row)[0])


# ══════════════════════════════════════════════════════════════════════════════
# MAIN IRRIGATION AGENT
# ══════════════════════════════════════════════════════════════════════════════

class IrrigationAgent:
    """
    Trust-Aware Irrigation Agent.

    INFORMATION FLOW:
    -----------------
    query(state, district, crop, month, year)
        │
        ├─► 1. Load & cache datasets (irrigation source, weather, calendar, IoT)
        │
        ├─► 2. Compute ET0 using Hargreaves equation from NASA POWER weather
        │         ET0 = f(T_max, T_min, Solar_Rad, Latitude)
        │
        ├─► 3. Determine crop growth stage from crop calendar
        │         stage = f(sowing_month, harvest_month, current_month)
        │         Kc    = CROP_KC[crop][stage]
        │
        ├─► 4. Compute ET_crop = Kc × ET0
        │
        ├─► 5. Get trust-weighted soil moisture from IoT sensors
        │         filtered = IoT[district, crop, last 30 days, not faulty]
        │         weighted_moisture = Σ(trust_score × soil_moisture) / Σ(trust_score)
        │
        ├─► 6. Get effective rainfall from historical yield data
        │
        ├─► 7. Compute Net Irrigation Requirement (NIR):
        │         NIR_month = ET_crop_monthly - Eff_Rainfall
        │         NIR_week  = NIR_month / 4
        │
        ├─► 8. Compute irrigation source percentages from source CSV
        │         canal_pct, tubewell_pct, tank_pct → dominant_source
        │
        ├─► 9. XGBoost prediction of NIR (cross-validates rule-based)
        │
        ├─► 10. SHAP explainability → top 5 features driving the recommendation
        │
        └─► 11. Build IrrigationReport with full recommendation text
    """

    def __init__(self, base_dir: str = BASE_DIR, auto_train: bool = True):
        self.loader  = IrrigationDataLoader(base_dir)
        self.trainer = IrrigationModelTrainer(self.loader)
        if auto_train:
            self.trainer.train()

    def query(self,
              state:    str,
              district: str,
              crop:     str,
              month:    int,
              year:     int = 2023,
              soil_texture: str = "loamy") -> IrrigationReport:

        report = IrrigationReport(
            state=state, district=district, crop=crop, month=month, year=year
        )

        # ── Step 1: Irrigation source coverage ──────────────────────────────
        try:
            irr_df = self.loader.load_irrigation(state)
            irr_df["DIST_KEY"] = irr_df["Dist Name"].str.upper().str.strip()
            dist_key = district.upper().strip()
            match = irr_df[irr_df["DIST_KEY"] == dist_key]
            if not match.empty:
                match = match[match["Year"] == year] if year in match["Year"].values else match
                area_cols = [c for c in IRRIGATION_SOURCES.values()
                             if c not in ("NET AREA (1000 ha)", "GROSS AREA (1000 ha)")
                             and c in match.columns]
                total = match[area_cols].mean(axis=0).sum()
                if total > 0:
                    canal    = float(match["CANALS AREA (1000 ha)"].mean()) if "CANALS AREA (1000 ha)" in match.columns else 0
                    tubewell = float(match["TUBE WELLS AREA (1000 ha)"].mean()) if "TUBE WELLS AREA (1000 ha)" in match.columns else 0
                    tank     = float(match["TANKS AREA (1000 ha)"].mean()) if "TANKS AREA (1000 ha)" in match.columns else 0
                    report.canal_pct    = round(canal    / total * 100, 1)
                    report.tubewell_pct = round(tubewell / total * 100, 1)
                    report.tank_pct     = round(tank     / total * 100, 1)
                    report.dominant_source = _dominant_source(
                        report.canal_pct, report.tubewell_pct, report.tank_pct)
        except Exception as e:
            report.dominant_source = "Tube Well"
            print(f"  [WARN] Irrigation source error: {e}")

        # ── Step 2: Weather → ET0 ────────────────────────────────────────────
        t_max, t_min, solar, rh = 30.0, 18.0, 200.0, 60.0
        try:
            wthr = self.loader.load_weather(state)
            wthr["DIST_KEY"] = wthr["DISTRICT"].str.upper().str.strip()
            wrow = wthr[(wthr["DIST_KEY"] == district.upper().strip()) &
                        (wthr["MONTH"] == month) &
                        (wthr["YEAR"]  == year)]
            if wrow.empty:
                wrow = wthr[(wthr["MONTH"] == month)]
            if not wrow.empty:
                t_max  = float(wrow["T2M_MAX_mean"].mean())
                t_min  = float(wrow["T2M_MIN_mean"].mean())
                solar  = float(wrow["ALLSKY_SFC_SW_DWN_mean"].mean())
                rh     = float(wrow["RH2M_mean"].mean())
        except Exception as e:
            print(f"  [WARN] Weather data error: {e}")

        lat = LATITUDES.get(state, 25.0)
        report.et0_mm_day = _hargreaves_et0(t_max, t_min, solar, lat)

        # ── Step 3: Crop growth stage & Kc ──────────────────────────────────
        calendar = self.loader.load_calendar()
        cal_row = calendar[
            (calendar["state"] == state) &
            (calendar["crop"].str.lower() == crop.lower())
        ]
        if not cal_row.empty:
            sow_m  = int(cal_row.iloc[0]["sowing_month"])
            harv_m = int(cal_row.iloc[0]["harvest_month"])
            report.season = str(cal_row.iloc[0]["season"])
        else:
            sow_m, harv_m = 6, 11
            report.season = "Kharif"

        stage = _get_crop_stage(crop, month, sow_m, harv_m)
        kc_table = CROP_KC.get(crop, CROP_KC["Default"])
        kc = kc_table.get(stage, 1.0)

        report.et_crop_mm_day = round(report.et0_mm_day * kc, 3)

        # ── Step 4: Effective rainfall ───────────────────────────────────────
        try:
            ydf = self.loader.load_yield(state)
            dist_col = "District " if "District " in ydf.columns else "District"
            ydf["DIST_KEY"] = ydf[dist_col].str.upper().str.strip()
            yrow = ydf[(ydf["DIST_KEY"] == district.upper().strip())]
            annual_rain = float(yrow["Rainfall"].mean()) if not yrow.empty else 800.0
        except Exception:
            annual_rain = 800.0

        monthly_rain = annual_rain / 12.0
        report.effective_rainfall_mm = round(monthly_rain * 0.75, 2)

        # ── Step 5: IoT trust-weighted soil moisture ──────────────────────
        try:
            iot = self.loader.load_iot()
            iot_state = iot[
                (iot["state"] == state) &
                (iot["district"].str.upper() == district.upper()) &
                (iot["is_faulty"] == 0)
            ]
            if not iot_state.empty:
                sm_vals = iot_state["soil_moisture_pct"].dropna()
                trust   = iot_state.loc[sm_vals.index, "trust_score"]
                if trust.sum() > 0:
                    report.weighted_soil_moisture = round(
                        float((sm_vals * trust).sum() / trust.sum()), 2)
                report.iot_trust_score = round(float(iot_state["trust_score"].mean()), 3)
        except Exception as e:
            print(f"  [WARN] IoT error: {e}")

        # ── Step 6: Net Irrigation Requirement ──────────────────────────────
        et_crop_month = report.et_crop_mm_day * 30
        soil_contrib  = max(0.0, report.weighted_soil_moisture - 25.0) * 0.5
        nir_month = max(0.0, et_crop_month - report.effective_rainfall_mm - soil_contrib)
        report.net_irrigation_req_mm_week = round(nir_month / 4.0, 2)
        report.irrigation_frequency_days  = _irrigation_frequency(
            report.net_irrigation_req_mm_week, soil_texture)

        # ── Step 7: XGBoost prediction ───────────────────────────────────
        feat = {
            "et0_mm_day":         report.et0_mm_day,
            "rh_mean":            rh,
            "t_max":              t_max,
            "t_min":              t_min,
            "solar_rad":          solar,
            "effective_rain_mm":  report.effective_rainfall_mm,
            "canal_pct":          report.canal_pct,
            "tubewell_pct":       report.tubewell_pct,
            "tank_pct":           report.tank_pct,
            "net_area_1000ha":    100.0,
            "month":              month,
            "state":              state,
        }
        ml_pred = self.trainer.predict(feat)
        report.predicted_nir_mm_week = round(ml_pred, 2)

        # Blend rule-based + ML (equal weight if model trained)
        if self.trainer.model is not None:
            final_nir = 0.5 * report.net_irrigation_req_mm_week + 0.5 * report.predicted_nir_mm_week
        else:
            final_nir = report.net_irrigation_req_mm_week
        final_nir = round(final_nir, 2)

        # ── Step 8: Confidence & Risk ─────────────────────────────────────
        if self.trainer.r2 and self.trainer.r2 > 0.7:
            report.model_confidence = "High"
        elif self.trainer.r2 and self.trainer.r2 > 0.5:
            report.model_confidence = "Medium"
        else:
            report.model_confidence = "Low"

        if final_nir > 40:   report.risk_level = "High"
        elif final_nir > 20: report.risk_level = "Medium"
        else:                 report.risk_level = "Low"

        # ── Step 9: SHAP (if available, model is a Pipeline) ─────────────
        if SHAP_AVAILABLE and self.trainer.model is not None:
            try:
                inner_model  = self.trainer.model.named_steps["reg"]
                pre_step     = self.trainer.model.named_steps["pre"]
                # Build feature row — only numeric features for SHAP (cat already encoded)
                num_feat_names = ["et0_mm_day", "rh_mean", "t_max", "t_min",
                                   "solar_rad", "effective_rain_mm",
                                   "canal_pct", "tubewell_pct", "tank_pct",
                                   "net_area_1000ha", "month"]
                feat_df = pd.DataFrame([feat])
                X_transformed = pre_step.transform(feat_df)
                explainer = shap.TreeExplainer(inner_model)
                sv = explainer.shap_values(X_transformed)
                shap_vals = np.abs(sv[0]) if hasattr(sv, '__len__') else np.abs(sv)
                # Map back to original feature names (first N are numeric)
                n_num = len(num_feat_names)
                labels = num_feat_names + [f"cat_{i}" for i in range(len(shap_vals) - n_num)]
                top5 = sorted(zip(labels, shap_vals.tolist()),
                               key=lambda x: x[1], reverse=True)[:5]
                report.shap_top_features = {k: round(float(v), 4) for k, v in top5}
            except Exception as e:
                report.shap_top_features = {"note": f"SHAP error: {e}"}

        # ── Step 10: Recommendation text ────────────────────────────────
        report.recommendation = (
            f"For {crop} in {district}, {state} ({report.season}, Month {month}):\n"
            f"  - Estimated ET0: {report.et0_mm_day:.2f} mm/day | "
            f"Crop ET (Kc={kc:.2f}): {report.et_crop_mm_day:.2f} mm/day\n"
            f"  - Monthly ET_crop: {report.et_crop_mm_day*30:.1f} mm | "
            f"Effective Rainfall: {report.effective_rainfall_mm:.1f} mm\n"
            f"  - Net Irrigation Req: {final_nir:.1f} mm/week\n"
            f"  - Irrigate every {report.irrigation_frequency_days} days "
            f"(~{final_nir*report.irrigation_frequency_days/7:.0f} mm per session)\n"
            f"  - Primary source: {report.dominant_source} "
            f"(Canal {report.canal_pct:.0f}% | Tube Well {report.tubewell_pct:.0f}%)\n"
            f"  - Trust-weighted soil moisture: {report.weighted_soil_moisture:.1f}% "
            f"(IoT trust score: {report.iot_trust_score:.2f})\n"
            f"  - Water stress risk: {report.risk_level}\n"
            f"  - Model confidence: {report.model_confidence}"
        )

        return report


# ══════════════════════════════════════════════════════════════════════════════
# DEMO
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("="*65)
    print("  IRRIGATION AGENT — Trust-Aware Multi-Agent Farming System")
    print("="*65)

    agent = IrrigationAgent(auto_train=True)

    test_queries = [
        ("Uttar Pradesh",  "Lucknow",  "Wheat",    11, 2022),
        ("Madhya Pradesh", "Bhopal",   "Soyabean",  7, 2022),
        ("Punjab",         "Ludhiana", "Rice",       7, 2022),
        ("Uttar Pradesh",  "Agra",     "Mustard",   10, 2022),
    ]

    for state, district, crop, month, year in test_queries:
        print(f"\n{'─'*65}")
        print(f"  Query: {crop} | {district}, {state} | Month {month}, {year}")
        print(f"{'─'*65}")
        try:
            report = agent.query(state, district, crop, month, year)
            print(report.recommendation)
            print(f"\n  SHAP Top Features: {report.shap_top_features}")
        except Exception as e:
            print(f"  ERROR: {e}")

    print(f"\n{'='*65}")
    print("  Demo complete. Use agent.query() in your multi-agent pipeline.")
    print("="*65)
