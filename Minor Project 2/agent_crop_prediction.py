"""
=============================================================================
# NOTE on Kaggle dataset units:
# Kaggle Crop_recommendation.csv: N, P, K are in kg/ha (not mg/kg)
# Historical yield in UP/MP files: Yield is in tonnes/ha (NOT kg/ha)
# We multiply Yield by 1000 to convert to kg/ha for display.
=============================================================================
CROP PREDICTION AGENT — Trust-Aware Multi-Agent Farming System
=============================================================================

ARCHITECTURE
============

                    ┌──────────────────────────────────────────────────────┐
                    │              CROP PREDICTION AGENT                    │
                    │                                                        │
  [Yield+Weather ] ─►│  Layer 1: Multi-State Data Ingestion               │
  [NPK/Fertilizer] ─►│  Layer 2: Feature Engineering                      │
  [Crop Calendar ] ─►│  Layer 3: Trust Score Integration (IoT weighting)  │
  [IoT Sensors   ] ─►│  Layer 4: Dual-Model Ensemble                      │
  [Kaggle NPK/pH ] ─►│           ├── XGBoost (Yield Predictor)            │
  [Weather RH,T  ] ─►│           └── Random Forest (Crop Recommender)     │
                    │  Layer 5: SHAP Explainability Engine                  │
                    │  Layer 6: Recommendation Ranker (Top 3 crops)         │
                    └──────────────────┬───────────────────────────────────┘
                                       │
                    ┌──────────────────▼───────────────────────────────────┐
                    │            CropPredictionReport                       │
                    │  - Top 3 recommended crops (ranked by score)          │
                    │  - Predicted yield per crop (kg/ha)                   │
                    │  - Confidence interval (±)                            │
                    │  - NPK deficiency alert                               │
                    │  - Trust-weighted soil input                          │
                    │  - SHAP feature importance                            │
                    │  - Season recommendation                              │
                    └──────────────────────────────────────────────────────┘

DATASETS USED
=============
1. UP_crop_yield_weather.csv / MP_crop_yield_weather.csv / dataset.csv (Punjab)
   - State, District, Crop, Crop_Year, Season
   - Area (ha)              → scale factor
   - Production (tonnes)    → derived yield validation
   - Yield (kg/ha)          → PRIMARY TARGET variable
   - Rainfall (mm)          → key predictor
   - Temperature (°C)       → key predictor

2. fertilizer_NPK_all_india.csv  [from Crop and fertilizer dataset.csv]
   - District_Name, Soil_color
   - Nitrogen (kg/ha)       → N deficiency detection
   - Phosphorus (kg/ha)     → P deficiency detection
   - Potassium (kg/ha)      → K deficiency detection
   - pH                     → soil acidity/alkalinity
   - Rainfall (mm), Temperature (°C)
   - Crop, Fertilizer       → fertilizer-crop pairing
   Fields: District_Name, Soil_color, Nitrogen, Phosphorus, Potassium,
           pH, Rainfall, Temperature, Crop, Fertilizer, Link

3. kaggle_crop_recommendation/Crop_recommendation.csv
   - N, P, K (kg/ha)        → soil NPK for crop matching
   - temperature (°C)       → optimal crop temperature
   - humidity (%)           → crop humidity requirement
   - ph                     → soil pH suitability
   - rainfall (mm)          → annual rainfall requirement
   - label (crop name)      → recommendation target
   This provides validated crop-to-NPK-pH-climate mappings

4. UP_weather_RH_Temp_Solar_monthly_agg.csv (same for MP, Punjab)
   - RH2M_mean (%)          → humidity for disease risk + crop suitability
   - T2M_MAX_mean (°C)      → heat stress index
   - T2M_MIN_mean (°C)      → cold stress / frost risk
   - ALLSKY_SFC_SW_DWN_mean → solar energy for photosynthesis estimate

5. crop_calendar_UP_MP_Punjab.csv
   - state, crop, season
   - sowing_month, harvest_month, growth_days_approx
   → filters crops by current season
   → adjusts yield prediction for growth stage

6. iot_sensor_trust_dataset.csv
   - soil_moisture_pct       → real-time soil water status
   - npk_N_kg_ha, npk_P_kg_ha, npk_K_kg_ha → live NPK readings
   - trust_score (0–1)       → Beta-distribution quality weight
   - fault_type              → filters out faulty sensors
   → trust-weighted NPK/moisture overrides static dataset values

INFORMATION FLOW
================
Step 1: INGEST
   Load all 6 datasets. Cache per state. Merge on district + year.

Step 2: FEATURE ENGINEERING
   For each district-crop-year sample compute:
   a) yield_per_rain  = Yield / (Rainfall + 1)    → drought efficiency
   b) growing_season  = harvest_month - sowing_month (from calendar)
   c) heat_stress     = max(0, T_max - 35)         → thermal penalty
   d) cold_stress     = max(0, 10 - T_min)         → cold penalty
   e) npk_balance     = N/(P+K+1)                  → nutrient ratio
   f) ph_stress       = abs(pH - 6.5)              → pH deviation from optimal
   g) season_dummy    = [Kharif=1, Rabi=0]

Step 3: IOT TRUST INTEGRATION
   For each query district:
   filtered_iot = IoT[district, not faulty, trust_score > 0.5]
   trust_N = Σ(trust_score × npk_N) / Σ(trust_score)
   trust_P = Σ(trust_score × npk_P) / Σ(trust_score)
   trust_K = Σ(trust_score × npk_K) / Σ(trust_score)
   trust_SM = Σ(trust_score × soil_moisture) / Σ(trust_score)
   mean_trust = mean(trust_score)

Step 4: DUAL MODEL ENSEMBLE
   Model A — XGBoost Yield Predictor:
     Input:  [N, P, K, pH, Rainfall, Temperature, RH, Area, Season,
              heat_stress, cold_stress, month_index]
     Output: Predicted Yield (kg/ha) for each crop

   Model B — Random Forest Crop Recommender (trained on Kaggle dataset):
     Input:  [N, P, K, temperature, humidity, pH, rainfall]
     Output: Probability distribution over 22 crops

   Ensemble score = 0.6 × RF_probability + 0.4 × (XGB_yield / max_yield)

Step 5: SHAP EXPLAINABILITY
   For the top recommended crop, run SHAP TreeExplainer:
   → Waterfall plot values show which feature most drove the recommendation
   → Reported as: {feature: shap_value} dict

Step 6: TOP-3 RANKING
   Sort crops by ensemble_score descending.
   Return Top 3 with: crop name, predicted yield, confidence, SHAP, NPK advice.

Step 7: NPK DEFICIENCY ALERTS
   Compare IoT NPK vs Kaggle optimal NPK range:
   if trust_N < optimal_N * 0.8 → "Apply N fertilizer: {gap} kg/ha"
   if trust_P < optimal_P * 0.8 → "Apply P fertilizer: {gap} kg/ha"
   if trust_K < optimal_K * 0.8 → "Apply K fertilizer: {gap} kg/ha"

=============================================================================
"""

from __future__ import annotations
import os, warnings, json
import numpy as np
import pandas as pd
from dataclasses import dataclass, field, asdict
from typing import List, Optional

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Optimal NPK ranges per crop (from FAO & ICAR) ──────────────────────────
OPTIMAL_NPK = {
    "Wheat":     {"N": (120, 150), "P": (60, 80),  "K": (40, 60)},
    "Rice":      {"N": (100, 120), "P": (50, 60),  "K": (50, 60)},
    "Sugarcane": {"N": (200, 250), "P": (80, 100), "K": (100, 120)},
    "Maize":     {"N": (120, 150), "P": (60, 80),  "K": (40, 60)},
    "Cotton":    {"N": (100, 120), "P": (50, 60),  "K": (60, 80)},
    "Soyabean":  {"N": (20, 30),   "P": (60, 80),  "K": (40, 60)},
    "Mustard":   {"N": (80, 100),  "P": (40, 60),  "K": (40, 60)},
    "Gram":      {"N": (20, 30),   "P": (40, 60),  "K": (20, 40)},
    "Potato":    {"N": (150, 200), "P": (100, 120),"K": (150, 200)},
    "Barley":    {"N": (60, 80),   "P": (30, 50),  "K": (30, 50)},
    "Groundnut": {"N": (25, 40),   "P": (50, 60),  "K": (40, 60)},
    "Default":   {"N": (80, 120),  "P": (40, 60),  "K": (40, 60)},
}

# pH optimal range per crop
OPTIMAL_PH = {
    "Wheat": (6.0, 7.5), "Rice": (5.5, 7.0), "Sugarcane": (6.0, 7.5),
    "Maize": (5.8, 7.0), "Cotton": (6.0, 8.0), "Soyabean": (6.0, 7.0),
    "Mustard": (6.0, 7.5), "Gram": (6.0, 8.0), "Potato": (5.5, 6.5),
    "Default": (6.0, 7.5),
}


# ══════════════════════════════════════════════════════════════════════════════
# DATACLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CropResult:
    """Single crop recommendation result."""
    rank:               int   = 0
    crop:               str   = ""
    predicted_yield_kg_ha: float = 0.0
    yield_ci_lower:     float = 0.0
    yield_ci_upper:     float = 0.0
    ensemble_score:     float = 0.0
    rf_probability:     float = 0.0
    season:             str   = ""
    growth_days:        int   = 0
    npk_advice:         str   = ""
    ph_advice:          str   = ""


@dataclass
class CropPredictionReport:
    """Full output from the Crop Prediction Agent."""
    agent:              str  = "CropPredictionAgent"
    state:              str  = ""
    district:           str  = ""
    query_month:        int  = 0
    query_year:         int  = 0

    # IoT trust summary
    iot_trust_score:    float = 0.0
    iot_N_kg_ha:        float = 0.0
    iot_P_kg_ha:        float = 0.0
    iot_K_kg_ha:        float = 0.0
    iot_soil_moisture:  float = 0.0

    # Effective input (IoT-corrected or static)
    effective_N:        float = 0.0
    effective_P:        float = 0.0
    effective_K:        float = 0.0
    effective_pH:       float = 0.0
    effective_rainfall: float = 0.0
    effective_temp:     float = 0.0
    effective_humidity: float = 0.0

    # Model metrics
    yield_model_mae:    float = 0.0
    yield_model_r2:     float = 0.0
    rec_model_accuracy: float = 0.0
    model_confidence:   str  = "Low"

    # Results
    top_crops:          List[CropResult] = field(default_factory=list)
    shap_top_features:  dict = field(default_factory=dict)
    overall_advice:     str  = ""
    risk_flags:         List[str] = field(default_factory=list)

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps(d, indent=2)


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADER
# ══════════════════════════════════════════════════════════════════════════════

class CropDataLoader:
    def __init__(self, base_dir: str = BASE_DIR):
        self.base = base_dir
        self._cache: dict = {}

    def _load(self, key: str, path: str, **kwargs) -> pd.DataFrame:
        if key not in self._cache:
            self._cache[key] = pd.read_csv(path, encoding="latin1", **kwargs)
        return self._cache[key]

    def load_yield_data(self, state: str) -> pd.DataFrame:
        abbr = {"Uttar Pradesh": "UP", "Madhya Pradesh": "MP"}
        if state in abbr:
            path = os.path.join(self.base, f"{abbr[state]}_crop_yield_weather.csv")
        else:
            path = os.path.join(self.base, "dataset.csv")
        df = self._load(f"yield_{state}", path)
        if "State" in df.columns:
            df = df[df["State"] == state].copy()
        return df

    def load_fertilizer(self) -> pd.DataFrame:
        path = os.path.join(self.base, "fertilizer_NPK_all_india.csv")
        return self._load("fertilizer", path)

    def load_kaggle_rec(self) -> pd.DataFrame:
        path = os.path.join(self.base,
                            "kaggle_crop_recommendation", "Crop_recommendation.csv")
        return self._load("kaggle_rec", path)

    def load_weather(self, state: str) -> pd.DataFrame:
        abbr = {"Uttar Pradesh": "UP", "Madhya Pradesh": "MP",
                "Punjab": "Punjab"}[state]
        path = os.path.join(self.base,
                            f"{abbr}_weather_RH_Temp_Solar_monthly_agg.csv")
        return self._load(f"weather_{state}", path)

    def load_calendar(self) -> pd.DataFrame:
        path = os.path.join(self.base, "crop_calendar_UP_MP_Punjab.csv")
        return self._load("calendar", path)

    def load_iot(self) -> pd.DataFrame:
        path = os.path.join(self.base, "iot_sensor_trust_dataset.csv")
        return self._load("iot", path)


# ══════════════════════════════════════════════════════════════════════════════
# YIELD MODEL (XGBoost / GBM)
# ══════════════════════════════════════════════════════════════════════════════

class YieldPredictor:
    """
    XGBoost model predicting crop yield (kg/ha) from soil + weather features.
    Trained on 3-state historical yield data (UP: 44,781 + MP: 29,906 + Punjab rows).
    """

    FEATURES = ["Nitrogen", "Phosphorus", "Potassium", "pH",
                 "Rainfall", "Temperature", "Season_num",
                 "Area_log", "Crop_enc"]

    def __init__(self):
        self.model = None
        self.le_crop = LabelEncoder()
        self.mae = None
        self.r2  = None
        self._residuals = []

    # Map Kaggle crop label names to our calendar crop names
    KAGGLE_TO_CALENDAR = {
        "rice": "Rice", "maize": "Maize", "chickpea": "Gram",
        "kidneybeans": "Gram", "pigeonpeas": "Arhar", "mothbeans": "Gram",
        "mungbean": "Gram", "blackgram": "Gram", "lentil": "Gram",
        "cotton": "Cotton", "jute": "Arhar",
        "pomegranate": None, "banana": None, "mango": None, "grapes": None,
        "watermelon": None, "muskmelon": None, "apple": None,
        "orange": None, "papaya": None, "coconut": None, "coffee": None,
    }

    def _build_data(self, loader: CropDataLoader) -> pd.DataFrame:
        """Merge yield + fertilizer datasets to build training frame."""  
        frames = []
        for state in ["Uttar Pradesh", "Madhya Pradesh", "Punjab"]:
            try:
                ydf = loader.load_yield_data(state)
            except Exception:
                continue
            fdf = loader.load_fertilizer()

            dist_col = "District " if "District " in ydf.columns else "District"
            ydf["DIST_KEY"] = ydf[dist_col].astype(str).str.upper().str.strip()
            fdf["DIST_KEY"] = fdf["District_Name"].astype(str).str.upper().str.strip()

            # Standardise crop name for join
            ydf["CROP_KEY"] = ydf["Crop"].astype(str).str.strip()
            fdf["CROP_KEY"] = fdf["Crop"].astype(str).str.strip()

            # Get median NPK per crop (avoid Cartesian product)
            npk_per_crop = (
                fdf[["CROP_KEY", "Nitrogen", "Phosphorus", "Potassium", "pH"]]
                .groupby("CROP_KEY", as_index=False)
                .median(numeric_only=True)
            )
            merged = ydf.merge(npk_per_crop, on="CROP_KEY", how="left")
            area_col = "Area " if "Area " in merged.columns else "Area"
            merged["Season_num"] = (merged["Season"].str.strip() == "Kharif").astype(int)
            merged["Area_log"]   = np.log1p(merged[area_col].fillna(1.0))
            target_col = "Yield"
            if target_col not in merged.columns:
                continue
            merged = merged.dropna(subset=[target_col])
            merged = merged[merged[target_col] > 0]
            # Yield in dataset is tonnes/ha — convert to kg/ha
            merged["Yield"] = merged["Yield"] * 1000.0
            frames.append(merged)

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def train(self, loader: CropDataLoader):
        print("  [YieldPredictor] Building training data ...")
        df = self._build_data(loader)
        if len(df) < 50:
            print("  [YieldPredictor] Insufficient data.")
            return

        df["Crop_enc"] = self.le_crop.fit_transform(
            df["CROP_KEY"].fillna("Unknown"))

        feat_cols = [f for f in ["Nitrogen", "Phosphorus", "Potassium", "pH",
                                  "Rainfall", "Temperature", "Season_num",
                                  "Area_log", "Crop_enc"]
                     if f in df.columns]

        X = df[feat_cols].copy()
        y = df["Yield"].values
        self._feat_cols = feat_cols

        # Impute missing values
        from sklearn.impute import SimpleImputer
        imp = SimpleImputer(strategy="median")
        X_imp = imp.fit_transform(X)
        self._imputer = imp

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_imp, y, test_size=0.2, random_state=42)

        if XGB_AVAILABLE:
            self.model = XGBRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=0)
        else:
            self.model = GradientBoostingRegressor(
                n_estimators=300, max_depth=6, learning_rate=0.05,
                random_state=42)

        self.model.fit(X_tr, y_tr)
        y_pred = self.model.predict(X_te)
        self.mae = mean_absolute_error(y_te, y_pred)
        self.r2  = r2_score(y_te, y_pred)
        self._residuals = list(np.abs(y_te - y_pred))
        print(f"  [YieldPredictor] MAE={self.mae:.1f} kg/ha | R²={self.r2:.3f} | "
              f"Training rows={len(df):,}")

    def predict(self, N, P, K, pH, rainfall, temp, season_num,
                area, crop_name) -> tuple:
        """Returns (predicted_yield_kg_ha, ci_lower, ci_upper)."""
        if self.model is None:
            return 2000.0, 1500.0, 2500.0

        try:
            crop_enc = self.le_crop.transform([crop_name])[0]
        except ValueError:
            crop_enc = 0

        area_log = np.log1p(area)
        feat_vals = []
        for col in self._feat_cols:
            v = {"Nitrogen": N, "Phosphorus": P, "Potassium": K,
                 "pH": pH, "Rainfall": rainfall, "Temperature": temp,
                 "Season_num": season_num, "Area_log": area_log,
                 "Crop_enc": crop_enc}.get(col, 0.0)
            feat_vals.append(v)

        X = self._imputer.transform([feat_vals])
        pred = float(self.model.predict(X)[0])
        pred = max(0.0, pred)

        # Confidence interval from residual distribution
        ci_margin = np.percentile(self._residuals, 75) if self._residuals else pred * 0.2
        return round(pred, 1), round(max(0, pred - ci_margin), 1), round(pred + ci_margin, 1)


# ══════════════════════════════════════════════════════════════════════════════
# RECOMMENDER MODEL (Random Forest on Kaggle dataset)
# ══════════════════════════════════════════════════════════════════════════════

class CropRecommender:
    """
    Random Forest classifier trained on Kaggle Crop Recommendation dataset.
    Maps: [N, P, K, temperature, humidity, pH, rainfall] → crop label.
    Provides probability over 22 crop classes.
    """

    def __init__(self):
        self.model    = None
        self.classes_ = []
        self.accuracy = None
        self._scaler  = StandardScaler()

    def train(self, loader: CropDataLoader):
        print("  [CropRecommender] Training on Kaggle dataset ...")
        try:
            df = loader.load_kaggle_rec()
        except FileNotFoundError:
            print("  [CropRecommender] Kaggle dataset not found — using fallback.")
            return

        feature_cols = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        available = [c for c in feature_cols if c in df.columns]
        if "label" not in df.columns or len(available) < 3:
            print("  [CropRecommender] Unexpected column format.")
            return

        X = df[available].fillna(df[available].median())
        y = df["label"].astype(str).str.strip()
        self._feature_cols = available

        X_sc = self._scaler.fit_transform(X)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_sc, y, test_size=0.2, random_state=42, stratify=y)

        self.model = RandomForestClassifier(
            n_estimators=200, max_depth=None,
            min_samples_leaf=2, random_state=42, n_jobs=-1)
        self.model.fit(X_tr, y_tr)
        self.classes_ = list(self.model.classes_)
        y_pred = self.model.predict(X_te)
        self.accuracy = accuracy_score(y_te, y_pred)
        print(f"  [CropRecommender] Accuracy={self.accuracy:.3f} | "
              f"Crops={len(self.classes_)} | Rows={len(df)}")

    def predict_proba(self, N, P, K, temperature, humidity, pH, rainfall
                      ) -> dict:
        """Returns {crop: probability} dict. Kaggle N/P/K are kg/ha scale."""
        if self.model is None:
            return {}
        vals = {"N": N, "P": P, "K": K, "temperature": temperature,
                "humidity": humidity, "ph": pH, "rainfall": rainfall}
        row = np.array([[vals.get(c, 0.0) for c in self._feature_cols]])
        row_sc = self._scaler.transform(row)
        proba  = self.model.predict_proba(row_sc)[0]
        return {cls: float(prob) for cls, prob in zip(self.classes_, proba)}


# ══════════════════════════════════════════════════════════════════════════════
# MAIN CROP PREDICTION AGENT
# ══════════════════════════════════════════════════════════════════════════════

class CropPredictionAgent:
    """
    Trust-Aware Crop Prediction Agent.

    INFORMATION FLOW — query(state, district, month, year, N, P, K, pH):
    ─────────────────────────────────────────────────────────────────────
    1. IoT Override: Fetch trust-weighted NPK + soil_moisture from IoT dataset
       for the query district. If trust_score > 0.5, override input N/P/K.

    2. Weather Context: Fetch monthly RH, Tmax, Tmin, Solar for the district
       from NASA POWER aggregated CSV.

    3. Crop Calendar Filtering: Get crops valid for the current season/month.

    4. RF Recommender: For each candidate crop, get P(crop | N, P, K, T, RH, pH, R).

    5. Yield Prediction: For each candidate crop, XGBoost predicts yield (kg/ha).

    6. Ensemble Scoring:
       score = 0.6 × RF_probability + 0.4 × normalized_yield

    7. Top-3 Selection: Sort by score, return top 3.

    8. NPK Deficiency Check: Compare effective NPK vs OPTIMAL_NPK ranges.

    9. SHAP: For top recommended crop, explain drivers.

    10. Risk flags: drought risk (low rain), heat stress, pH stress.
    """

    def __init__(self, base_dir: str = BASE_DIR):
        self.loader    = CropDataLoader(base_dir)
        self.yield_mdl = YieldPredictor()
        self.rec_mdl   = CropRecommender()
        self._trained  = False

    def train(self):
        if self._trained:
            return
        print("\n[CropPredictionAgent] Training models ...")
        self.yield_mdl.train(self.loader)
        self.rec_mdl.train(self.loader)
        self._trained = True
        print("[CropPredictionAgent] Training complete.\n")

    # ── IoT Trust Integration ─────────────────────────────────────────────
    def _get_iot_context(self, state: str, district: str
                         ) -> tuple[float, float, float, float, float]:
        """Returns (trust_score, N, P, K, soil_moisture) trust-weighted."""
        try:
            iot = self.loader.load_iot()
            mask = (
                (iot["state"] == state) &
                (iot["district"].str.upper() == district.upper()) &
                (iot["is_faulty"] == 0) &
                (iot["trust_score"] > 0.5)
            )
            sub = iot[mask].dropna(subset=["npk_N_kg_ha", "trust_score"])
            if sub.empty:
                return 0.5, 0.0, 0.0, 0.0, 0.0
            w = sub["trust_score"]
            wN  = float((sub["npk_N_kg_ha"] * w).sum() / w.sum()) if "npk_N_kg_ha" in sub else 0.0
            wP  = float((sub["npk_P_kg_ha"] * w).sum() / w.sum()) if "npk_P_kg_ha" in sub else 0.0
            wK  = float((sub["npk_K_kg_ha"] * w).sum() / w.sum()) if "npk_K_kg_ha" in sub else 0.0
            wSM = float((sub["soil_moisture_pct"] * w).sum() / w.sum()) if "soil_moisture_pct" in sub else 0.0
            ts  = float(w.mean())
            return ts, wN, wP, wK, wSM
        except Exception:
            return 0.5, 0.0, 0.0, 0.0, 0.0

    # ── Weather Context ────────────────────────────────────────────────────
    def _get_weather(self, state: str, district: str, month: int, year: int
                     ) -> tuple[float, float, float]:
        """Returns (temp, humidity, rainfall_proxy)."""
        try:
            wdf = self.loader.load_weather(state)
            wdf["DIST_KEY"] = wdf["DISTRICT"].str.upper().str.strip()
            row = wdf[(wdf["DIST_KEY"] == district.upper()) &
                      (wdf["MONTH"] == month) &
                      (wdf["YEAR"]  == year)]
            if row.empty:
                row = wdf[wdf["MONTH"] == month]
            if row.empty:
                return 28.0, 65.0, 800.0
            temp = float(((row["T2M_MAX_mean"] + row["T2M_MIN_mean"]) / 2).mean())
            rh   = float(row["RH2M_mean"].mean())
            # Annual rainfall proxy: use yield dataset
            try:
                ydf = self.loader.load_yield_data(state)
                dist_col = "District " if "District " in ydf.columns else "District"
                ydf["DK"] = ydf[dist_col].astype(str).str.upper().str.strip()
                rain = float(ydf[ydf["DK"] == district.upper()]["Rainfall"].mean())
            except Exception:
                rain = 800.0
            return round(temp, 2), round(rh, 2), round(rain, 2)
        except Exception:
            return 28.0, 65.0, 800.0

    # ── NPK Deficiency Check ───────────────────────────────────────────────
    def _npk_advice(self, crop: str, N: float, P: float, K: float,
                    pH: float) -> tuple[str, str]:
        npk_opt = OPTIMAL_NPK.get(crop, OPTIMAL_NPK["Default"])
        ph_opt  = OPTIMAL_PH.get(crop,  OPTIMAL_PH["Default"])

        advices = []
        if N < npk_opt["N"][0] * 0.8:
            gap = round(npk_opt["N"][0] - N, 1)
            advices.append(f"Low N — apply {gap} kg/ha more Nitrogen (Urea/CAN)")
        if P < npk_opt["P"][0] * 0.8:
            gap = round(npk_opt["P"][0] - P, 1)
            advices.append(f"Low P — apply {gap} kg/ha more Phosphorus (DAP/SSP)")
        if K < npk_opt["K"][0] * 0.8:
            gap = round(npk_opt["K"][0] - K, 1)
            advices.append(f"Low K — apply {gap} kg/ha more Potassium (MOP)")

        npk_str = "; ".join(advices) if advices else "NPK levels adequate"

        ph_str = "Soil pH optimal"
        if pH < ph_opt[0]:
            ph_str = f"Acidic soil (pH {pH:.1f}) — apply lime at 2-4 t/ha"
        elif pH > ph_opt[1]:
            ph_str = f"Alkaline soil (pH {pH:.1f}) — apply gypsum/sulphur"

        return npk_str, ph_str

    # ── Risk Flags ────────────────────────────────────────────────────────
    def _risk_flags(self, temp: float, rh: float, rainfall: float,
                    N: float, pH: float) -> List[str]:
        flags = []
        if rainfall < 400:  flags.append("Drought Risk — rainfall < 400mm")
        if temp > 38:       flags.append(f"Heat Stress — temp {temp:.1f}°C > 38°C")
        if temp < 8:        flags.append(f"Cold Stress — temp {temp:.1f}°C < 8°C")
        if rh > 85:         flags.append("Disease Risk — humidity > 85%")
        if N < 30:          flags.append("Severe N Deficiency — soil may be degraded")
        if pH < 5.5:        flags.append("Severe Soil Acidity — pH < 5.5")
        if pH > 8.5:        flags.append("Severe Alkalinity — pH > 8.5")
        return flags

    # ── Main Query Method ─────────────────────────────────────────────────
    def query(self,
              state:    str,
              district: str,
              month:    int,
              year:     int   = 2023,
              N:        float = 90.0,
              P:        float = 40.0,
              K:        float = 40.0,
              pH:       float = 7.0,
              area_ha:  float = 1.0,
              current_crop: str = None) -> CropPredictionReport:

        if not self._trained:
            self.train()

        report = CropPredictionReport(
            state=state, district=district,
            query_month=month, query_year=year)

        # ── 1. IoT Trust Override ──────────────────────────────────────────
        ts, iot_N, iot_P, iot_K, iot_SM = self._get_iot_context(state, district)
        report.iot_trust_score   = round(ts, 3)
        report.iot_N_kg_ha       = round(iot_N, 2)
        report.iot_P_kg_ha       = round(iot_P, 2)
        report.iot_K_kg_ha       = round(iot_K, 2)
        report.iot_soil_moisture = round(iot_SM, 2)

        # If IoT trust is high enough AND readings are non-zero → override
        if ts > 0.6 and iot_N > 0:
            eff_N = round(0.6 * iot_N + 0.4 * N, 2)
            eff_P = round(0.6 * iot_P + 0.4 * P, 2)
            eff_K = round(0.6 * iot_K + 0.4 * K, 2)
        else:
            eff_N, eff_P, eff_K = N, P, K

        # ── 2. Weather context ─────────────────────────────────────────────
        temp, humidity, rainfall = self._get_weather(state, district, month, year)
        report.effective_N        = eff_N
        report.effective_P        = eff_P
        report.effective_K        = eff_K
        report.effective_pH       = pH
        report.effective_rainfall  = rainfall
        report.effective_temp      = temp
        report.effective_humidity  = humidity

        # ── 3. Candidate crops from calendar ──────────────────────────────
        calendar = self.loader.load_calendar()
        cal_state = calendar[calendar["state"] == state]

        # Determine current season from month
        # Kharif: Jun(6)–Oct(10) | Rabi: Oct(10)–Apr(4) | Annual: year-round
        if month in range(6, 11):
            season_filter = ["Kharif", "Annual"]
            season_num = 1
        else:
            season_filter = ["Rabi", "Annual"]
            season_num = 0

        # Only use crops from THIS state's calendar — prevents off-state suggestions
        valid_crops = cal_state[
            cal_state["season"].isin(season_filter)]["crop"].tolist()

        # RF Recommender on Kaggle dataset → map kaggle labels → our crop names
        rf_proba_raw = self.rec_mdl.predict_proba(
            eff_N, eff_P, eff_K, temp, humidity, pH, rainfall)

        # Map Kaggle labels to calendar crop names and aggregate probabilities
        rf_proba = {}  # {CalendarCropName: max_probability}
        for kaggle_crop, prob in rf_proba_raw.items():
            mapped = YieldPredictor.KAGGLE_TO_CALENDAR.get(kaggle_crop)
            if mapped and mapped in valid_crops:
                rf_proba[mapped] = max(rf_proba.get(mapped, 0.0), prob)

        # Final candidates = only state-valid seasonal crops
        if current_crop:
            all_candidates = [current_crop]
        else:
            all_candidates = valid_crops  # strictly limit to state calendar

        # ── 4. Yield prediction + ensemble scoring ────────────────────────
        results = []
        for crop in all_candidates:
            try:
                cal_row = cal_state[cal_state["crop"] == crop]
                g_days  = int(cal_row["growth_days_approx"].values[0]) \
                          if not cal_row.empty else 120
                crop_season = str(cal_row["season"].values[0]) \
                              if not cal_row.empty else "Kharif"

                # Yield prediction
                yld, ci_lo, ci_hi = self.yield_mdl.predict(
                    eff_N, eff_P, eff_K, pH, rainfall, temp,
                    season_num, area_ha, crop)

                # RF probability — use mapped probability or small prior
                rf_prob = rf_proba.get(crop, 0.01)

                # Ensemble score — normalise yield (kg/ha) to 0–1
                max_yld = 8000.0
                norm_yld = min(1.0, max(0.0, yld) / max_yld)
                score = 0.6 * rf_prob + 0.4 * norm_yld

                # NPK advice
                npk_adv, ph_adv = self._npk_advice(crop, eff_N, eff_P, eff_K, pH)

                results.append(CropResult(
                    crop=crop,
                    predicted_yield_kg_ha=yld,
                    yield_ci_lower=ci_lo,
                    yield_ci_upper=ci_hi,
                    ensemble_score=round(score, 4),
                    rf_probability=round(rf_prob, 4),
                    season=crop_season,
                    growth_days=g_days,
                    npk_advice=npk_adv,
                    ph_advice=ph_adv,
                ))
            except Exception:
                continue

        # Rank and pick Top 3
        results.sort(key=lambda r: r.ensemble_score, reverse=True)
        for i, r in enumerate(results[:3]):
            r.rank = i + 1
        report.top_crops = results[:3]

        # ── 5. SHAP for top crop ──────────────────────────────────────────
        if SHAP_AVAILABLE and self.yield_mdl.model is not None and results:
            try:
                top_crop = results[0].crop
                try:
                    crop_enc = self.yield_mdl.le_crop.transform([top_crop])[0]
                except ValueError:
                    crop_enc = 0
                area_log = np.log1p(area_ha)
                vals = {"Nitrogen": eff_N, "Phosphorus": eff_P, "Potassium": eff_K,
                        "pH": pH, "Rainfall": rainfall, "Temperature": temp,
                        "Season_num": season_num, "Area_log": area_log,
                        "Crop_enc": crop_enc}
                feat_vals = [vals.get(c, 0.0) for c in self.yield_mdl._feat_cols]
                X_shap = self.yield_mdl._imputer.transform([feat_vals])
                explainer = shap.TreeExplainer(self.yield_mdl.model)
                sv = explainer.shap_values(X_shap)
                top5 = sorted(
                    zip(self.yield_mdl._feat_cols, np.abs(sv[0]).tolist()),
                    key=lambda x: x[1], reverse=True)[:5]
                report.shap_top_features = {k: round(v, 4) for k, v in top5}
            except Exception as e:
                report.shap_top_features = {"note": f"SHAP error: {e}"}

        # ── 6. Model confidence ───────────────────────────────────────────
        r2 = self.yield_mdl.r2 or 0
        acc = self.rec_mdl.accuracy or 0
        if r2 > 0.7 and acc > 0.8:
            report.model_confidence = "High"
        elif r2 > 0.5 and acc > 0.6:
            report.model_confidence = "Medium"
        else:
            report.model_confidence = "Low"
        report.yield_model_mae    = round(self.yield_mdl.mae or 0, 2)
        report.yield_model_r2     = round(r2, 3)
        report.rec_model_accuracy = round(acc, 3)

        # ── 7. Risk flags ─────────────────────────────────────────────────
        report.risk_flags = self._risk_flags(temp, humidity, rainfall, eff_N, pH)

        # ── 8. Overall advice ─────────────────────────────────────────────
        if current_crop:
            header_text = f"  Yield Prediction for Target Crop: {current_crop}"
        else:
            top_names = [r.crop for r in report.top_crops]
            header_text = f"  Top Recommended Crops for {state}: {', '.join(top_names)}"

        report.overall_advice = (
            f"For {district}, {state} | Month {month}, {year}\n"
            f"  Season: {'Kharif (Jun-Oct)' if season_num == 1 else 'Rabi (Oct-Apr)'}\n"
            f"  Effective inputs: N={eff_N:.0f} kg/ha | P={eff_P:.0f} kg/ha | "
            f"K={eff_K:.0f} kg/ha | pH={pH:.1f}\n"
            f"  Climate:  Temp={temp:.1f}°C | RH={humidity:.0f}% | "
            f"Rainfall={rainfall:.0f} mm/yr\n"
            f"  IoT Trust Score: {ts:.2f} (NPK overridden from IoT: "
            f"{'Yes' if ts > 0.6 and iot_N > 0 else 'No'})\n"
            f"{header_text}\n"
            + "\n".join([
                f"  [{r.rank}] {r.crop:12s} "
                f"Yield: {r.predicted_yield_kg_ha:,.0f} kg/ha "
                f"[{r.yield_ci_lower:,.0f}–{r.yield_ci_upper:,.0f}] | "
                f"Score: {r.ensemble_score:.3f} | {r.season} ({r.growth_days}d)\n"
                f"      NPK: {r.npk_advice}\n"
                f"      pH:  {r.ph_advice}"
                for r in report.top_crops
            ])
            + f"\n  Risk Flags: {report.risk_flags if report.risk_flags else ['None']}"
            + f"\n  Model Confidence: {report.model_confidence} "
            f"(Yield MAE={self.yield_mdl.mae:.0f} kg/ha | R²={r2:.3f} | "
            f"RF Acc={acc:.3f})"
        )

        return report


# ══════════════════════════════════════════════════════════════════════════════
# DEMO
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("="*65)
    print("  CROP PREDICTION AGENT — Trust-Aware Multi-Agent System")
    print("="*65)

    agent = CropPredictionAgent()
    agent.train()

    test_queries = [
        # (state,             district,   month, year,  N,    P,    K,   pH)
        ("Uttar Pradesh",  "Lucknow",    11, 2022,  90.0, 40.0, 40.0, 7.2),
        ("Madhya Pradesh", "Bhopal",      7, 2022, 120.0, 60.0, 50.0, 6.8),
        ("Punjab",         "Ludhiana",   11, 2022, 130.0, 60.0, 45.0, 7.8),
        ("Uttar Pradesh",  "Varanasi",    7, 2022,  70.0, 35.0, 35.0, 6.5),
    ]

    for state, district, month, year, N, P, K, pH in test_queries:
        print(f"\n{'─'*65}")
        print(f"  Query: {district}, {state} | Month {month}, {year}")
        print(f"  Input: N={N} | P={P} | K={K} | pH={pH}")
        print(f"{'─'*65}")
        try:
            report = agent.query(state, district, month, year, N, P, K, pH)
            print(report.overall_advice)
            if report.shap_top_features:
                print(f"\n  SHAP Top Features (yield model):")
                for feat, val in report.shap_top_features.items():
                    print(f"    {feat:20s}: {val}")
        except Exception as e:
            import traceback
            traceback.print_exc()

    print(f"\n{'='*65}")
    print("  Demo complete.")
    print("="*65)
