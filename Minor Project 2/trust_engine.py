"""
=============================================================================
TRUST ENGINE — Trust-Aware Multi-Agent Farming System
=============================================================================

ARCHITECTURE
============

                    ┌──────────────────────────────────────────────────────┐
                    │                    TRUST ENGINE                      │
                    │                                                      │
  [IoT Data Stream]─►│  Layer 1: Sensor Data Ingestion & Preprocessing    │
                    │  Layer 2: Fault Detection (XGBoost Classifier)      │
                    │           ├── Normal                                │
                    │           ├── Spike                                 │
                    │           ├── Drift                                 │
                    │           ├── Stuck_Value                           │
                    │           └── Dropout                               │
                    │  Layer 3: Trust Score Calculation (Beta Dist/Reg.)  │
                    │  Layer 4: SHAP Explainability                       │
                    └──────────────────┬───────────────────────────────────┘
                                       │
                    ┌──────────────────▼───────────────────────────────────┐
                    │               TrustReport                            │
                    │  - Fault prediction (Normal vs Fault type)           │
                    │  - Trust score (0.0 to 1.0)                          │
                    │  - SHAP feature importance for trust drop            │
                    │  - Sensor health recommendation                      │
                    └──────────────────────────────────────────────────────┘

DATASETS USED
=============
1. iot_sensor_trust_dataset.csv
   - Features: soil_moisture_pct, soil_temp_c, npk_N_kg_ha, npk_P_kg_ha, npk_K_kg_ha, 
               battery_pct, signal_strength_pct
   - Targets: fault_type, is_faulty, trust_score

INFORMATION FLOW
================
Step 1: Load IoT dataset and preprocess (handle NaNs for dropouts).
Step 2: Train XGBoost Classifier to predict fault_type.
Step 3: Train XGBoost Regressor to predict trust_score directly from features.
Step 4: Query function takes real-time sensor readings and predicts fault & trust.
Step 5: SHAP explains why a sensor got a low trust score.
"""

from __future__ import annotations
import os, warnings, json
import numpy as np
import pandas as pd
from dataclasses import dataclass, field, asdict

from typing import List, Optional

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
    from sklearn.preprocessing import LabelEncoder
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

# ══════════════════════════════════════════════════════════════════════════════
# DATACLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TrustReport:
    agent:              str   = "TrustEngine"
    sensor_id:          str   = ""
    state:              str   = ""
    district:           str   = ""
    
    # Input Readings
    battery_pct:        float = 0.0
    signal_strength:    float = 0.0
    soil_moisture:      float = 0.0
    
    # Predictions
    predicted_fault:    str   = "normal"
    fault_probability:  float = 0.0
    trust_score:        float = 1.0
    
    # Explainability
    shap_top_features:  dict  = field(default_factory=dict)
    recommendation:     str   = ""
    
    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

# ══════════════════════════════════════════════════════════════════════════════
# TRUST ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class TrustEngine:
    def __init__(self, base_dir: str = BASE_DIR):
        self.base = base_dir
        self.clf = None
        self.reg = None
        self.le_fault = LabelEncoder()
        self.imputer = SimpleImputer(strategy="median")
        
        self.features = [
            "soil_moisture_pct", "soil_temp_c", "npk_N_kg_ha", 
            "npk_P_kg_ha", "npk_K_kg_ha", "battery_pct", "signal_strength_pct"
        ]
        self._trained = False

    def train(self):
        if self._trained:
            return
        clf_p = os.path.join(self.base, "trust_clf.joblib")
        reg_p = os.path.join(self.base, "trust_reg.joblib")
        imp_p = os.path.join(self.base, "trust_imputer.joblib")
        le_p = os.path.join(self.base, "trust_le.joblib")
        if os.path.exists(clf_p) and os.path.exists(reg_p) and os.path.exists(imp_p) and os.path.exists(le_p):
            import joblib
            self.clf = joblib.load(clf_p)
            self.reg = joblib.load(reg_p)
            self.imputer = joblib.load(imp_p)
            self.le_fault = joblib.load(le_p)
            self._trained = True
            print("[TrustEngine] Loaded pre-trained models from disk.")
            return
        print("[TrustEngine] Loading dataset...")
        path = os.path.join(self.base, "iot_sensor_trust_dataset.csv")
        try:
            df = pd.read_csv(path, encoding="latin1")
        except FileNotFoundError:
            print("[TrustEngine] iot_sensor_trust_dataset.csv not found.")
            return

        print(f"[TrustEngine] Training on {len(df):,} rows...")
        
        # Prepare targets
        y_class = self.le_fault.fit_transform(df["fault_type"].fillna("normal"))
        y_reg = df["trust_score"].values
        
        # Prepare features
        X = df[self.features].copy()
        
        # Dropout faults have NaNs. We use an imputer to handle them so XGBoost can process.
        # Actually XGBoost can handle NaNs naturally, but we'll use imputer for compatibility.
        X_imp = self.imputer.fit_transform(X)
        
        X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te = train_test_split(
            X_imp, y_class, y_reg, test_size=0.2, random_state=42
        )
        
        # Train Classifier (Fault Type)
        if XGB_AVAILABLE:
            self.clf = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, eval_metric="mlogloss")
            self.reg = XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42)
        else:
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            self.clf = RandomForestClassifier(n_estimators=100, random_state=42)
            self.reg = RandomForestRegressor(n_estimators=100, random_state=42)
            
        self.clf.fit(X_tr, yc_tr)
        self.reg.fit(X_tr, yr_tr)
        
        # Evaluate
        yc_pred = self.clf.predict(X_te)
        yr_pred = self.reg.predict(X_te)
        
        acc = accuracy_score(yc_te, yc_pred)
        mae = mean_absolute_error(yr_te, yr_pred)
        r2 = r2_score(yr_te, yr_pred)
        
        print(f"[TrustEngine] Fault Classifier Accuracy: {acc:.3f}")
        print(f"[TrustEngine] Trust Score Regressor MAE: {mae:.3f} | R2: {r2:.3f}")
        self._trained = True

    def query(self, sensor_id: str, state: str, district: str,
              soil_moisture: float, soil_temp: float, N: float, P: float, K: float,
              battery: float, signal: float) -> TrustReport:
        if not self._trained:
            self.train()
            
        report = TrustReport(sensor_id=sensor_id, state=state, district=district,
                             battery_pct=battery, signal_strength=signal, soil_moisture=soil_moisture)
        
        feat_vals = [soil_moisture, soil_temp, N, P, K, battery, signal]
        # Check for NaN (simulating dropout)
        feat_vals = [np.nan if v is None else v for v in feat_vals]
        
        X = self.imputer.transform([feat_vals])
        
        # Predict Fault Type
        if self.clf is not None:
            pred_class = self.clf.predict(X)[0]
            fault_type = self.le_fault.inverse_transform([pred_class])[0]
            proba = np.max(self.clf.predict_proba(X)[0])
            report.predicted_fault = fault_type
            report.fault_probability = float(proba)
            
        # Predict Trust Score
        if self.reg is not None:
            score = float(self.reg.predict(X)[0])
            report.trust_score = round(max(0.0, min(1.0, score)), 3)
            
        # Recommendations
        if report.trust_score > 0.8:
            report.recommendation = "Sensor is healthy. Trust readings."
        elif report.trust_score > 0.5:
            report.recommendation = f"Moderate trust. Possible {report.predicted_fault}. Monitor closely."
        else:
            if "battery" in report.predicted_fault or battery < 20:
                report.recommendation = "Low trust! Battery critical. Replace battery."
            elif "signal" in report.predicted_fault or signal < 30:
                report.recommendation = "Low trust! Poor signal. Check connectivity."
            else:
                report.recommendation = f"Low trust! Detected {report.predicted_fault}. Discard readings and inspect sensor."
                
        # SHAP
        if SHAP_AVAILABLE and self.reg is not None:
            try:
                explainer = shap.TreeExplainer(self.reg)
                sv = explainer.shap_values(X)
                shap_vals = np.abs(sv[0]) if hasattr(sv, '__len__') else np.abs(sv)
                top3 = sorted(zip(self.features, shap_vals.tolist()), key=lambda x: x[1], reverse=True)[:3]
                report.shap_top_features = {k: round(v, 4) for k, v in top3}
            except Exception as e:
                report.shap_top_features = {"note": f"SHAP error: {e}"}
                
        return report

# ══════════════════════════════════════════════════════════════════════════════
# DEMO
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("="*65)
    print("  TRUST ENGINE — Trust-Aware Multi-Agent Farming System")
    print("="*65)
    
    engine = TrustEngine()
    engine.train()
    
    print("\n" + "─"*65)
    print("  Testing various sensor states:")
    print("─"*65)
    
    # Normal sensor
    rep1 = engine.query("SEN_001", "UP", "Lucknow", 35.0, 26.0, 120.0, 45.0, 50.0, 85.0, 90.0)
    print(f"\n[Test 1] Healthy Sensor:")
    print(f"  Predicted Fault: {rep1.predicted_fault} ({rep1.fault_probability*100:.1f}%)")
    print(f"  Trust Score: {rep1.trust_score}")
    print(f"  Advice: {rep1.recommendation}")
    
    # Low battery / drift
    rep2 = engine.query("SEN_002", "UP", "Lucknow", 35.0, 26.0, 120.0, 45.0, 50.0, 15.0, 85.0)
    print(f"\n[Test 2] Low Battery:")
    print(f"  Predicted Fault: {rep2.predicted_fault} ({rep2.fault_probability*100:.1f}%)")
    print(f"  Trust Score: {rep2.trust_score}")
    print(f"  Advice: {rep2.recommendation}")
    print(f"  SHAP Drivers: {rep2.shap_top_features}")
    
    # Stuck value / spike
    rep3 = engine.query("SEN_003", "UP", "Lucknow", 99.9, 99.9, 999.0, 999.0, 999.0, 50.0, 50.0)
    print(f"\n[Test 3] Erroneous Readings (Spike/Stuck):")
    print(f"  Predicted Fault: {rep3.predicted_fault} ({rep3.fault_probability*100:.1f}%)")
    print(f"  Trust Score: {rep3.trust_score}")
    print(f"  Advice: {rep3.recommendation}")
    
    # Dropout
    rep4 = engine.query("SEN_004", "UP", "Lucknow", None, None, None, None, None, 0.0, 0.0)
    print(f"\n[Test 4] Sensor Dropout (None values):")
    print(f"  Predicted Fault: {rep4.predicted_fault} ({rep4.fault_probability*100:.1f}%)")
    print(f"  Trust Score: {rep4.trust_score}")
    print(f"  Advice: {rep4.recommendation}")
