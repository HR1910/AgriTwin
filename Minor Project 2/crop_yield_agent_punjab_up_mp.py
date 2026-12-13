"""
Crop Yield & Production Agent
Scope: Punjab, Uttar Pradesh, Madhya Pradesh

Run in Google Colab:
    !pip install pandas numpy scikit-learn xgboost shap joblib

Then:
    from crop_yield_agent_punjab_up_mp import CropYieldProductionAgent
    import pandas as pd

    df = pd.read_csv("dataset_punjab_up_mp.csv")
    agent = CropYieldProductionAgent()
    print(agent.train(df))

    result = agent.analyze(
        state="Punjab",
        district="Ludhiana",
        crop="Wheat",
        season="Rabi",
        area=1000,
        rainfall=450,
        temperature=21,
        crop_year=2020
    )
    print(result)
"""

from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


@dataclass
class AgentResult:
    agent: str
    state: str
    district: str
    crop: str
    season: str
    crop_year: int
    area: float
    predicted_yield: float
    estimated_production: float
    historical_baseline_yield: float
    yield_change_percent: float
    risk_level: str
    recommendation: str
    model_confidence: str
    top_factors: list
    trust_input_ready: bool


class CropYieldProductionAgent:
    """
    Crop Yield & Production Agent restricted to:
      - Punjab
      - Uttar Pradesh
      - Madhya Pradesh

    Target:
      Yield

    Production is NOT used as an input because:
      Yield = Production / Area

    Using Production as an input would create target leakage.
    """

    ALLOWED_STATES = ["Punjab", "Uttar Pradesh", "Madhya Pradesh"]

    REQUIRED_COLUMNS = [
        "State", "District", "Crop", "Crop_Year",
        "Season", "Area", "Production",
        "Yield", "Rainfall", "Temperature"
    ]

    FEATURES = [
        "State", "District", "Crop", "Crop_Year",
        "Season", "Area", "Rainfall", "Temperature"
    ]

    CATEGORICAL = ["State", "District", "Crop", "Season"]
    NUMERIC = ["Crop_Year", "Area", "Rainfall", "Temperature"]

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None
        self.preprocessor = None
        self.pipeline = None
        self.training_data = None
        self.metrics = None
        self.feature_names_ = None
        self.explainer = None

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Remove accidental whitespace from column names
        df.columns = [str(c).strip() for c in df.columns]

        missing = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        # Clean categorical fields
        for col in self.CATEGORICAL:
            df[col] = df[col].astype(str).str.strip()

        # Numeric conversion
        for col in self.NUMERIC + ["Production", "Yield"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Restrict to the three project states
        df = df[df["State"].isin(self.ALLOWED_STATES)].copy()

        # Valid training observations
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=["Area", "Yield"])

        df = df[df["Area"] > 0]
        df = df[df["Yield"] >= 0]

        return df.drop_duplicates().reset_index(drop=True)

    def train(self, df: pd.DataFrame, test_size: float = 0.2) -> Dict[str, float]:
        df = self._clean(df)

        if len(df) < 100:
            raise ValueError(
                f"Only {len(df)} usable rows found. "
                "At least 100 rows are recommended."
            )

        self.training_data = df.copy()

        X = df[self.FEATURES]
        y = df["Yield"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=self.random_state
        )

        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ))
        ])

        self.preprocessor = ColumnTransformer([
            ("num", numeric_pipe, self.NUMERIC),
            ("cat", categorical_pipe, self.CATEGORICAL)
        ])

        self.model = XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=self.random_state,
            n_jobs=-1
        )

        self.pipeline = Pipeline([
            ("preprocessor", self.preprocessor),
            ("model", self.model)
        ])

        self.pipeline.fit(X_train, y_train)

        predictions = self.pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        self.metrics = {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "training_rows": int(len(X_train)),
            "testing_rows": int(len(X_test))
        }

        # SHAP explainer
        if SHAP_AVAILABLE:
            try:
                transformed_train = self.pipeline.named_steps[
                    "preprocessor"
                ].transform(X_train)

                booster = self.pipeline.named_steps["model"]
                self.explainer = shap.TreeExplainer(booster)

                feature_names = self.pipeline.named_steps[
                    "preprocessor"
                ].get_feature_names_out()

                self.feature_names_ = list(feature_names)
            except Exception:
                self.explainer = None

        return self.metrics

    def _historical_baseline(
        self,
        state: str,
        district: str,
        crop: str,
        season: str
    ) -> float:

        d = self.training_data

        # Most specific -> broadest fallback
        filters = [
            (d["State"] == state) &
            (d["District"] == district) &
            (d["Crop"] == crop) &
            (d["Season"] == season),

            (d["State"] == state) &
            (d["Crop"] == crop) &
            (d["Season"] == season),

            (d["Crop"] == crop) &
            (d["Season"] == season),

            (d["Crop"] == crop),

            (d["State"] == state),

            pd.Series(True, index=d.index)
        ]

        for mask in filters:
            values = d.loc[mask, "Yield"].dropna()
            if len(values) >= 3:
                return float(values.mean())

        return float(d["Yield"].mean())

    @staticmethod
    def _risk(change_percent: float) -> str:
        # Project-defined thresholds, not universal agricultural standards.
        if change_percent <= -10:
            return "HIGH"
        if change_percent <= -5:
            return "MODERATE"
        if change_percent < 5:
            return "NORMAL"
        if change_percent < 10:
            return "GOOD"
        return "VERY GOOD"

    @staticmethod
    def _recommendation(risk: str) -> str:
        recommendations = {
            "HIGH": (
                "Investigate possible yield constraints such as unfavorable "
                "weather, water stress, nutrient issues, disease, or poor "
                "crop management. Coordinate with the Irrigation, Soil-Health "
                "and Pest/Disease Agents."
            ),
            "MODERATE": (
                "Monitor crop and weather conditions closely and review "
                "irrigation, nutrient and disease-management decisions."
            ),
            "NORMAL": (
                "Expected yield is close to the historical baseline. "
                "Continue normal crop monitoring and management."
            ),
            "GOOD": (
                "Expected yield is above the historical baseline. "
                "Maintain current management while monitoring weather and crop health."
            ),
            "VERY GOOD": (
                "Expected yield is substantially above the historical baseline. "
                "Maintain favorable management conditions and monitor for "
                "late-season risks."
            )
        }
        return recommendations[risk]

    @staticmethod
    def _confidence(r2: float) -> str:
        # Simple project-level interpretation.
        if r2 >= 0.75:
            return "HIGH"
        if r2 >= 0.50:
            return "MEDIUM"
        return "LOW"

    def _shap_factors(self, X_one: pd.DataFrame) -> list:
        if self.explainer is None or self.feature_names_ is None:
            return []

        try:
            transformed = self.pipeline.named_steps[
                "preprocessor"
            ].transform(X_one)

            shap_values = self.explainer.shap_values(transformed)
            values = np.asarray(shap_values)[0]

            idx = np.argsort(np.abs(values))[::-1][:5]

            factors = []
            for i in idx:
                factors.append({
                    "feature": self.feature_names_[i],
                    "impact": float(values[i]),
                    "direction": (
                        "increases prediction"
                        if values[i] > 0
                        else "decreases prediction"
                    )
                })

            return factors

        except Exception:
            return []

    def analyze(
        self,
        state: str,
        district: str,
        crop: str,
        season: str,
        area: float,
        rainfall: float,
        temperature: float,
        crop_year: int = 2020
    ) -> Dict[str, Any]:

        if self.pipeline is None:
            raise RuntimeError("Train the agent first using agent.train(df).")

        state = str(state).strip()
        district = str(district).strip()
        crop = str(crop).strip()
        season = str(season).strip()

        if state not in self.ALLOWED_STATES:
            raise ValueError(
                f"State must be one of: {self.ALLOWED_STATES}"
            )

        input_df = pd.DataFrame([{
            "State": state,
            "District": district,
            "Crop": crop,
            "Crop_Year": crop_year,
            "Season": season,
            "Area": area,
            "Rainfall": rainfall,
            "Temperature": temperature
        }])

        predicted_yield = float(self.pipeline.predict(input_df)[0])
        predicted_yield = max(0.0, predicted_yield)

        baseline = self._historical_baseline(
            state, district, crop, season
        )

        if baseline > 0:
            change_percent = (
                (predicted_yield - baseline) / baseline
            ) * 100
        else:
            change_percent = 0.0

        risk = self._risk(change_percent)

        # Assumes Area and Yield units are compatible with the dataset.
        estimated_production = float(area * predicted_yield)

        result = AgentResult(
            agent="Crop Yield & Production Agent",
            state=state,
            district=district,
            crop=crop,
            season=season,
            crop_year=int(crop_year),
            area=float(area),
            predicted_yield=round(predicted_yield, 4),
            estimated_production=round(estimated_production, 4),
            historical_baseline_yield=round(baseline, 4),
            yield_change_percent=round(change_percent, 2),
            risk_level=risk,
            recommendation=self._recommendation(risk),
            model_confidence=self._confidence(self.metrics["R2"]),
            top_factors=self._shap_factors(input_df),
            trust_input_ready=True
        )

        return asdict(result)

    def summary(self) -> Dict[str, Any]:
        return {
            "agent": "Crop Yield & Production Agent",
            "states": self.ALLOWED_STATES,
            "target": "Yield",
            "features": self.FEATURES,
            "production_calculation": "Area × Predicted Yield",
            "metrics": self.metrics
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Train and test the Crop Yield & Production Agent "
                    "for Punjab, Uttar Pradesh and Madhya Pradesh."
    )
    parser.add_argument("--csv", required=True)
    args = parser.parse_args()

    data = pd.read_csv(args.csv)

    agent = CropYieldProductionAgent()

    metrics = agent.train(data)

    print("\n=== MODEL METRICS ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    print("\n=== AGENT SUMMARY ===")
    print(agent.summary())

    # Example prediction
    result = agent.analyze(
        state="Punjab",
        district="Ludhiana",
        crop="Wheat",
        season="Rabi",
        area=1000,
        rainfall=450,
        temperature=21,
        crop_year=2020
    )

    print("\n=== SAMPLE PREDICTION ===")
    for key, value in result.items():
        print(f"{key}: {value}")
