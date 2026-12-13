"""
Phase-1 improved Crop Yield & Production Agent
Scope: Punjab, Uttar Pradesh, Madhya Pradesh

Phase-1 improvements:
1. Time-aware train/validation/test split to reduce temporal leakage.
2. XGBoost hyperparameter tuning with RandomizedSearchCV.
3. TimeSeriesSplit cross-validation on the training portion.
4. Feature engineering for weather inputs when monthly/stage columns are available.
5. Prediction interval using an empirical validation residual distribution.
6. Separate model confidence from agricultural risk.
7. SHAP-based local explanations.
8. Backward-compatible analyze() interface for the original inputs.

Expected minimum columns:
State, District, Crop, Crop_Year, Season, Area, Production, Yield,
Rainfall, Temperature
"""

from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, TimeSeriesSplit, RandomizedSearchCV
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

    # Improved Phase-1 fields
    model_confidence: str
    confidence_score: float
    prediction_interval: Dict[str, float]
    top_factors: list
    trust_input_ready: bool


class CropYieldProductionAgent:

    ALLOWED_STATES = ["Punjab", "Uttar Pradesh", "Madhya Pradesh"]

    REQUIRED_COLUMNS = [
        "State", "District", "Crop", "Crop_Year",
        "Season", "Area", "Production", "Yield",
        "Rainfall", "Temperature"
    ]

    BASE_FEATURES = [
        "State", "District", "Crop", "Crop_Year",
        "Season", "Area", "Rainfall", "Temperature"
    ]

    CATEGORICAL = ["State", "District", "Crop", "Season"]
    BASE_NUMERIC = ["Crop_Year", "Area", "Rainfall", "Temperature"]

    def __init__(
        self,
        random_state: int = 42,
        n_iter_tuning: int = 20,
        confidence_level: float = 0.90
    ):
        self.random_state = random_state
        self.n_iter_tuning = n_iter_tuning
        self.confidence_level = confidence_level

        self.model = None
        self.preprocessor = None
        self.pipeline = None
        self.training_data = None
        self.metrics = None
        self.cv_metrics = None
        self.feature_names_ = None
        self.explainer = None

        self.features = list(self.BASE_FEATURES)
        self.numeric_features = list(self.BASE_NUMERIC)
        self.categorical_features = list(self.CATEGORICAL)

        self.lower_residual_quantile = None
        self.upper_residual_quantile = None
        self.best_params = None

    # ---------------------------------------------------------
    # DATA CLEANING + FEATURE ENGINEERING
    # ---------------------------------------------------------
    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]

        missing = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        for col in self.CATEGORICAL:
            df[col] = df[col].astype(str).str.strip()

        for col in self.BASE_NUMERIC + ["Production", "Yield"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df[df["State"].isin(self.ALLOWED_STATES)].copy()

        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna(subset=["Area", "Yield"])

        df = df[df["Area"] > 0]
        df = df[df["Yield"] >= 0]

        return df.drop_duplicates().reset_index(drop=True)

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds safe derived features.

        Existing datasets with only Rainfall/Temperature still work.
        If monthly weather columns exist, useful aggregates are created.
        """

        df = df.copy()

        # Basic interaction/derived features.
        if "Rainfall" in df.columns and "Temperature" in df.columns:
            df["Rainfall_Temperature_Interaction"] = (
                df["Rainfall"] * df["Temperature"]
            )

        # Monthly rainfall aggregates, if available.
        rainfall_months = [
            c for c in df.columns
            if str(c).lower() in {
                f"rainfall_{m:02d}" for m in range(1, 13)
            }
            or str(c).lower() in {
                f"rainfall_{m}" for m in range(1, 13)
            }
        ]

        if rainfall_months:
            rain_values = df[rainfall_months].apply(
                pd.to_numeric, errors="coerce"
            )
            df["Rainfall_Mean_Monthly"] = rain_values.mean(axis=1)
            df["Rainfall_Std_Monthly"] = rain_values.std(axis=1)
            df["Rainfall_Max_Monthly"] = rain_values.max(axis=1)

        # Monthly temperature aggregates, if available.
        temp_months = [
            c for c in df.columns
            if str(c).lower() in {
                f"temperature_{m:02d}" for m in range(1, 13)
            }
            or str(c).lower() in {
                f"temperature_{m}" for m in range(1, 13)
            }
            or str(c).lower() in {
                f"temp_{m:02d}" for m in range(1, 13)
            }
            or str(c).lower() in {
                f"temp_{m}" for m in range(1, 13)
            }
        ]

        if temp_months:
            temp_values = df[temp_months].apply(
                pd.to_numeric, errors="coerce"
            )
            df["Temperature_Mean_Monthly"] = temp_values.mean(axis=1)
            df["Temperature_Std_Monthly"] = temp_values.std(axis=1)
            df["Temperature_Max_Monthly"] = temp_values.max(axis=1)

        return df

    def _set_feature_schema(self, df: pd.DataFrame):
        extra_numeric = [
            "Rainfall_Temperature_Interaction",
            "Rainfall_Mean_Monthly",
            "Rainfall_Std_Monthly",
            "Rainfall_Max_Monthly",
            "Temperature_Mean_Monthly",
            "Temperature_Std_Monthly",
            "Temperature_Max_Monthly",
        ]

        self.features = [
            c for c in self.BASE_FEATURES + extra_numeric
            if c in df.columns
        ]

        self.numeric_features = [
            c for c in self.BASE_NUMERIC + extra_numeric
            if c in self.features
        ]

        self.categorical_features = [
            c for c in self.CATEGORICAL
            if c in self.features
        ]

    # ---------------------------------------------------------
    # MODEL PIPELINE
    # ---------------------------------------------------------
    def _make_pipeline(self) -> Pipeline:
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

        preprocessor = ColumnTransformer([
            ("num", numeric_pipe, self.numeric_features),
            ("cat", categorical_pipe, self.categorical_features)
        ])

        model = XGBRegressor(
            objective="reg:squarederror",
            random_state=self.random_state,
            n_jobs=-1,
            tree_method="hist"
        )

        return Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

    # ---------------------------------------------------------
    # TRAINING
    # ---------------------------------------------------------
    def train(
        self,
        df: pd.DataFrame,
        test_size: float = 0.20,
        tune_hyperparameters: bool = True
    ) -> Dict[str, float]:

        df = self._clean(df)
        df = self._engineer_features(df)

        if len(df) < 100:
            raise ValueError(
                f"Only {len(df)} usable rows found. "
                "At least 100 rows are recommended."
            )

        self._set_feature_schema(df)
        self.training_data = df.copy()

        # Sort chronologically before splitting.
        df = df.sort_values("Crop_Year").reset_index(drop=True)

        n_test = max(1, int(np.ceil(len(df) * test_size)))
        if len(df) - n_test < 2:
            raise ValueError("Not enough observations for time-based split.")

        train_df = df.iloc[:-n_test].copy()
        test_df = df.iloc[-n_test:].copy()

        X_train = train_df[self.features]
        y_train = train_df["Yield"]

        X_test = test_df[self.features]
        y_test = test_df["Yield"]

        base_pipeline = self._make_pipeline()

        if tune_hyperparameters:
            param_distributions = {
                "model__n_estimators": [200, 300, 500, 700, 900],
                "model__max_depth": [3, 4, 5, 6, 7, 8],
                "model__learning_rate": [0.02, 0.03, 0.05, 0.08, 0.10],
                "model__subsample": [0.70, 0.80, 0.85, 0.90, 1.00],
                "model__colsample_bytree": [0.70, 0.80, 0.85, 0.90, 1.00],
                "model__min_child_weight": [1, 3, 5, 7],
                "model__reg_alpha": [0.0, 0.01, 0.1, 1.0],
                "model__reg_lambda": [1.0, 2.0, 5.0, 10.0],
            }

            # TimeSeriesSplit keeps validation chronologically ordered.
            n_splits = min(5, max(2, len(X_train) // 30))
            tscv = TimeSeriesSplit(n_splits=n_splits)

            search = RandomizedSearchCV(
                estimator=base_pipeline,
                param_distributions=param_distributions,
                n_iter=min(self.n_iter_tuning, 50),
                scoring="neg_mean_absolute_error",
                cv=tscv,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=0,
                refit=True
            )

            search.fit(X_train, y_train)
            self.pipeline = search.best_estimator_
            self.best_params = search.best_params_
        else:
            self.pipeline = base_pipeline.set_params(
                model__n_estimators=500,
                model__max_depth=6,
                model__learning_rate=0.05,
                model__subsample=0.85,
                model__colsample_bytree=0.85
            )
            self.pipeline.fit(X_train, y_train)
            self.best_params = None

        self.model = self.pipeline.named_steps["model"]
        self.preprocessor = self.pipeline.named_steps["preprocessor"]

        # Test performance on future/unseen observations.
        predictions = self.pipeline.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        self.metrics = {
            "MAE": float(mae),
            "RMSE": float(rmse),
            "R2": float(r2),
            "training_rows": int(len(X_train)),
            "testing_rows": int(len(X_test)),
            "test_start_year": int(test_df["Crop_Year"].min()),
            "test_end_year": int(test_df["Crop_Year"].max())
        }

        # -----------------------------------------------------
        # CROSS-VALIDATION METRICS
        # -----------------------------------------------------
        cv_mae = []
        cv_rmse = []
        cv_r2 = []

        # Use a fresh clone-like pipeline each fold through fitting.
        # This avoids using the final fitted model to evaluate itself.
        cv = TimeSeriesSplit(
            n_splits=min(5, max(2, len(X_train) // 30))
        )

        for fold_train_idx, fold_val_idx in cv.split(X_train):
            fold_pipeline = self._make_pipeline()

            if self.best_params:
                fold_pipeline.set_params(**self.best_params)

            fold_pipeline.fit(
                X_train.iloc[fold_train_idx],
                y_train.iloc[fold_train_idx]
            )

            fold_pred = fold_pipeline.predict(
                X_train.iloc[fold_val_idx]
            )

            fold_actual = y_train.iloc[fold_val_idx]

            cv_mae.append(
                mean_absolute_error(fold_actual, fold_pred)
            )
            cv_rmse.append(
                np.sqrt(mean_squared_error(fold_actual, fold_pred))
            )
            cv_r2.append(
                r2_score(fold_actual, fold_pred)
            )

        self.cv_metrics = {
            "CV_MAE_mean": float(np.mean(cv_mae)),
            "CV_RMSE_mean": float(np.mean(cv_rmse)),
            "CV_R2_mean": float(np.mean(cv_r2)),
            "CV_folds": int(len(cv_mae))
        }

        self.metrics.update(self.cv_metrics)

        # -----------------------------------------------------
        # EMPIRICAL PREDICTION INTERVAL
        # -----------------------------------------------------
        residuals = y_test.to_numpy() - predictions

        alpha = 1.0 - self.confidence_level
        self.lower_residual_quantile = float(
            np.quantile(residuals, alpha / 2)
        )
        self.upper_residual_quantile = float(
            np.quantile(residuals, 1 - alpha / 2)
        )

        # -----------------------------------------------------
        # SHAP
        # -----------------------------------------------------
        if SHAP_AVAILABLE:
            try:
                transformed_train = self.preprocessor.transform(X_train)
                booster = self.model
                self.explainer = shap.TreeExplainer(booster)

                self.feature_names_ = list(
                    self.preprocessor.get_feature_names_out()
                )

                # Keep transformed data reference only for validation of
                # the SHAP setup; actual explanations are made per input.
                _ = transformed_train
            except Exception:
                self.explainer = None
                self.feature_names_ = None

        return self.metrics

    # ---------------------------------------------------------
    # BASELINE
    # ---------------------------------------------------------
    def _historical_baseline(
        self,
        state: str,
        district: str,
        crop: str,
        season: str
    ) -> float:

        d = self.training_data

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

    # ---------------------------------------------------------
    # RISK
    # ---------------------------------------------------------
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
                "Maintain current management while monitoring weather "
                "and crop health."
            ),
            "VERY GOOD": (
                "Expected yield is substantially above the historical baseline. "
                "Maintain favorable management conditions and monitor for "
                "late-season risks."
            )
        }
        return recommendations[risk]

    # ---------------------------------------------------------
    # MODEL CONFIDENCE
    # ---------------------------------------------------------
    def _confidence(self, r2: float, prediction_interval_width: float) -> tuple:
        """
        Combines overall CV R2 with the relative width of the prediction
        interval. This is still a project-level confidence score, not a
        calibrated probability.
        """

        cv_r2 = (
            self.cv_metrics["CV_R2_mean"]
            if self.cv_metrics
            else r2
        )

        # Model-quality component.
        r2_component = float(np.clip((cv_r2 + 1) / 2, 0, 1))

        # Relative uncertainty component.
        # Larger interval width means lower confidence.
        uncertainty_component = float(
            np.exp(-max(0.0, prediction_interval_width))
        )

        score = 0.70 * r2_component + 0.30 * uncertainty_component
        score = float(np.clip(score, 0, 1))

        if score >= 0.75:
            label = "HIGH"
        elif score >= 0.50:
            label = "MEDIUM"
        else:
            label = "LOW"

        return label, score

    # ---------------------------------------------------------
    # SHAP EXPLANATION
    # ---------------------------------------------------------
    def _shap_factors(self, X_one: pd.DataFrame) -> list:
        if self.explainer is None or self.feature_names_ is None:
            return []

        try:
            transformed = self.preprocessor.transform(X_one)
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

    # ---------------------------------------------------------
    # PREDICTION INTERVAL
    # ---------------------------------------------------------
    def _prediction_interval(self, predicted_yield: float) -> Dict[str, float]:
        if (
            self.lower_residual_quantile is None
            or self.upper_residual_quantile is None
        ):
            return {
                "lower": round(max(0.0, predicted_yield), 4),
                "upper": round(max(0.0, predicted_yield), 4)
            }

        lower = predicted_yield + self.lower_residual_quantile
        upper = predicted_yield + self.upper_residual_quantile

        return {
            "lower": round(max(0.0, lower), 4),
            "upper": round(max(0.0, upper), 4)
        }

    # ---------------------------------------------------------
    # ANALYZE
    # ---------------------------------------------------------
    def analyze(
        self,
        state: str,
        district: str,
        crop: str,
        season: str,
        area: float,
        rainfall: float,
        temperature: float,
        crop_year: int = 2020,
        **extra_features
    ) -> Dict[str, Any]:

        if self.pipeline is None:
            raise RuntimeError(
                "Train the agent first using agent.train(df)."
            )

        state = str(state).strip()
        district = str(district).strip()
        crop = str(crop).strip()
        season = str(season).strip()

        if state not in self.ALLOWED_STATES:
            raise ValueError(
                f"State must be one of: {self.ALLOWED_STATES}"
            )

        input_dict = {
            "State": state,
            "District": district,
            "Crop": crop,
            "Crop_Year": crop_year,
            "Season": season,
            "Area": area,
            "Rainfall": rainfall,
            "Temperature": temperature
        }

        # Allow future engineered/API features to be passed in.
        input_dict.update(extra_features)

        input_df = pd.DataFrame([input_dict])
        input_df = self._engineer_features(input_df)

        # Make sure all expected model features exist.
        for feature in self.features:
            if feature not in input_df.columns:
                input_df[feature] = np.nan

        model_input = input_df[self.features]

        predicted_yield = float(
            self.pipeline.predict(model_input)[0]
        )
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

        estimated_production = float(
            area * predicted_yield
        )

        interval = self._prediction_interval(predicted_yield)

        interval_width = (
            interval["upper"] - interval["lower"]
        ) / max(predicted_yield, 1e-8)

        confidence_label, confidence_score = self._confidence(
            self.metrics["R2"],
            interval_width
        )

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
            model_confidence=confidence_label,
            confidence_score=round(confidence_score, 3),
            prediction_interval=interval,
            top_factors=self._shap_factors(model_input),
            trust_input_ready=True
        )

        return asdict(result)

    # ---------------------------------------------------------
    # SUMMARY
    # ---------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        return {
            "agent": "Crop Yield & Production Agent",
            "states": self.ALLOWED_STATES,
            "target": "Yield",
            "features": self.features,
            "production_calculation": "Area × Predicted Yield",
            "metrics": self.metrics,
            "cross_validation": self.cv_metrics,
            "best_params": self.best_params,
            "confidence_level": self.confidence_level,
            "phase_1_improvements": [
                "time-aware train/test split",
                "hyperparameter tuning",
                "time-series cross-validation",
                "feature engineering",
                "empirical prediction interval",
                "improved model confidence",
                "SHAP local explainability"
            ]
        }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description=(
            "Train and test the improved Crop Yield & Production Agent "
            "for Punjab, Uttar Pradesh and Madhya Pradesh."
        )
    )

    parser.add_argument("--csv", required=True)
    parser.add_argument(
        "--no-tuning",
        action="store_true",
        help="Skip hyperparameter tuning and use the original XGBoost settings."
    )

    args = parser.parse_args()

    data = pd.read_csv(args.csv)

    agent = CropYieldProductionAgent(
        random_state=42,
        n_iter_tuning=20,
        confidence_level=0.90
    )

    metrics = agent.train(
        data,
        tune_hyperparameters=not args.no_tuning
    )

    print("\n=== MODEL METRICS ===")
    print(json.dumps(metrics, indent=2))

    print("\n=== AGENT SUMMARY ===")
    print(json.dumps(agent.summary(), indent=2))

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
    print(json.dumps(result, indent=2))
