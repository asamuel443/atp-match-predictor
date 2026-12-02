from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb

from app.core.config import get_settings
from app.ml.models.base import BaseMatchPredictor


class _TrainedModel(BaseMatchPredictor):
    """A model saved by the training script. Predicts 50/50 until trained."""
    filename: str

    def __init__(self):
        path = Path(get_settings().model_dir) / self.filename
        self._model = joblib.load(path) if path.exists() else None

    @property
    def is_trained(self) -> bool:
        return self._model is not None

    def predict_proba(self, features: np.ndarray) -> float:
        if self._model is None:
            return 0.5
        return float(self._model.predict_proba(features.reshape(1, -1))[0, 1])


class XGBoostModel(_TrainedModel):
    name = "XGBoost"
    description = "Gradient-boosted trees on surface form, Elo, ranking, head-to-head and serve stats."
    filename = "xgboost.joblib"

    def contributions(self, features: np.ndarray) -> np.ndarray:
        if self._model is None:
            return np.zeros_like(features)
        # TreeSHAP values in log-odds; the last column is the bias term.
        dmatrix = xgb.DMatrix(features.reshape(1, -1))
        return self._model.get_booster().predict(dmatrix, pred_contribs=True)[0, :-1]


class LightGBMModel(_TrainedModel):
    name = "LightGBM"
    description = "LightGBM gradient boosting on the same features. Faster to train than XGBoost."
    filename = "lightgbm.joblib"

    def contributions(self, features: np.ndarray) -> np.ndarray:
        if self._model is None:
            return np.zeros_like(features)
        # TreeSHAP values in log-odds; the last column is the bias term.
        return self._model.predict(features.reshape(1, -1), pred_contrib=True)[0, :-1]


class LogisticModel(_TrainedModel):
    name = "Logistic Regression"
    description = "Linear model on the same features, with standardized inputs. A simple, well-calibrated reference."
    filename = "logistic.joblib"

    def contributions(self, features: np.ndarray) -> np.ndarray:
        if self._model is None:
            return np.zeros_like(features)
        # Each coefficient times the standardized feature: its exact share of the log-odds.
        scaled = self._model.named_steps["scaler"].transform(features.reshape(1, -1))[0]
        return self._model.named_steps["clf"].coef_[0] * scaled
