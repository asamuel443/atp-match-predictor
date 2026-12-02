import joblib
import numpy as np
from pathlib import Path
from app.ml.models.base import BaseMatchPredictor
from app.core.config import get_settings

settings = get_settings()


def _load(filename: str):
    path = Path(settings.model_dir) / filename
    if path.exists():
        return joblib.load(path)
    return None


class XGBoostModel(BaseMatchPredictor):
    name = "XGBoost"
    description = "Gradient boosted trees trained on surface-segmented ATP match history."

    def __init__(self):
        self._model = _load("xgboost.joblib")

    @property
    def is_trained(self) -> bool:
        return self._model is not None

    def predict_proba(self, features: np.ndarray) -> float:
        if self._model is None:
            return 0.5
        return float(self._model.predict_proba(features.reshape(1, -1))[0, 1])


class LightGBMModel(BaseMatchPredictor):
    name = "LightGBM"
    description = "LightGBM trained on the same feature set. Typically faster to train."

    def __init__(self):
        self._model = _load("lightgbm.joblib")

    @property
    def is_trained(self) -> bool:
        return self._model is not None

    def predict_proba(self, features: np.ndarray) -> float:
        if self._model is None:
            return 0.5
        return float(self._model.predict_proba(features.reshape(1, -1))[0, 1])


class LogisticModel(BaseMatchPredictor):
    name = "Logistic Regression"
    description = "Linear model on the same features, with standardized inputs. A simple, well-calibrated reference."

    def __init__(self):
        self._model = _load("logistic.joblib")

    @property
    def is_trained(self) -> bool:
        return self._model is not None

    def predict_proba(self, features: np.ndarray) -> float:
        if self._model is None:
            return 0.5
        return float(self._model.predict_proba(features.reshape(1, -1))[0, 1])
