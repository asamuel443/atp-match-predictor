import json
import pickle
from functools import lru_cache
from pathlib import Path

from app.core.config import get_settings
from app.ml.features.history import HistoryStore
from app.ml.models.base import BaseMatchPredictor
from app.ml.models.elo_model import EloModel
from app.ml.models.kde_model import KDEModel
from app.ml.models.sklearn_models import LightGBMModel, LogisticModel, XGBoostModel


@lru_cache
def get_registry() -> dict[str, BaseMatchPredictor]:
    return {
        "kde": KDEModel(),
        "elo": EloModel(),
        "logistic": LogisticModel(),
        "xgboost": XGBoostModel(),
        "lightgbm": LightGBMModel(),
    }


@lru_cache
def get_store() -> HistoryStore | None:
    """Player histories as of the end of the training data. None until the models are trained."""
    path = Path(get_settings().model_dir) / "player_store.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


@lru_cache
def get_scores() -> dict:
    path = Path(get_settings().model_dir) / "scores.json"
    return json.loads(path.read_text()) if path.exists() else {}


def list_models() -> list[dict]:
    test_scores = get_scores().get("models", {})
    return [
        {
            "id": model_id,
            "name": model.name,
            "description": model.description,
            "trained": getattr(model, "is_trained", True),
            "test": test_scores.get(model_id),
        }
        for model_id, model in get_registry().items()
    ]
