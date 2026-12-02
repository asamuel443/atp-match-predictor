from app.ml.models.kde_model import KDEModel
from app.ml.models.sklearn_models import XGBoostModel, LightGBMModel, LogisticModel
from app.ml.models.base import BaseMatchPredictor

_REGISTRY: dict[str, BaseMatchPredictor] = {}


def get_registry() -> dict[str, BaseMatchPredictor]:
    global _REGISTRY
    if not _REGISTRY:
        _REGISTRY = {
            "kde": KDEModel(),
            "xgboost": XGBoostModel(),
            "lightgbm": LightGBMModel(),
            "logistic": LogisticModel(),
        }
    return _REGISTRY


def list_models() -> list[dict]:
    registry = get_registry()
    return [
        {
            "id": model_id,
            "name": model.name,
            "description": model.description,
            "trained": getattr(model, "is_trained", True),
        }
        for model_id, model in registry.items()
    ]
