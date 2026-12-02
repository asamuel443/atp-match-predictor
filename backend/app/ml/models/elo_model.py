import numpy as np

from app.ml.features.engineering import FEATURE_NAMES
from app.ml.models.base import BaseMatchPredictor

_ELO_PROB = FEATURE_NAMES.index("elo_prob_centered")


class EloModel(BaseMatchPredictor):
    """Win probability straight from surface-blended Elo ratings. No training required."""
    name = "Elo Rating"
    description = (
        "Overall and surface Elo ratings built from every tour, Challenger and qualifying match "
        "since 2000, blended by surface experience. No training."
    )

    def predict_proba(self, features: np.ndarray) -> float:
        return float(features[_ELO_PROB] + 0.5)

    def contributions(self, features: np.ndarray) -> np.ndarray:
        # The whole prediction comes from Elo: its log-odds, attributed to the Elo feature.
        p = float(np.clip(self.predict_proba(features), 1e-6, 1 - 1e-6))
        out = np.zeros_like(features, dtype=float)
        out[_ELO_PROB] = np.log(p / (1 - p))
        return out
