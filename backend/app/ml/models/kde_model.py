import numpy as np

from app.ml.features.engineering import FEATURE_NAMES
from app.ml.models.base import BaseMatchPredictor

_KDE_DIFF = FEATURE_NAMES.index("kde_win_prob_diff")
_RANK_DIFF = FEATURE_NAMES.index("rank_diff")


class KDEModel(BaseMatchPredictor):
    """
    Pure statistical baseline: blends the surface KDE signal with ranking.
    No training required.
    """
    name = "KDE Baseline"
    description = (
        "Kernel density estimate over recency-weighted game margins, "
        "segmented by surface and blended with ranking. Original statistical model, no training."
    )

    def predict_proba(self, features: np.ndarray) -> float:
        kde_diff = features[_KDE_DIFF]      # p1_kde - p2_kde, in [-1, 1]
        rank_signal = features[_RANK_DIFF]  # positive = p1 ranked higher

        kde_prob = 0.5 + kde_diff * 0.5
        rank_prob = 0.5 + rank_signal * 0.5
        return float(np.clip(0.7 * kde_prob + 0.3 * rank_prob, 0.01, 0.99))

    def contributions(self, features: np.ndarray) -> np.ndarray:
        # Each term's shift away from 50%, converted to log-odds (dp/dlogit = 1/4 near 50%).
        out = np.zeros_like(features, dtype=float)
        out[_KDE_DIFF] = 4 * 0.7 * 0.5 * features[_KDE_DIFF]
        out[_RANK_DIFF] = 4 * 0.3 * 0.5 * features[_RANK_DIFF]
        return out
