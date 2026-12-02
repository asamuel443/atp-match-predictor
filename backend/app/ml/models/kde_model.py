import numpy as np
from app.ml.models.base import BaseMatchPredictor


class KDEModel(BaseMatchPredictor):
    """
    Pure KDE baseline: uses the kde_win_prob_diff feature directly
    combined with rank signal. No training required.
    """
    name = "KDE Baseline"
    description = (
        "Kernel density estimate over recency-weighted win margins, "
        "segmented by surface. Original statistical model."
    )

    def predict_proba(self, features: np.ndarray) -> float:
        # features[0] = kde_win_prob_diff, features[2] = rank_diff
        kde_diff = features[0]       # p1_kde - p2_kde
        rank_signal = features[2]    # (p2_rank - p1_rank) / sum — positive = p1 ranked higher
        sentiment = features[9]      # sentiment_diff

        # Convert kde_diff from [-1,1] to a probability
        kde_prob = 0.5 + kde_diff * 0.5

        # Blend: 65% KDE, 25% rank, 10% sentiment
        raw = 0.65 * kde_prob + 0.25 * (0.5 + rank_signal * 0.5) + 0.10 * (0.5 + sentiment * 0.25)
        return float(np.clip(raw, 0.01, 0.99))
