"""
Feature engineering for match prediction.
Builds a feature vector per match from historical player stats.
Recency weighting uses exponential decay over match dates.
All stats are surface-segmented.
"""

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from datetime import datetime


SURFACES = ["Hard", "Clay", "Grass", "Carpet"]
RECENCY_HALF_LIFE_DAYS = 180  # matches ~6 months ago count half as much


def _recency_weights(dates: pd.Series, reference: datetime | None = None) -> np.ndarray:
    ref = reference or datetime.utcnow()
    days_ago = (ref - pd.to_datetime(dates)).dt.days.clip(lower=0).to_numpy(dtype=float)
    decay = np.log(2) / RECENCY_HALF_LIFE_DAYS
    weights = np.exp(-decay * days_ago)
    total = weights.sum()
    return weights / total if total > 0 else weights


def _kde_win_prob(win_margins: np.ndarray, weights: np.ndarray) -> float:
    """KDE over historical set/game margins; P(margin > 0) = win probability."""
    if len(win_margins) < 3:
        wins = (win_margins > 0).sum()
        return float(wins / len(win_margins)) if len(win_margins) > 0 else 0.5

    try:
        kde = gaussian_kde(win_margins, weights=weights, bw_method="scott")
        x = np.linspace(win_margins.min() - 2, win_margins.max() + 2, 500)
        density = kde(x)
        win_area = density[x > 0].sum() / density.sum()
        return float(np.clip(win_area, 0.01, 0.99))
    except Exception:
        wins = float((win_margins > 0).sum())
        return wins / len(win_margins)


def build_player_surface_profile(
    matches: pd.DataFrame,
    player_id: str,
    surface: str,
    reference_date: datetime | None = None,
) -> dict:
    """
    From a DataFrame of historical matches for one player on one surface,
    compute stats used as model features.
    """
    df = matches[(matches["surface"] == surface)].copy()
    if df.empty:
        return _empty_profile()

    weights = _recency_weights(df["date"], reference_date)

    won = df["winner_id"] == player_id
    win_margin = np.where(won, 1, -1) * df.get("set_diff", pd.Series(np.zeros(len(df)))).to_numpy()

    kde_prob = _kde_win_prob(win_margin, weights)
    weighted_wr = float(np.average(won.to_numpy().astype(float), weights=weights))

    aces_col = df.get("w_ace" if (df["winner_id"] == player_id).all() else "l_ace", pd.Series(dtype=float))
    avg_aces = float(np.average(aces_col.fillna(0).to_numpy(), weights=weights)) if len(aces_col) else 0.0

    df_col = df.get("w_df" if (df["winner_id"] == player_id).all() else "l_df", pd.Series(dtype=float))
    avg_df = float(np.average(df_col.fillna(0).to_numpy(), weights=weights)) if len(df_col) else 0.0

    svpt = df.get("w_svpt", pd.Series(dtype=float)).fillna(0)
    first_in = df.get("w_1stIn", pd.Series(dtype=float)).fillna(0)
    first_pct = float(np.average(
        np.where(svpt > 0, first_in / svpt, 0.5),
        weights=weights
    )) if len(svpt) else 0.5

    return {
        "kde_win_prob": kde_prob,
        "weighted_win_rate": weighted_wr,
        "match_count": len(df),
        "avg_aces": avg_aces,
        "avg_double_faults": avg_df,
        "first_serve_pct": first_pct,
    }


def _empty_profile() -> dict:
    return {
        "kde_win_prob": 0.5,
        "weighted_win_rate": 0.5,
        "match_count": 0,
        "avg_aces": 0.0,
        "avg_double_faults": 0.0,
        "first_serve_pct": 0.5,
    }


def build_matchup_features(
    p1_profile: dict,
    p2_profile: dict,
    p1_rank: int,
    p2_rank: int,
    h2h_p1_wins: int,
    h2h_total: int,
    p1_sentiment: float,
    p2_sentiment: float,
) -> np.ndarray:
    """
    Combine two player surface profiles into a single feature vector for prediction.
    All features are expressed as player1 - player2 differentials where possible
    so the model is invariant to player ordering after flipping.
    """
    rank_diff = (p2_rank - p1_rank) / max(p1_rank + p2_rank, 1)
    h2h_rate = (h2h_p1_wins / h2h_total) if h2h_total > 0 else 0.5

    return np.array([
        p1_profile["kde_win_prob"] - p2_profile["kde_win_prob"],
        p1_profile["weighted_win_rate"] - p2_profile["weighted_win_rate"],
        rank_diff,
        h2h_rate - 0.5,
        p1_profile["avg_aces"] - p2_profile["avg_aces"],
        p1_profile["avg_double_faults"] - p2_profile["avg_double_faults"],
        p1_profile["first_serve_pct"] - p2_profile["first_serve_pct"],
        p1_profile["match_count"],
        p2_profile["match_count"],
        p1_sentiment - p2_sentiment,
        p1_profile["kde_win_prob"],
        p2_profile["kde_win_prob"],
    ], dtype=float)


FEATURE_NAMES = [
    "kde_win_prob_diff",
    "weighted_wr_diff",
    "rank_diff",
    "h2h_rate_centered",
    "ace_diff",
    "df_diff",
    "first_serve_diff",
    "p1_match_count",
    "p2_match_count",
    "sentiment_diff",
    "p1_kde_abs",
    "p2_kde_abs",
]
