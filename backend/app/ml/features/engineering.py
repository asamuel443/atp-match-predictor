"""
Feature engineering for match prediction.

Each player gets a surface-specific profile built only from matches played *before* the
match being predicted. Recent matches count more (exponential decay, 180-day half-life).
The core signal is a kernel density estimate over the player's game margins: P(margin > 0).
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

RECENCY_HALF_LIFE_DAYS = 180  # a match ~6 months ago counts half as much

# Tour-average serve rates, used when a player has no stats on a surface yet,
# so a missing value doesn't read as unusually good or bad.
DEFAULT_ACE_RATE = 0.07
DEFAULT_DF_RATE = 0.035
DEFAULT_FIRST_IN = 0.61


@dataclass(frozen=True)
class MatchRecord:
    """One past match from a single player's point of view."""
    day: int            # days since 1970-01-01
    won: bool
    margin: int         # games won minus games lost
    ace_rate: float     # aces per service point (NaN if not recorded)
    df_rate: float      # double faults per service point
    first_in: float     # first serves in per service point


def recency_weights(days_ago: np.ndarray) -> np.ndarray:
    decay = np.log(2) / RECENCY_HALF_LIFE_DAYS
    weights = np.exp(-decay * np.clip(days_ago, 0, None))
    total = weights.sum()
    return weights / total if total > 0 else weights


def kde_win_prob(margins: np.ndarray, weights: np.ndarray) -> float:
    """
    P(margin > 0) under a weighted Gaussian KDE of past game margins.

    For Gaussian kernels this has a closed form, sum_i w_i * Phi(m_i / h), so there's
    no need to evaluate the density on a grid. Bandwidth follows Scott's rule, using
    the effective sample size of the recency weights.
    """
    if len(margins) == 0:
        return 0.5
    if len(margins) < 3:
        return float(np.clip(np.average(margins > 0, weights=weights), 0.01, 0.99))

    mean = np.average(margins, weights=weights)
    std = np.sqrt(np.average((margins - mean) ** 2, weights=weights))
    n_eff = 1.0 / np.sum(weights ** 2)
    bandwidth = std * n_eff ** (-1 / 5)
    if bandwidth == 0:
        return 0.99 if mean > 0 else 0.01

    return float(np.clip(np.sum(weights * norm.cdf(margins / bandwidth)), 0.01, 0.99))


def _weighted_mean(values: np.ndarray, weights: np.ndarray, default: float) -> float:
    mask = ~np.isnan(values)
    if not mask.any() or weights[mask].sum() == 0:
        return default
    return float(np.average(values[mask], weights=weights[mask]))


def surface_profile(records: list[MatchRecord], reference_day: int) -> dict:
    """Stats for one player on one surface, as of reference_day."""
    if not records:
        return empty_profile()

    days = np.array([r.day for r in records])
    weights = recency_weights(reference_day - days)
    won = np.array([r.won for r in records], dtype=float)
    margins = np.array([r.margin for r in records], dtype=float)

    return {
        "kde_win_prob": kde_win_prob(margins, weights),
        "weighted_win_rate": float(np.average(won, weights=weights)),
        "match_count": len(records),
        "ace_rate": _weighted_mean(np.array([r.ace_rate for r in records]), weights, DEFAULT_ACE_RATE),
        "df_rate": _weighted_mean(np.array([r.df_rate for r in records]), weights, DEFAULT_DF_RATE),
        "first_serve_pct": _weighted_mean(np.array([r.first_in for r in records]), weights, DEFAULT_FIRST_IN),
    }


def empty_profile() -> dict:
    return {
        "kde_win_prob": 0.5,
        "weighted_win_rate": 0.5,
        "match_count": 0,
        "ace_rate": DEFAULT_ACE_RATE,
        "df_rate": DEFAULT_DF_RATE,
        "first_serve_pct": DEFAULT_FIRST_IN,
    }


# Signals of rust and recent form, computed by history.HistoryStore.fitness().
# (A recent retirement or walkover was also tested as a feature; it got ~zero weight and made
# predictions slightly worse right after withdrawals, so it's shown to users but not modeled.)
NEUTRAL_FITNESS = {"days_since_match": 14, "matches_last_14d": 0}
LAYOFF_CAP_DAYS = 365


def fitness_profile(match_days: list[int], reference_day: int) -> dict:
    """
    days_since_match: time away, a proxy for injury or rust (capped at a year).
    matches_last_14d: recent workload.
    """
    days_since = min(reference_day - match_days[-1], LAYOFF_CAP_DAYS) if match_days else LAYOFF_CAP_DAYS
    return {
        "days_since_match": max(days_since, 0),
        "matches_last_14d": sum(1 for d in match_days if reference_day - d < 14),
    }


def build_matchup_features(
    p1_profile: dict,
    p2_profile: dict,
    p1_rank: int,
    p2_rank: int,
    h2h_p1_wins: int,
    h2h_total: int,
    elo_overall_diff: float = 0.0,
    elo_surface_diff: float = 0.0,
    elo_win_prob: float = 0.5,
    p1_fitness: dict | None = None,
    p2_fitness: dict | None = None,
) -> np.ndarray:
    """
    Combine two player surface profiles into a single feature vector.
    Most features are player1 - player2 differentials, so swapping the players
    negates them and the model sees the matchup the same way from either side.
    """
    rank_diff = (p2_rank - p1_rank) / max(p1_rank + p2_rank, 1)
    h2h_rate = (h2h_p1_wins / h2h_total) if h2h_total > 0 else 0.5
    f1, f2 = p1_fitness or NEUTRAL_FITNESS, p2_fitness or NEUTRAL_FITNESS

    return np.array([
        p1_profile["kde_win_prob"] - p2_profile["kde_win_prob"],
        p1_profile["weighted_win_rate"] - p2_profile["weighted_win_rate"],
        rank_diff,
        h2h_rate - 0.5,
        p1_profile["ace_rate"] - p2_profile["ace_rate"],
        p1_profile["df_rate"] - p2_profile["df_rate"],
        p1_profile["first_serve_pct"] - p2_profile["first_serve_pct"],
        p1_profile["match_count"],
        p2_profile["match_count"],
        p1_profile["kde_win_prob"],
        p2_profile["kde_win_prob"],
        elo_overall_diff / 400,  # Elo points, scaled so 1.0 = 10:1 odds
        elo_surface_diff / 400,
        elo_win_prob - 0.5,
        np.log1p(f1["days_since_match"]) - np.log1p(f2["days_since_match"]),
        f1["matches_last_14d"] - f2["matches_last_14d"],
    ], dtype=float)


FEATURE_NAMES = [
    "kde_win_prob_diff",
    "weighted_wr_diff",
    "rank_diff",
    "h2h_rate_centered",
    "ace_rate_diff",
    "df_rate_diff",
    "first_serve_diff",
    "p1_match_count",
    "p2_match_count",
    "p1_kde_abs",
    "p2_kde_abs",
    "elo_diff",
    "surface_elo_diff",
    "elo_prob_centered",
    "layoff_diff",
    "workload_diff",
]
