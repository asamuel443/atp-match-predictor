import numpy as np
import pytest

from app.ml.features.engineering import (
    FEATURE_NAMES,
    MatchRecord,
    build_matchup_features,
    kde_win_prob,
    recency_weights,
    surface_profile,
)

DIFF_FEATURES = [i for i, n in enumerate(FEATURE_NAMES) if n.endswith(("_diff", "_centered"))]


def record(day, margin, ace_rate=0.1):
    return MatchRecord(day=day, won=margin > 0, margin=margin, ace_rate=ace_rate, df_rate=0.03, first_in=0.6)


def test_recency_weights_halve_every_180_days_and_sum_to_one():
    w = recency_weights(np.array([0, 180, 360]))
    assert w.sum() == pytest.approx(1)
    assert w[1] / w[0] == pytest.approx(0.5)
    assert w[2] / w[0] == pytest.approx(0.25)


def test_kde_matches_a_numerical_integral_of_the_density():
    # The closed form should agree with integrating the weighted KDE on a fine grid.
    from scipy.stats import gaussian_kde

    rng = np.random.default_rng(0)
    margins = rng.integers(-8, 10, size=40).astype(float)
    weights = recency_weights(rng.integers(0, 700, size=40))
    kde = gaussian_kde(margins, weights=weights, bw_method="scott")
    x = np.linspace(-60, 60, 200_001)
    numeric = kde(x)[x > 0].sum() / kde(x).sum()
    assert kde_win_prob(margins, weights) == pytest.approx(numeric, abs=1e-3)


def test_kde_is_symmetric_and_clipped():
    margins, w = np.array([3.0, -2, 5, 1, -4]), np.full(5, 0.2)
    assert kde_win_prob(margins, w) + kde_win_prob(-margins, w) == pytest.approx(1)
    assert kde_win_prob(np.full(5, 6.0), w) == 0.99  # zero spread: no bandwidth


def test_kde_falls_back_to_win_rate_with_little_data():
    assert kde_win_prob(np.array([]), np.array([])) == 0.5
    assert kde_win_prob(np.array([4.0, -2.0]), np.array([0.75, 0.25])) == pytest.approx(0.75)


def test_recent_form_outweighs_old_form():
    old_wins_recent_losses = [record(0, 6)] * 10 + [record(1000, -6)] * 10
    assert surface_profile(old_wins_recent_losses, reference_day=1000)["weighted_win_rate"] < 0.1


def test_missing_serve_stats_fall_back_to_tour_average():
    profile = surface_profile([record(0, 3, ace_rate=np.nan)], reference_day=10)
    assert profile["ace_rate"] == pytest.approx(0.07)


def test_swapping_players_negates_every_differential():
    a = surface_profile([record(0, 4), record(5, 2), record(9, -1)], 10)
    b = surface_profile([record(0, -3), record(5, 1), record(9, -5)], 10)
    forward = build_matchup_features(a, b, 5, 40, h2h_p1_wins=3, h2h_total=4,
                                     elo_overall_diff=120, elo_surface_diff=80, elo_win_prob=0.62)
    reverse = build_matchup_features(b, a, 40, 5, h2h_p1_wins=1, h2h_total=4,
                                     elo_overall_diff=-120, elo_surface_diff=-80, elo_win_prob=0.38)
    np.testing.assert_allclose(forward[DIFF_FEATURES], -reverse[DIFF_FEATURES])
