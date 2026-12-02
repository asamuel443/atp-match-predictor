import numpy as np
import pytest

from app.ml.explain import MatchContext, explain
from app.ml.features.engineering import FEATURE_NAMES
from app.ml.models.elo_model import EloModel
from app.ml.models.kde_model import KDEModel

CTX = MatchContext(
    surface="Clay", names=("Ben Shelton", "Daniil Medvedev"), ranks=(5, 8),
    surface_elo=(2147, 2218), win_rate=(0.7, 0.75), surface_matches=(49, 113),
    ace_rate=(0.12, 0.06), h2h=(1, 0), days_since_match=(7, 60), matches_last_14d=(4, 0),
)


def contributions(**by_feature):
    out = np.zeros(len(FEATURE_NAMES))
    for name, value in by_feature.items():
        out[FEATURE_NAMES.index(name)] = value
    return out


def test_factors_group_features_and_sort_by_impact():
    result = explain(contributions(elo_diff=-0.2, surface_elo_diff=-0.1, rank_diff=0.05, h2h_rate_centered=0.01), 0.43, CTX)
    assert [(f["factor"], f["favors"], f["strength"]) for f in result["factors"]] == [
        ("elo", 2, "moderate"),  # the two Elo features combine to -0.3
        ("ranking", 1, "slight"),
    ]  # head-to-head's 0.01 is negligible and dropped


def test_summary_names_the_favorite_the_main_reason_and_the_counterweight():
    summary = explain(contributions(elo_prob_centered=-0.4, rank_diff=0.1), 0.43, CTX)["summary"]
    assert summary.startswith("Favors Daniil Medvedev at 57%.")
    assert "Biggest reason: Elo rating (clay-adjusted 2147 vs 2218)" in summary
    assert "Working for Ben Shelton: ATP ranking (#5 vs #8)" in summary


def test_close_matches_are_called_close():
    assert explain(contributions(rank_diff=0.04), 0.51, CTX)["summary"].startswith("Too close to call")


def test_head_to_head_detail_names_the_leader():
    factors = explain(contributions(h2h_rate_centered=0.2), 0.55, CTX)["factors"]
    assert factors[0]["detail"] == "Ben Shelton leads 1–0"


@pytest.mark.parametrize("model", [KDEModel(), EloModel()])
def test_rule_based_contributions_point_the_same_way_as_the_prediction(model):
    features = np.zeros(len(FEATURE_NAMES))
    features[FEATURE_NAMES.index("kde_win_prob_diff")] = 0.2
    features[FEATURE_NAMES.index("rank_diff")] = 0.3
    features[FEATURE_NAMES.index("elo_prob_centered")] = 0.15
    p = model.predict_proba(features)
    assert np.sign(model.contributions(features).sum()) == np.sign(p - 0.5)


def test_fitness_detail_mentions_layoffs_and_workload():
    factors = explain(contributions(layoff_diff=0.3), 0.58, CTX)["factors"]
    assert factors[0]["detail"] == "last played 7 vs 60 days ago, 4 vs 0 matches in the last 2 weeks"


def test_unranked_players_are_described_as_unranked():
    ctx = MatchContext(**{**CTX.__dict__, "ranks": (5, 500)})
    assert explain(contributions(rank_diff=0.3), 0.6, ctx)["factors"][0]["detail"] == "#5 vs unranked"
