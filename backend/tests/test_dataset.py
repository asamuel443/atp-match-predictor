import numpy as np
import pytest

from app.ml.data import load_matches
from app.ml.training.dataset import build_dataset
from app.ml.training.train import rank_baseline_accuracy

from .conftest import make_match


def build(write_season, rows):
    dataset, store = build_dataset(load_matches(write_season(rows, year=2010)))
    return dataset, store


def test_features_only_use_earlier_matches(write_season):
    rows = [make_match(f"2010-0{m}-01", 1, 2) for m in range(1, 5)]
    dataset, _ = build(write_season, rows)
    # Before the k-th meeting, each player has exactly k earlier matches.
    counts = dataset[["p1_match_count", "p2_match_count"]].to_numpy()
    np.testing.assert_array_equal(counts[:, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(counts[:, 1], [0, 1, 2, 3])


def test_first_meeting_has_no_head_to_head(write_season):
    rows = [make_match("2010-01-04", 1, 2), make_match("2010-02-01", 1, 2)]
    dataset, store = build(write_season, rows)
    assert dataset.loc[0, "h2h_rate_centered"] == 0
    assert abs(dataset.loc[1, "h2h_rate_centered"]) == 0.5  # player 1 won the only earlier meeting
    assert store.head_to_head("1", "2") == (2, 2)


def test_surface_history_is_kept_separate(write_season):
    rows = [make_match("2010-01-04", 1, 2, surface="Clay"), make_match("2010-02-01", 1, 2, surface="Grass")]
    dataset, _ = build(write_season, rows)
    assert dataset.loc[1, "p1_match_count"] == 0  # the clay match doesn't count on grass


def test_label_follows_the_random_orientation(write_season):
    rows = [make_match(f"2010-{m:02d}-01", 1, 2, winner_rank=1, loser_rank=100) for m in range(1, 13)]
    dataset, _ = build(write_season, rows)
    assert 0 < dataset["label"].mean() < 1  # both orientations occur
    # The listed winner (rank 1) is player 1 exactly when the label is 1.
    np.testing.assert_array_equal(dataset["p1_rank"] == 1, dataset["label"] == 1)


def test_rank_baseline_counts_ties_as_half(write_season):
    rows = [make_match("2010-01-04", 1, 2, winner_rank=5, loser_rank=5)]
    dataset, _ = build(write_season, rows)
    assert rank_baseline_accuracy(dataset) == 0.5


def test_store_keeps_latest_rank_and_trims_inactive_players(write_season):
    rows = [
        make_match("2010-01-04", 1, 2, winner_rank=30),
        make_match("2010-06-07", 1, 3, winner_rank=12),
    ]
    _, store = build(write_season, rows)
    assert store.players["1"].rank == 12
    trimmed = store.trimmed(active_since_day=store.players["3"].last_day)
    assert set(trimmed.players) == {"1", "3"}
    assert ("1", "2") not in trimmed.h2h_wins


def test_store_tracks_profile_records_titles_and_meetings(write_season):
    rows = [
        make_match("2010-01-04", 1, 2, surface="Clay", rnd="F"),
        make_match("2010-03-01", 2, 1, surface="Hard", rnd="SF", winner_age=21.2, loser_age=23.2),
        make_match("2010-05-03", 1, 2, surface="Clay", rnd="F", tourney_level="D", winner_age=23.4),  # Davis Cup: not a title
        make_match("2010-11-08", 1, 2, surface="Hard", rnd="F", tourney_name="NextGen Finals"),  # exhibition: not a title
    ]
    _, store = build(write_season, rows)
    p1 = store.players["1"]
    assert (p1.country, p1.hand, p1.height_cm) == ("ITA", "R", 191)
    assert p1.titles == 1
    assert p1.surface_record == {"Clay": [2, 0], "Hard": [1, 1]}
    assert round(p1.age_on(store.last_day), 1) == 23.0
    assert [r.day for r in store.meetings_between("2", "1")] == sorted((r.day for r in p1.recent), reverse=True)
    assert len(p1.recent) == 4


def test_lower_level_matches_feed_ratings_but_not_training_rows_or_records(tmp_path):
    import pandas as pd

    pd.DataFrame([make_match("2010-01-04", 1, 2)]).to_csv(tmp_path / "atp_matches_2010.csv", index=False)
    pd.DataFrame([make_match("2009-12-28", 1, 3, tourney_level="C")]).to_csv(
        tmp_path / "atp_matches_qual_chall_2010.csv", index=False)
    dataset, store = build_dataset(load_matches(tmp_path))

    assert len(dataset) == 1  # only the tour match is a training row
    assert dataset.loc[0, "p1_match_count"] + dataset.loc[0, "p2_match_count"] == 1  # but the Challenger match is history
    assert store.elo.matches[("1", "All")] == 2
    assert store.players["1"].surface_record == {"Hard": [1, 0]}  # displayed record is tour-only
    assert [r.tournament for r in store.players["1"].recent] == ["Test Open"]
    assert store.meetings_between("1", "3") == []


def test_walkovers_and_retirements_are_recorded_but_walkovers_are_not_training_rows(write_season):
    rows = [
        make_match("2010-01-04", 1, 2, score="W/O"),
        make_match("2010-01-18", 3, 1, score="6-3 2-1 RET"),
        make_match("2010-02-15", 1, 4),
    ]
    dataset, store = build(write_season, rows)
    assert len(dataset) == 2  # the walkover was never played
    assert store.players["2"].last_withdrawal_day is not None
    assert len(store.players["2"].match_days) == 0  # a walkover isn't a match played
    assert store.players["1"].last_withdrawal_day == store.players["1"].match_days[0]  # retired in that match
    assert store.fitness("1", store.players["1"].match_days[-1] + 10) == {"days_since_match": 10, "matches_last_14d": 1}
    # Before the third match, player 1 had been out 28 days and player 4 had never played (capped at a year).
    assert abs(dataset.iloc[1]["layoff_diff"]) == pytest.approx(np.log1p(365) - np.log1p(28))


def test_store_keeps_monthly_rating_snapshots_and_tour_season_records(write_season):
    rows = [
        make_match("2010-01-04", 1, 2, surface="Clay", winner_rank=30),
        make_match("2010-01-18", 1, 3, surface="Hard", winner_rank=25),
        make_match("2010-03-01", 2, 1, surface="Hard", loser_rank=float("nan")),
    ]
    _, store = build(write_season, rows)
    monthly = store.players["1"].monthly
    assert [p[0] for p in monthly] == [201001, 201003]  # one point per month, latest wins
    month, elo, hard, clay, grass, rank = monthly[0]
    assert rank == 25 and hard is not None and clay is not None and grass is None
    assert monthly[1][5] is None  # unranked at that match
    assert monthly[1][1] < elo  # lost, so overall Elo dropped
    assert store.players["1"].seasons == {2010: {"Clay": [1, 0], "Hard": [1, 1]}}
