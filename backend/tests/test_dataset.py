import numpy as np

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
