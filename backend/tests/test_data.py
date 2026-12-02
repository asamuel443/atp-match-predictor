from app.ml.data import load_matches, parse_games, rank_or_default

from .conftest import make_match


def test_parse_games_sums_every_set_and_ignores_tiebreak_points():
    assert parse_games("6-4 3-6 7-6(5)") == (16, 16)
    assert parse_games("7-6(10) 6-7(3) 6-2") == (19, 15)


def test_parse_games_keeps_games_played_before_a_retirement():
    assert parse_games("6-3 2-1 RET") == (8, 4)


def test_parse_games_rejects_walkovers_and_garbage():
    assert parse_games("W/O") is None
    assert parse_games("") is None
    assert parse_games(None) is None


def test_unranked_players_get_a_low_default_rank():
    assert rank_or_default(float("nan")) == 500
    assert rank_or_default("12") == 12


def test_load_matches_reads_ids_as_strings(write_season):
    # Regression: numeric IDs compared against string IDs silently matched nothing,
    # leaving every player with an empty history.
    folder = write_season([make_match("2010-01-04", 104925, 104745)])
    matches = load_matches(folder)
    assert matches.loc[0, "winner_id"] == "104925"


def test_load_matches_flags_walkovers_and_retirements_and_drops_unsupported_surfaces(write_season):
    folder = write_season([
        make_match("2010-01-04", 1, 2),
        make_match("2010-01-04", 3, 4, score="W/O"),
        make_match("2010-01-04", 5, 6, score="6-3 2-1 RET"),
        make_match("2010-01-04", 7, 8, surface="Carpet"),
    ])
    matches = load_matches(folder).set_index("winner_id")
    assert list(matches.index) == ["1", "3", "5"]
    assert list(matches["walkover"]) == [False, True, False]
    assert list(matches["retired"]) == [False, False, True]


def test_load_matches_orders_rounds_within_a_tournament(write_season):
    # Every match in a tournament shares its start date; the final must still come last.
    folder = write_season([
        make_match("2010-01-04", 1, 2, rnd="F", match_num=1),
        make_match("2010-01-04", 1, 3, rnd="SF", match_num=2),
        make_match("2010-01-04", 1, 4, rnd="QF", match_num=3),
    ])
    assert list(load_matches(folder)["round"]) == ["QF", "SF", "F"]
