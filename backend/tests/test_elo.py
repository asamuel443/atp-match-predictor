import pytest

from app.ml.features.elo import BASE_RATING, OVERALL, SURFACE_RAMP, SURFACE_WEIGHT, EloBook, expected_score, k_factor


def test_expected_score_is_symmetric_and_400_points_is_10_to_1():
    assert expected_score(1500, 1500) == 0.5
    assert expected_score(1700, 1500) + expected_score(1500, 1700) == pytest.approx(1)
    assert expected_score(1900, 1500) == pytest.approx(10 / 11)


def test_k_factor_shrinks_with_experience():
    assert k_factor(0) > k_factor(10) > k_factor(200)


def test_update_is_zero_sum_for_equally_experienced_players():
    book = EloBook()
    book.update("a", "b", "Clay")
    for key in (OVERALL, "Clay"):
        assert book.rating("a", key) + book.rating("b", key) == pytest.approx(2 * BASE_RATING)
        assert book.rating("a", key) > BASE_RATING
    assert book.rating("a", "Grass") == BASE_RATING  # other surfaces untouched


def test_upsets_move_ratings_more_than_expected_wins():
    book = EloBook(ratings={("fav", OVERALL): 1800, ("dog", OVERALL): 1500})
    book.update("fav", "dog", "Hard")
    expected_gain = book.rating("fav") - 1800
    book = EloBook(ratings={("fav", OVERALL): 1800, ("dog", OVERALL): 1500})
    book.update("dog", "fav", "Hard")
    upset_gain = book.rating("dog") - 1500
    assert upset_gain > 3 * expected_gain


def test_surface_rating_phases_in_with_surface_experience():
    book = EloBook(ratings={("p", OVERALL): 1600, ("p", "Clay"): 1800})
    assert book.blended("p", "Clay") == 1600  # no clay matches yet: overall only
    book.matches[("p", "Clay")] = SURFACE_RAMP
    assert book.blended("p", "Clay") == pytest.approx(1600 + SURFACE_WEIGHT * 200)
