import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.data import load_matches
from app.ml.models import registry
from app.ml.training.dataset import build_dataset

from .conftest import make_match


@pytest.fixture
def client(write_season, monkeypatch):
    """API backed by a tiny synthetic history instead of the trained artifacts."""
    rows = [
        make_match("2010-01-04", "1", "2", winner_name="Jannik Sinner", loser_name="Carlos Alcaraz", winner_rank=1, loser_rank=3),
        make_match("2010-02-01", "2", "3", winner_name="Carlos Alcaraz", loser_name="Gaël Monfils", winner_rank=3, loser_rank=52),
    ]
    _, store = build_dataset(load_matches(write_season(rows)))
    monkeypatch.setattr(registry, "get_store", lambda: store)
    monkeypatch.setattr("app.api.routes.predictions.get_store", lambda: store)

    async def no_news(name):
        return None
    monkeypatch.setattr("app.api.routes.predictions.player_news", no_news)
    return TestClient(app)


def test_search_is_accent_insensitive_and_sorted_by_rank(client):
    assert [p["name"] for p in client.get("/api/players/?q=monfils").json()] == ["Gaël Monfils"]
    assert [p["rank"] for p in client.get("/api/players/").json()] == [1, 3, 52]


def test_prediction_returns_every_model_with_probabilities_that_sum_to_one(client):
    res = client.post("/api/predictions/", json={"player1_id": "1", "player2_id": "2", "surface": "hard"})
    assert res.status_code == 200
    body = res.json()
    assert body["surface"] == "Hard"
    assert body["head_to_head"] == [1, 0]
    assert body["head_to_head_all_levels"] == [1, 0]
    assert [m["winner_name"] for m in body["meetings"]] == ["Jannik Sinner"]
    assert body["player1"]["surface_records"]["Hard"] == {"wins": 1, "losses": 0}
    assert body["player2"]["recent"][0]["tournament"] == "Test Open"  # most recent first
    assert body["player1"]["hand"] == "Right"
    assert {p["model_id"] for p in body["predictions"]} == {"kde", "elo", "logistic", "xgboost", "lightgbm"}
    for p in body["predictions"]:
        assert p["p1_win_probability"] + p["p2_win_probability"] == pytest.approx(1)


def test_prediction_can_run_a_subset_of_models(client):
    res = client.post("/api/predictions/", json={"player1_id": "1", "player2_id": "2", "surface": "Clay", "model_ids": ["kde"]})
    assert [p["model_id"] for p in res.json()["predictions"]] == ["kde"]


@pytest.mark.parametrize("payload, status", [
    ({"player1_id": "1", "player2_id": "1", "surface": "Hard"}, 400),
    ({"player1_id": "1", "player2_id": "2", "surface": "Carpet"}, 400),
    ({"player1_id": "1", "player2_id": "999", "surface": "Hard"}, 404),
    ({"player1_id": "1", "player2_id": "2", "surface": "Hard", "model_ids": ["nope"]}, 400),
])
def test_bad_requests_are_rejected(client, payload, status):
    assert client.post("/api/predictions/", json=payload).status_code == status


def test_every_prediction_explains_itself(client):
    body = client.post("/api/predictions/", json={"player1_id": "1", "player2_id": "2", "surface": "Hard"}).json()
    for p in body["predictions"]:
        assert p["explanation"]["summary"]
        assert all(f["favors"] in (1, 2) for f in p["explanation"]["factors"])


def test_player_history_returns_monthly_points_and_seasons(client):
    body = client.get("/api/players/1/history").json()
    assert body["player"]["name"] == "Jannik Sinner"
    assert body["monthly"][0]["month"] == "2010-01"
    assert body["seasons"][0] == {"year": 2010, "wins": 1, "losses": 0, "by_surface": {"Hard": {"wins": 1, "losses": 0}}}
    assert client.get("/api/players/999/history").status_code == 404


def test_search_returns_every_matching_player_by_default(client):
    assert len(client.get("/api/players/").json()) == 3
    assert len(client.get("/api/players/?limit=2").json()) == 2
