import httpx
from typing import Any
from app.core.config import get_settings

settings = get_settings()

HEADERS = {
    "X-RapidAPI-Key": settings.rapidapi_key,
    "X-RapidAPI-Host": settings.rapidapi_host,
}
BASE_URL = "https://api-tennis.p.rapidapi.com"


async def _get(endpoint: str, params: dict | None = None) -> Any:
    async with httpx.AsyncClient(timeout=15) as client:
        r = await client.get(f"{BASE_URL}{endpoint}", headers=HEADERS, params=params)
        r.raise_for_status()
        return r.json()


async def get_upcoming_matches(tournament_id: str | None = None) -> list[dict]:
    params = {"method": "get_fixtures", "APIkey": settings.rapidapi_key}
    if tournament_id:
        params["tournament_id"] = tournament_id
    data = await _get("/", params=params)
    return data.get("result", [])


async def get_player_stats(player_id: str) -> dict:
    data = await _get("/", params={
        "method": "get_players",
        "player_id": player_id,
        "APIkey": settings.rapidapi_key,
    })
    results = data.get("result", [])
    return results[0] if results else {}


async def get_head_to_head(player1_id: str, player2_id: str) -> list[dict]:
    data = await _get("/", params={
        "method": "get_H2H",
        "player_id_1": player1_id,
        "player_id_2": player2_id,
        "APIkey": settings.rapidapi_key,
    })
    return data.get("result", {}).get("H2H", [])


async def get_player_recent_matches(player_id: str, limit: int = 30) -> list[dict]:
    data = await _get("/", params={
        "method": "get_fixtures",
        "player_id": player_id,
        "APIkey": settings.rapidapi_key,
    })
    matches = data.get("result", [])
    return matches[:limit]


async def get_rankings(tour: str = "ATP") -> list[dict]:
    data = await _get("/", params={
        "method": "get_standings",
        "standing_type": "ranking",
        "tour": tour,
        "APIkey": settings.rapidapi_key,
    })
    return data.get("result", [])

async def search_players(name: str) -> list[dict]:
    data = await _get("/", params={
        "method": "get_players",
        "player_name": name,
        "APIkey": settings.rapidapi_key,
    })
    return data.get("result", [])

