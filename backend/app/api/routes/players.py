import unicodedata

from fastapi import APIRouter, Query

from app.api.routes.predictions import player_summary, require_store
from app.schemas.prediction import PlayerSummary

router = APIRouter(prefix="/players", tags=["players"])


def _fold(text: str) -> str:
    """Lowercase and strip accents, so "monfils" finds "Gaël Monfils"."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


@router.get("/", response_model=list[PlayerSummary])
async def search_players(q: str = Query("", max_length=50), limit: int = Query(10, ge=1, le=50)):
    """Active players whose name contains every word of the query, best-ranked first."""
    store = require_store()
    words = _fold(q).split()
    matches = [p for p in store.players.values() if all(w in _fold(p.name) for w in words)]
    matches.sort(key=lambda p: (p.rank, p.name))
    return [player_summary(p) for p in matches[:limit]]
