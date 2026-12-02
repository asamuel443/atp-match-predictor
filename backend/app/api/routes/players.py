import unicodedata

from fastapi import APIRouter, HTTPException, Query

from app.api.routes.predictions import player_summary, require_store
from app.schemas.prediction import HistoryPoint, PlayerHistory, PlayerSummary, SeasonRecord, SurfaceRecord

router = APIRouter(prefix="/players", tags=["players"])


def _fold(text: str) -> str:
    """Lowercase and strip accents, so "monfils" finds "Gaël Monfils"."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


@router.get("/", response_model=list[PlayerSummary])
async def search_players(q: str = Query("", max_length=50), limit: int = Query(1000, ge=1, le=1000)):
    """Active players whose name contains every word of the query, best-ranked first."""
    store = require_store()
    words = _fold(q).split()
    matches = [p for p in store.players.values() if all(w in _fold(p.name) for w in words)]
    matches.sort(key=lambda p: (p.rank, p.name))
    return [player_summary(p) for p in matches[:limit]]


@router.get("/{player_id}/history", response_model=PlayerHistory)
async def player_history(player_id: str):
    """Monthly Elo and ranking, and tour-level season records, for charts."""
    store = require_store()
    player = store.players.get(player_id)
    if player is None:
        raise HTTPException(404, f"Unknown player id {player_id}")

    monthly = [
        HistoryPoint(month=f"{m // 100}-{m % 100:02d}", elo=elo, elo_hard=hard, elo_clay=clay, elo_grass=grass, rank=rank)
        for m, elo, hard, clay, grass, rank in player.monthly
    ]
    seasons = []
    for year in sorted(player.seasons):
        by_surface = player.seasons[year]
        seasons.append(SeasonRecord(
            year=year,
            wins=sum(w for w, _ in by_surface.values()),
            losses=sum(l for _, l in by_surface.values()),
            by_surface={s: SurfaceRecord(wins=w, losses=l) for s, (w, l) in by_surface.items()},
        ))
    return PlayerHistory(player=player_summary(player), monthly=monthly, seasons=seasons)
