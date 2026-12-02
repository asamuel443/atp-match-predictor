from fastapi import APIRouter
from app.data.rapidapi_client import get_upcoming_matches, get_rankings

router = APIRouter(prefix="/matches", tags=["matches"])


@router.get("/upcoming")
async def upcoming_matches(tournament_id: str | None = None):
    matches = await get_upcoming_matches(tournament_id)
    return {"matches": matches}


@router.get("/rankings")
async def atp_rankings():
    rankings = await get_rankings("ATP")
    return {"rankings": rankings[:50]}
