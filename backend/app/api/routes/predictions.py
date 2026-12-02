from fastapi import APIRouter, HTTPException
from app.schemas.prediction import PredictionRequest, PredictionResponse, ModelPrediction
from app.ml.models.registry import get_registry
from app.ml.features.engineering import (
    build_player_surface_profile,
    build_matchup_features,
)
from app.ml.features.sentiment import player_sentiment_score
from app.data.rapidapi_client import get_player_recent_matches, get_head_to_head, get_rankings
import pandas as pd
import numpy as np

router = APIRouter(prefix="/predictions", tags=["predictions"])


async def _build_player_history(player_id: str) -> pd.DataFrame:
    raw_matches = await get_player_recent_matches(player_id, limit=60)
    if not raw_matches:
        return pd.DataFrame()
    rows = []
    for m in raw_matches:
        rows.append({
            "player_id": player_id,
            "date": pd.to_datetime(m.get("date"), errors="coerce"),
            "surface": m.get("surface", "Hard"),
            "winner_id": m.get("player_1_id") if m.get("player_1_score", 0) > m.get("player_2_score", 0)
                         else m.get("player_2_id"),
            "set_diff": m.get("player_1_score", 0) - m.get("player_2_score", 0)
                       if m.get("player_1_id") == player_id
                       else m.get("player_2_score", 0) - m.get("player_1_score", 0),
        })
    return pd.DataFrame(rows).dropna(subset=["date"])


@router.post("/", response_model=PredictionResponse)
async def predict_match(req: PredictionRequest):
    registry = get_registry()
    selected = {k: v for k, v in registry.items()
                if req.model_ids is None or k in req.model_ids}
    if not selected:
        raise HTTPException(status_code=400, detail="No valid model IDs provided")

    # Fetch player histories in parallel
    import asyncio
    p1_hist, p2_hist, h2h, p1_sentiment, p2_sentiment = await asyncio.gather(
        _build_player_history(req.player1_id),
        _build_player_history(req.player2_id),
        get_head_to_head(req.player1_id, req.player2_id),
        player_sentiment_score(req.player1_name),
        player_sentiment_score(req.player2_name),
    )

    surface = req.surface.strip().title()
    p1_profile = build_player_surface_profile(p1_hist, req.player1_id, surface)
    p2_profile = build_player_surface_profile(p2_hist, req.player2_id, surface)

    h2h_p1_wins = sum(1 for m in h2h if str(m.get("winner_id")) == req.player1_id)
    h2h_total = len(h2h)

    features = build_matchup_features(
        p1_profile, p2_profile,
        p1_rank=p1_profile.get("rank", 100),
        p2_rank=p2_profile.get("rank", 100),
        h2h_p1_wins=h2h_p1_wins,
        h2h_total=h2h_total,
        p1_sentiment=p1_sentiment,
        p2_sentiment=p2_sentiment,
    )

    predictions = []
    for model_id, model in selected.items():
        result = model.predict(features)
        predictions.append(ModelPrediction(
            model_id=model_id,
            model_name=model.name,
            p1_win_probability=result["p1_win_probability"],
            p2_win_probability=result["p2_win_probability"],
            trained=getattr(model, "is_trained", True),
        ))

    return PredictionResponse(
        player1_name=req.player1_name,
        player2_name=req.player2_name,
        surface=surface,
        p1_sentiment=round(p1_sentiment, 4),
        p2_sentiment=round(p2_sentiment, 4),
        predictions=predictions,
    )
