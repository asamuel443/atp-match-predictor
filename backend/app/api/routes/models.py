from fastapi import APIRouter

from app.ml.models.registry import get_scores, list_models

router = APIRouter(prefix="/models", tags=["models"])


@router.get("/")
async def get_models():
    return {"models": list_models()}


@router.get("/scores")
async def get_model_scores():
    """Held-out test metrics from the last training run."""
    return get_scores()
