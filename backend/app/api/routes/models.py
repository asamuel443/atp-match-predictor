import json
from pathlib import Path
from fastapi import APIRouter
from app.ml.models.registry import list_models
from app.core.config import get_settings

router = APIRouter(prefix="/models", tags=["models"])
settings = get_settings()


@router.get("/")
async def get_models():
    return {"models": list_models()}


@router.get("/scores")
async def get_model_scores():
    scores_path = Path(settings.model_dir) / "scores.json"
    if scores_path.exists():
        with open(scores_path) as f:
            return json.load(f)
    return {}
