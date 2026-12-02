from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import models, players, predictions
from app.core.config import get_settings

settings = get_settings()

app = FastAPI(title=settings.app_name, debug=settings.debug)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(players.router, prefix="/api")
app.include_router(predictions.router, prefix="/api")
app.include_router(models.router, prefix="/api")


@app.get("/api/health")
async def health():
    return {"status": "ok"}
