from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "ATP Match Predictor"
    debug: bool = False

    # Recent headlines per player from Google News RSS, cached in a local SQLite index.
    # Shown for context only; the models don't use news.
    news_enabled: bool = True
    news_db_path: str = "./news.db"

    # Comma-separated origins allowed to call the API from a browser.
    cors_origins: str = "http://localhost:5173"

    # Trained models, scores and the player history store.
    model_dir: str = "./ml_models"

    model_config = {"env_file": ".env", "protected_namespaces": ("settings_",), "extra": "ignore"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
