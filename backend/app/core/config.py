from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    app_name: str = "Tennis Predictor"
    debug: bool = False

    # Database
    database_url: str = "postgresql+asyncpg://tennis:tennis@localhost:5432/tennis_predictor"

    # RapidAPI
    rapidapi_key: str = ""
    rapidapi_host: str = "api-tennis.p.rapidapi.com"

    # NewsAPI
    newsapi_key: str = ""

    # Redis (optional caching)
    redis_url: str = "redis://localhost:6379"

    # Model storage
    model_dir: str = "./ml_models"

    model_config = {"env_file": ".env", "protected_namespaces": ("settings_",)}


@lru_cache
def get_settings() -> Settings:
    return Settings()
