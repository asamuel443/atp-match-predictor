from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "ATP Match Predictor"
    debug: bool = False

    # Optional: recent news sentiment shown alongside predictions (newsapi.org).
    newsapi_key: str = ""

    # Comma-separated origins allowed to call the API from a browser.
    cors_origins: str = "http://localhost:5173"

    # Trained models, scores and the player history store.
    model_dir: str = "./ml_models"

    model_config = {"env_file": ".env", "protected_namespaces": ("settings_",), "extra": "ignore"}

    @property
    def newsapi_enabled(self) -> bool:
        return bool(self.newsapi_key) and not self.newsapi_key.startswith("your_")


@lru_cache
def get_settings() -> Settings:
    return Settings()
