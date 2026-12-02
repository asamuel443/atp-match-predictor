import httpx
from datetime import datetime, timedelta
from app.core.config import get_settings

settings = get_settings()

NEWSAPI_URL = "https://newsapi.org/v2/everything"


async def fetch_player_news(player_name: str, days_back: int = 30) -> list[dict]:
    from_date = (datetime.utcnow() - timedelta(days=days_back)).strftime("%Y-%m-%d")
    params = {
        "q": f'"{player_name}" tennis',
        "from": from_date,
        "sortBy": "relevancy",
        "language": "en",
        "pageSize": 20,
        "apiKey": settings.newsapi_key,
    }
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(NEWSAPI_URL, params=params)
        r.raise_for_status()
        return r.json().get("articles", [])
