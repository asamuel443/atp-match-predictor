from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from app.data.news_client import fetch_player_news

_analyzer = SentimentIntensityAnalyzer()


def score_text(text: str) -> float:
    """Returns compound sentiment in [-1, 1]."""
    return _analyzer.polarity_scores(text)["compound"]


async def player_sentiment_score(player_name: str, days_back: int = 30) -> float:
    """
    Fetch recent news for a player and return a weighted average sentiment.
    More recent articles are weighted higher (linear decay by position in list).
    Returns 0.0 (neutral) if no news found.
    """
    articles = await fetch_player_news(player_name, days_back=days_back)
    if not articles:
        return 0.0

    scores = []
    for article in articles:
        text = f"{article.get('title', '')} {article.get('description', '')}"
        scores.append(score_text(text))

    n = len(scores)
    weights = [n - i for i in range(n)]
    weighted = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
    return float(weighted)
