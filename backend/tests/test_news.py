import time
from email.utils import formatdate

import httpx
import pytest

from app.core.config import get_settings
from app.data import news


def rss(*items: tuple[str, str, float]) -> bytes:
    """A Google News-style feed: (title, source, unix time) per item."""
    body = "".join(
        f"<item><title>{title} - {source}</title><link>https://example.com/{i}</link>"
        f"<pubDate>{formatdate(ts, usegmt=True)}</pubDate><source url='https://example.com'>{source}</source></item>"
        for i, (title, source, ts) in enumerate(items)
    )
    return f"<?xml version='1.0'?><rss version='2.0'><channel><title>t</title>{body}</channel></rss>".encode()


@pytest.fixture(autouse=True)
def news_db(tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), "news_db_path", str(tmp_path / "news.db"))
    monkeypatch.setattr(get_settings(), "news_enabled", True)


@pytest.fixture
def feed(monkeypatch):
    """Serve the given feed bytes instead of calling Google News, counting calls."""
    calls = []

    def serve(content: bytes):
        async def fake_fetch(query):
            calls.append(query)
            return content
        monkeypatch.setattr(news, "fetch_feed", fake_fetch)
        return calls
    return serve


async def test_headlines_are_indexed_scored_and_flagged(feed):
    now = time.time()
    feed(rss(
        ("Jannik Sinner out of Australian Open after knee surgery", "ATP Tour", now - 3600),
        ("Jannik Sinner wins a brilliant final", "BBC Sport", now - 7200),
        ("Carlos Alcaraz cruises into quarterfinals", "ESPN", now - 3600),
    ))
    result = await news.player_news("Jannik Sinner")

    titles = [h["title"] for h in result["headlines"]]
    assert titles == ["Jannik Sinner out of Australian Open after knee surgery", "Jannik Sinner wins a brilliant final"]
    assert result["headlines"][0]["source"] == "ATP Tour"  # " - Source" suffix stripped from title
    assert result["headlines"][0]["injury"] and not result["headlines"][1]["injury"]
    assert result["injury_alert"]
    assert result["headlines"][1]["sentiment"] > 0


async def test_old_headlines_are_excluded(feed):
    feed(rss(("Jannik Sinner wins", "BBC", time.time() - 60 * 86400)))
    assert (await news.player_news("Jannik Sinner"))["headlines"] == []


async def test_feed_is_cached_and_deduplicated(feed):
    calls = feed(rss(("Jannik Sinner wins", "BBC", time.time())))
    await news.player_news("Jannik Sinner")
    await news.player_news("Jannik Sinner")
    assert len(calls) == 1
    with news._connect() as conn:
        news.index_feed(conn, rss(("Jannik Sinner wins", "BBC", time.time())))
        assert conn.execute("SELECT count(*) FROM news").fetchone()[0] == 1


async def test_search_ignores_accents(feed):
    feed(rss(("Gael Monfils announces final season", "L'Equipe", time.time())))
    assert len((await news.player_news("Gaël Monfils"))["headlines"]) == 1


async def test_network_failure_falls_back_to_cached_headlines(monkeypatch):
    async def down(query):
        raise httpx.ConnectError("offline")
    monkeypatch.setattr(news, "fetch_feed", down)
    result = await news.player_news("Jannik Sinner")
    assert result == {"headlines": [], "sentiment": None, "injury_alert": False}


async def test_disabled_news_returns_none(monkeypatch):
    monkeypatch.setattr(get_settings(), "news_enabled", False)
    assert await news.player_news("Jannik Sinner") is None


@pytest.mark.parametrize("title, player, expected", [
    ("Jannik Sinner out of Australian Open after knee surgery", "Jannik Sinner", True),
    ("John Isner reacts to news Jannik Sinner has undergone surgery", "Jannik Sinner", True),
    ("Bublik analyzes Jannik Sinner's setback", "Jannik Sinner", True),
    ("Injury forces Medvedev out of Rome", "Daniil Medvedev", True),
    ("Sinner pulls out of Paris", "Jannik Sinner", True),
    # Someone else's injury in the same headline:
    ("Jannik Sinner withdraws as Daniil Medvedev joins Six Kings Slam line-up", "Daniil Medvedev", False),
    ("Daniil Medvedev wins in Rome", "Daniil Medvedev", False),
])
def test_injury_flag_only_counts_this_players_injury(title, player, expected):
    assert news.mentions_injury(title, player) is expected
