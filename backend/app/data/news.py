"""
Recent news per player (adapted from the tennis_agent project's news index).

Headlines come from a Google News RSS search for each player and are cached in a local
SQLite FTS5 index, so repeat lookups are instant and searchable. Each headline gets a VADER
sentiment score, and injury-related headlines are flagged.

Context only: there's no news archive for historical matches, so the models never see this.
"""

import asyncio
import calendar
import re
import sqlite3
import time
import unicodedata
from datetime import datetime, timezone

import feedparser
import httpx
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from app.core.config import get_settings

GOOGLE_NEWS_URL = "https://news.google.com/rss/search"
REFRESH_SECONDS = 60 * 60
LOOKBACK_DAYS = 30
MAX_HEADLINES = 6

INJURY_RE = re.compile(
    r"\b(injur\w*|surgery|withdr[ae]w\w*|withdrawn|ruled out|pull(?:s|ed)? out|sidelined|illness|setback)\b",
    re.IGNORECASE,
)

_analyzer = SentimentIntensityAnalyzer()

# How close an injury word must be to the player's surname to count as being about them:
# shortly after ("Sinner has undergone surgery") or just before ("Injury forces Sinner out").
WORDS_AFTER_NAME = 8
WORDS_BEFORE_NAME = 2


def mentions_injury(title: str, player_name: str) -> bool:
    """True if the headline reports an injury or withdrawal for this player, not someone else in it."""
    words = re.findall(r"[\w']+", _fold(title).lower())
    surname = _fold(player_name).lower().split()[-1]
    name_at = [i for i, w in enumerate(words) if w == surname or w == f"{surname}'s"]
    injury_at = [i for i, w in enumerate(words) if INJURY_RE.fullmatch(w)]
    injury_at += [i for i in range(len(words) - 1) if INJURY_RE.fullmatch(f"{words[i]} {words[i + 1]}")]
    return any(0 < k - n <= WORDS_AFTER_NAME or 0 < n - k <= WORDS_BEFORE_NAME for n in name_at for k in injury_at)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(get_settings().news_db_path)
    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS news USING fts5(title, source, link UNINDEXED, published UNINDEXED)")
    conn.execute("CREATE TABLE IF NOT EXISTS fetches (query TEXT PRIMARY KEY, fetched_at REAL)")
    return conn


async def fetch_feed(query: str) -> bytes:
    params = {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    async with httpx.AsyncClient(timeout=8, headers={"User-Agent": "Mozilla/5.0"}) as client:
        r = await client.get(GOOGLE_NEWS_URL, params=params)
        r.raise_for_status()
        return r.content


def index_feed(conn: sqlite3.Connection, feed: bytes) -> int:
    """Add new entries from an RSS feed to the index. Returns how many were new."""
    added = 0
    for entry in feedparser.parse(feed).entries:
        link = entry.get("link", "")
        if not link or conn.execute("SELECT 1 FROM news WHERE link = ?", (link,)).fetchone():
            continue
        source = entry.get("source", {}).get("title", "")
        title = entry.get("title", "")
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]  # Google News appends " - Source"
        parsed = entry.get("published_parsed")
        published = calendar.timegm(parsed) if parsed else time.time()
        conn.execute("INSERT INTO news (title, source, link, published) VALUES (?, ?, ?, ?)",
                     (title, source, link, published))
        added += 1
    conn.commit()
    return added


async def refresh(player_name: str) -> None:
    """Re-fetch a player's headlines if the cached copy is older than REFRESH_SECONDS."""
    query = f'"{player_name}" tennis when:{LOOKBACK_DAYS}d'
    with _connect() as conn:
        row = conn.execute("SELECT fetched_at FROM fetches WHERE query = ?", (query,)).fetchone()
        if row and time.time() - row[0] < REFRESH_SECONDS:
            return
    feed = await fetch_feed(query)
    with _connect() as conn:
        index_feed(conn, feed)
        conn.execute("INSERT OR REPLACE INTO fetches VALUES (?, ?)", (query, time.time()))


def search(player_name: str, limit: int = MAX_HEADLINES) -> list[dict]:
    """Indexed headlines from the last LOOKBACK_DAYS that mention every part of the player's name, newest first."""
    tokens = re.findall(r"\w+", _fold(player_name))
    if not tokens:
        return []
    match = " AND ".join(f'title:"{t}"' for t in tokens)
    since = time.time() - LOOKBACK_DAYS * 86400
    with _connect() as conn:
        rows = conn.execute(
            "SELECT title, source, link, published FROM news WHERE news MATCH ? AND published >= ? "
            "ORDER BY published DESC LIMIT ?",
            (match, since, limit),
        ).fetchall()
    return [
        {
            "title": title,
            "source": source,
            "link": link,
            "published": datetime.fromtimestamp(published, timezone.utc).strftime("%Y-%m-%d"),
            "sentiment": round(_analyzer.polarity_scores(title)["compound"], 3),
            "injury": mentions_injury(title, player_name),
        }
        for title, source, link, published in rows
    ]


async def player_news(player_name: str) -> dict | None:
    """Recent headlines, average sentiment and an injury flag. None if news is disabled or unavailable."""
    if not get_settings().news_enabled:
        return None
    try:
        await refresh(player_name)
    except (httpx.HTTPError, sqlite3.Error):
        pass  # fall back to whatever is already indexed
    try:
        headlines = await asyncio.to_thread(search, player_name)
    except sqlite3.Error:
        return None
    sentiments = [h["sentiment"] for h in headlines]
    return {
        "headlines": headlines,
        "sentiment": round(sum(sentiments) / len(sentiments), 3) if sentiments else None,
        "injury_alert": any(h["injury"] for h in headlines),
    }
