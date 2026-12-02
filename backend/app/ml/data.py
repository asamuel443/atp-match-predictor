"""
Loads Jeff Sackmann / Tennis Abstract ATP match data from backend/data/
(CC BY-NC-SA 4.0; see backend/data/README.md).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

FIRST_YEAR = 2000
SURFACES = ["Hard", "Clay", "Grass"]

_SET_RE = re.compile(r"(\d+)-(\d+)")

# Qualifying comes first, round-robin stages before knockouts; the bronze match is played alongside the final.
ROUND_ORDER = {
    "Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "RR": 5,
    "R128": 6, "R64": 7, "R32": 8, "R16": 9, "QF": 10, "SF": 11, "BR": 12, "F": 13,
}


def parse_games(score: str) -> tuple[int, int] | None:
    """
    Total games won by the winner and loser, from a score like "6-4 3-6 7-6(5)".
    Returns None for walkovers and unparseable scores. Retirements count the games played.
    """
    if not isinstance(score, str) or "W/O" in score.upper():
        return None
    sets = _SET_RE.findall(score)
    if not sets:
        return None
    return sum(int(w) for w, _ in sets), sum(int(l) for _, l in sets)


def _season_files(data_dir: Path, pattern: str) -> list[Path]:
    return sorted(p for p in data_dir.glob(pattern) if int(p.stem[-4:]) >= FIRST_YEAR)


def load_matches(data_dir: Path = DATA_DIR, include_lower_levels: bool = True) -> pd.DataFrame:
    """
    Every season file in data_dir from FIRST_YEAR on, sorted chronologically.

    Tour-level matches have tour=True. With include_lower_levels, Challenger and tour qualifying
    matches are added with tour=False: they feed ratings and form, since that's where most
    players outside the top 100 compete, but models are only trained and scored on tour matches.
    """
    tour_paths = _season_files(data_dir, "atp_matches_[0-9][0-9][0-9][0-9].csv")
    if not tour_paths:
        raise FileNotFoundError(f"No atp_matches_YYYY.csv files in {data_dir}")
    frames = [pd.read_csv(p, low_memory=False).assign(tour=True) for p in tour_paths]
    if include_lower_levels:
        lower = _season_files(data_dir, "atp_matches_qual_chall_[0-9][0-9][0-9][0-9].csv")
        frames += [pd.read_csv(p, low_memory=False).assign(tour=False) for p in lower]
    df = pd.concat(frames, ignore_index=True)

    df["date"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d", errors="coerce")
    df["surface"] = df["surface"].astype(str).str.strip().str.title()
    df = df[df["surface"].isin(SURFACES)]
    df = df.dropna(subset=["date", "winner_id", "loser_id"])
    df["winner_id"] = df["winner_id"].astype(int).astype(str)
    df["loser_id"] = df["loser_id"].astype(int).astype(str)

    # Walkovers (the loser withdrew before playing) and retirements (quit mid-match) are kept
    # as injury signals. Walkovers have no games and never become training rows.
    score = df["score"].astype(str).str.upper()
    df["walkover"] = score.str.contains("W/O|WALKOVER", regex=True)
    df["retired"] = score.str.contains("RET", regex=False)
    games = df["score"].map(parse_games)
    df = df[games.notna() | df["walkover"]].copy()
    games = games[df.index]
    df["winner_games"] = [g[0] if g else 0 for g in games]
    df["loser_games"] = [g[1] if g else 0 for g in games]

    # Every match carries its tournament's start date, so order rounds explicitly:
    # a final must come after the semifinals it depends on.
    df["round_order"] = df["round"].map(ROUND_ORDER).fillna(0)
    return df.sort_values(["date", "tourney_id", "round_order", "match_num"], kind="stable").reset_index(drop=True)


def rank_or_default(value, default: int = 500) -> int:
    """Unranked players get a rank well outside the top 100 rather than a mid-table one."""
    r = pd.to_numeric(value, errors="coerce")
    return default if pd.isna(r) else int(r)


def safe_ratio(num, den) -> float:
    num, den = pd.to_numeric(num, errors="coerce"), pd.to_numeric(den, errors="coerce")
    if pd.isna(num) or pd.isna(den) or den <= 0:
        return np.nan
    return float(num) / float(den)
