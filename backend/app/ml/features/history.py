"""
Running record of every player's past matches, updated one match at a time in date order.
Training reads features from it *before* recording each match, so a match never sees itself
or anything after it. The final state is saved and reused to serve live predictions.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.ml.data import rank_or_default, safe_ratio
from app.ml.features.elo import EloBook
from app.ml.features.engineering import MatchRecord, build_matchup_features, fitness_profile, surface_profile

MAX_HISTORY = 120  # per player and surface; older matches have negligible recency weight
RECENT_RESULTS = 10
TITLE_LEVELS = {"G", "M", "A", "F", "O"}  # Slams, Masters, tour events, Tour Finals, Olympics (not Davis Cup)


@dataclass(frozen=True)
class Result:
    """A finished match, kept for display (recent form and head-to-head history)."""
    day: int
    tournament: str
    round: str
    surface: str
    winner_id: str
    winner_name: str
    loser_id: str
    loser_name: str
    score: str


@dataclass
class Player:
    id: str
    name: str
    rank: int = 500
    last_day: int = 0
    last_tour_day: int = 0
    country: str = ""
    hand: str = ""                      # "R", "L" or "U" (unknown)
    height_cm: int | None = None
    birth_day: int | None = None        # approximate, from age at each match
    titles: int = 0
    surface_record: dict[str, list[int]] = field(default_factory=dict)  # surface -> [wins, losses]
    match_days: deque = field(default_factory=lambda: deque(maxlen=30))  # days of recent matches played, any level
    last_withdrawal_day: int | None = None  # last retirement mid-match or walkover given
    # For charts: one snapshot per month played, [yyyymm, overall Elo, hard, clay, grass, rank],
    # with None for a surface the player hasn't played on yet.
    monthly: list = field(default_factory=list)
    seasons: dict[int, dict[str, list[int]]] = field(default_factory=dict)  # year -> surface -> [wins, losses], tour only
    recent: deque = field(default_factory=lambda: deque(maxlen=RECENT_RESULTS))

    def age_on(self, day: int) -> float | None:
        return None if self.birth_day is None else (day - self.birth_day) / 365.25


@dataclass
class HistoryStore:
    # Plain dicts rather than defaultdicts so the store can be pickled for serving.
    records: dict[tuple[str, str], deque] = field(default_factory=dict)
    h2h_wins: dict[tuple[str, str], int] = field(default_factory=dict)
    meetings: dict[tuple[str, str], list[Result]] = field(default_factory=dict)  # keyed by sorted id pair
    players: dict[str, Player] = field(default_factory=dict)
    elo: EloBook = field(default_factory=EloBook)
    last_day: int = 0

    def profile(self, player_id: str, surface: str, reference_day: int) -> dict:
        return surface_profile(list(self.records.get((player_id, surface), [])), reference_day)

    def head_to_head(self, p1_id: str, p2_id: str) -> tuple[int, int]:
        """(player 1's wins, total meetings)."""
        p1_wins = self.h2h_wins.get((p1_id, p2_id), 0)
        p2_wins = self.h2h_wins.get((p2_id, p1_id), 0)
        return p1_wins, p1_wins + p2_wins

    def features(self, p1_id: str, p2_id: str, surface: str, reference_day: int, p1_rank: int, p2_rank: int) -> np.ndarray:
        h2h_p1_wins, h2h_total = self.head_to_head(p1_id, p2_id)
        return build_matchup_features(
            self.profile(p1_id, surface, reference_day),
            self.profile(p2_id, surface, reference_day),
            p1_rank, p2_rank, h2h_p1_wins, h2h_total,
            elo_overall_diff=self.elo.rating(p1_id) - self.elo.rating(p2_id),
            elo_surface_diff=self.elo.rating(p1_id, surface) - self.elo.rating(p2_id, surface),
            elo_win_prob=self.elo.win_probability(p1_id, p2_id, surface),
            p1_fitness=self.fitness(p1_id, reference_day),
            p2_fitness=self.fitness(p2_id, reference_day),
        )

    def fitness(self, player_id: str, reference_day: int) -> dict:
        player = self.players.get(player_id)
        if player is None:
            return fitness_profile([], reference_day)
        return fitness_profile(list(player.match_days), reference_day)

    def record(self, match, day: int) -> None:
        """Add a finished match (a row from data.load_matches) to both players' histories."""
        w, l = match.winner_id, match.loser_id
        if getattr(match, "walkover", False):
            # Never played: only note that the loser withdrew.
            self._player(l, match, "loser").last_withdrawal_day = day
            return
        margin = int(match.winner_games - match.loser_games)

        self._history(w, match.surface).append(MatchRecord(
            day=day, won=True, margin=margin,
            ace_rate=safe_ratio(match.w_ace, match.w_svpt),
            df_rate=safe_ratio(match.w_df, match.w_svpt),
            first_in=safe_ratio(match.w_1stIn, match.w_svpt),
        ))
        self._history(l, match.surface).append(MatchRecord(
            day=day, won=False, margin=-margin,
            ace_rate=safe_ratio(match.l_ace, match.l_svpt),
            df_rate=safe_ratio(match.l_df, match.l_svpt),
            first_in=safe_ratio(match.l_1stIn, match.l_svpt),
        ))
        self.h2h_wins[(w, l)] = self.h2h_wins.get((w, l), 0) + 1
        self.elo.update(w, l, match.surface)

        result = Result(
            day=day, tournament=str(match.tourney_name), round=str(match.round), surface=match.surface,
            winner_id=w, winner_name=str(match.winner_name), loser_id=l, loser_name=str(match.loser_name),
            score=str(match.score),
        )
        # Challenger and qualifying matches feed ratings and form above, but the displayed
        # records, recent results and head-to-head history are tour-level only.
        tour = bool(getattr(match, "tour", True))
        if tour:
            self.meetings.setdefault(tuple(sorted((w, l))), []).append(result)

        for side, pid, won in (("winner", w, True), ("loser", l, False)):
            player = self._player(pid, match, side)
            player.match_days.append(day)
            if not won and getattr(match, "retired", False):
                player.last_withdrawal_day = day
            player.rank = rank_or_default(getattr(match, f"{side}_rank"))
            raw_rank = pd.to_numeric(getattr(match, f"{side}_rank"), errors="coerce")
            self._snapshot(player, match.date, None if pd.isna(raw_rank) else int(raw_rank))
            player.last_day = day
            if tour:
                player.last_tour_day = day
            player.country = _text(getattr(match, f"{side}_ioc", "")) or player.country
            player.hand = _text(getattr(match, f"{side}_hand", "")) or player.hand
            height = pd.to_numeric(getattr(match, f"{side}_ht", None), errors="coerce")
            if not pd.isna(height):
                player.height_cm = int(height)
            age = pd.to_numeric(getattr(match, f"{side}_age", None), errors="coerce")
            if not pd.isna(age):
                player.birth_day = int(day - float(age) * 365.25)
            if not tour:
                continue
            record = player.surface_record.setdefault(match.surface, [0, 0])
            record[0 if won else 1] += 1
            season = player.seasons.setdefault(match.date.year, {}).setdefault(match.surface, [0, 0])
            season[0 if won else 1] += 1
            player.recent.append(result)
            if won and match.round == "F" and _is_title_event(match):
                player.titles += 1
        self.last_day = max(self.last_day, day)

    def meetings_between(self, p1_id: str, p2_id: str) -> list[Result]:
        """Every earlier meeting, most recent first."""
        return list(reversed(self.meetings.get(tuple(sorted((p1_id, p2_id))), [])))

    def _snapshot(self, player: Player, date, rank: int | None) -> None:
        """Record the player's ratings and ranking as of this match, keeping the latest per month."""
        month = date.year * 100 + date.month
        surfaces = [
            round(self.elo.rating(player.id, s)) if self.elo.matches.get((player.id, s)) else None
            for s in ("Hard", "Clay", "Grass")
        ]
        point = [month, round(self.elo.rating(player.id)), *surfaces, rank]
        if player.monthly and player.monthly[-1][0] == month:
            player.monthly[-1] = point
        else:
            player.monthly.append(point)

    def _player(self, player_id: str, match, side: str) -> Player:
        return self.players.setdefault(player_id, Player(id=player_id, name=str(getattr(match, f"{side}_name"))))

    def _history(self, player_id: str, surface: str) -> deque:
        return self.records.setdefault((player_id, surface), deque(maxlen=MAX_HISTORY))

    def trimmed(self, active_since_day: int) -> "HistoryStore":
        """A smaller copy with only players active on tour since the given day, for serving."""
        keep = {pid for pid, p in self.players.items() if p.last_tour_day >= active_since_day}
        store = HistoryStore(last_day=self.last_day)
        store.elo.ratings = {k: v for k, v in self.elo.ratings.items() if k[0] in keep}
        store.elo.matches = {k: v for k, v in self.elo.matches.items() if k[0] in keep}
        store.records.update({k: v for k, v in self.records.items() if k[0] in keep})
        store.h2h_wins.update({k: v for k, v in self.h2h_wins.items() if k[0] in keep and k[1] in keep})
        store.meetings.update({k: v for k, v in self.meetings.items() if k[0] in keep and k[1] in keep})
        store.players = {pid: self.players[pid] for pid in keep}
        return store


def _is_title_event(match) -> bool:
    """Official tour titles only: not Davis Cup, and not the NextGen Finals exhibition (filed as a regular event)."""
    name = str(getattr(match, "tourney_name", "")).lower().replace(" ", "")
    return getattr(match, "tourney_level", "") in TITLE_LEVELS and "nextgen" not in name


def _text(value) -> str:
    return "" if pd.isna(value) else str(value).strip()


def to_day(timestamp) -> int:
    """Days since 1970-01-01."""
    return int(np.datetime64(timestamp, "D").astype(int))
