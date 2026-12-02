"""
Running record of every player's past matches, updated one match at a time in date order.
Training reads features from it *before* recording each match, so a match never sees itself
or anything after it. The final state is saved and reused to serve live predictions.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from app.ml.data import rank_or_default, safe_ratio
from app.ml.features.engineering import MatchRecord, build_matchup_features, surface_profile

MAX_HISTORY = 120  # per player and surface; older matches have negligible recency weight


@dataclass
class Player:
    id: str
    name: str
    rank: int = 500
    last_day: int = 0


@dataclass
class HistoryStore:
    # Plain dicts rather than defaultdicts so the store can be pickled for serving.
    records: dict[tuple[str, str], deque] = field(default_factory=dict)
    h2h_wins: dict[tuple[str, str], int] = field(default_factory=dict)
    players: dict = field(default_factory=dict)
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
        )

    def record(self, match, day: int) -> None:
        """Add a finished match (a row from data.load_matches) to both players' histories."""
        w, l = match.winner_id, match.loser_id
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

        for pid, name, rank in ((w, match.winner_name, match.winner_rank), (l, match.loser_name, match.loser_rank)):
            player = self.players.setdefault(pid, Player(id=pid, name=str(name)))
            player.rank = rank_or_default(rank)
            player.last_day = day
        self.last_day = max(self.last_day, day)

    def _history(self, player_id: str, surface: str) -> deque:
        return self.records.setdefault((player_id, surface), deque(maxlen=MAX_HISTORY))

    def trimmed(self, active_since_day: int) -> "HistoryStore":
        """A smaller copy with only players active since the given day, for serving."""
        keep = {pid for pid, p in self.players.items() if p.last_day >= active_since_day}
        store = HistoryStore(last_day=self.last_day)
        store.records.update({k: v for k, v in self.records.items() if k[0] in keep})
        store.h2h_wins.update({k: v for k, v in self.h2h_wins.items() if k[0] in keep and k[1] in keep})
        store.players = {pid: self.players[pid] for pid in keep}
        return store


def to_day(timestamp) -> int:
    """Days since 1970-01-01."""
    return int(np.datetime64(timestamp, "D").astype(int))
