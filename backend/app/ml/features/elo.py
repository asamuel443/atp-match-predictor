"""
Elo ratings, overall and per surface (adapted from the tennis_agent project's predictor).

The K-factor shrinks as a player plays more matches (FiveThirtyEight's tennis Elo formula),
so a newcomer's rating converges quickly while an established player's moves slowly.
The surface rating is blended in as the player builds a record on that surface.
"""

from dataclasses import dataclass, field

BASE_RATING = 1500.0
OVERALL = "All"

# K = K_SCALE / (matches + K_OFFSET) ** K_SHAPE, FiveThirtyEight's tennis formula.
K_SCALE = 250.0
K_OFFSET = 5.0
K_SHAPE = 0.4

# Weight on the surface rating once a player has SURFACE_RAMP matches on that surface.
# K_SCALE and SURFACE_WEIGHT were chosen on 2019-2023 validation seasons, never the 2024-2026 test seasons.
SURFACE_WEIGHT = 0.35
SURFACE_RAMP = 10


def expected_score(rating_a: float, rating_b: float) -> float:
    """Probability that A beats B."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))


def k_factor(matches_played: int) -> float:
    return K_SCALE / (matches_played + K_OFFSET) ** K_SHAPE


@dataclass
class EloBook:
    ratings: dict[tuple[str, str], float] = field(default_factory=dict)
    matches: dict[tuple[str, str], int] = field(default_factory=dict)

    def rating(self, player_id: str, surface: str = OVERALL) -> float:
        return self.ratings.get((player_id, surface), BASE_RATING)

    def blended(self, player_id: str, surface: str) -> float:
        """Overall rating, shifted toward the surface rating as surface experience grows."""
        weight = SURFACE_WEIGHT * min(self.matches.get((player_id, surface), 0), SURFACE_RAMP) / SURFACE_RAMP
        return (1 - weight) * self.rating(player_id) + weight * self.rating(player_id, surface)

    def win_probability(self, p1_id: str, p2_id: str, surface: str) -> float:
        return expected_score(self.blended(p1_id, surface), self.blended(p2_id, surface))

    def update(self, winner_id: str, loser_id: str, surface: str) -> None:
        for key in (OVERALL, surface):
            rw, rl = self.rating(winner_id, key), self.rating(loser_id, key)
            surprise = 1.0 - expected_score(rw, rl)
            nw, nl = self.matches.get((winner_id, key), 0), self.matches.get((loser_id, key), 0)
            self.ratings[(winner_id, key)] = rw + k_factor(nw) * surprise
            self.ratings[(loser_id, key)] = rl - k_factor(nl) * surprise
            self.matches[(winner_id, key)] = nw + 1
            self.matches[(loser_id, key)] = nl + 1
