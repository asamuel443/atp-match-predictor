"""
Turns a model's per-feature contributions into a short, readable explanation.

Every model reports how much each feature pushed its prediction toward player 1, in log-odds
(positive = toward player 1). Related features are grouped into factors a tennis fan would
recognize, and each factor is described with the actual numbers behind it.
"""

from dataclasses import dataclass

import numpy as np

from app.ml.features.engineering import FEATURE_NAMES

# Factor -> the features it groups. Labels may use {surface}.
FACTORS: dict[str, tuple[str, list[str]]] = {
    "elo": ("Elo rating", ["elo_diff", "surface_elo_diff", "elo_prob_centered"]),
    "form": ("{surface} form", ["kde_win_prob_diff", "weighted_wr_diff", "p1_kde_abs", "p2_kde_abs"]),
    "ranking": ("ATP ranking", ["rank_diff"]),
    "h2h": ("Head-to-head", ["h2h_rate_centered"]),
    "serve": ("Serve", ["ace_rate_diff", "df_rate_diff", "first_serve_diff"]),
    "experience": ("{surface} experience", ["p1_match_count", "p2_match_count"]),
    "fitness": ("Match fitness", ["layoff_diff", "workload_diff"]),
}
_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}

STRONG, MODERATE, NEGLIGIBLE = 0.35, 0.12, 0.03  # in log-odds


@dataclass
class MatchContext:
    """The numbers quoted in explanations, for player 1 and player 2."""
    surface: str
    names: tuple[str, str]
    ranks: tuple[int, int]
    surface_elo: tuple[float, float]
    win_rate: tuple[float, float]  # recency-weighted, on this surface
    surface_matches: tuple[int, int]
    ace_rate: tuple[float, float]
    h2h: tuple[int, int]  # all levels
    days_since_match: tuple[int, int]
    matches_last_14d: tuple[int, int]


def _rank(rank: int) -> str:
    return "unranked" if rank >= 500 else f"#{rank}"


def _pct(x: float) -> str:
    return f"{round(x * 100)}%"


def _detail(factor: str, c: MatchContext) -> str:
    a, b = c.names
    surface = c.surface.lower()
    if factor == "elo":
        return f"{surface}-adjusted {c.surface_elo[0]:.0f} vs {c.surface_elo[1]:.0f}"
    if factor == "form":
        return f"recent {surface} win rate {_pct(c.win_rate[0])} vs {_pct(c.win_rate[1])}"
    if factor == "ranking":
        return f"{_rank(c.ranks[0])} vs {_rank(c.ranks[1])}"
    if factor == "h2h":
        if sum(c.h2h) == 0:
            return "they've never met"
        leader, wins, losses = (a, *c.h2h) if c.h2h[0] >= c.h2h[1] else (b, c.h2h[1], c.h2h[0])
        return f"{leader} leads {wins}–{losses}" if wins != losses else f"level at {wins}–{losses}"
    if factor == "serve":
        return f"aces on {_pct(c.ace_rate[0])} vs {_pct(c.ace_rate[1])} of serve points"
    if factor == "experience":
        return f"{c.surface_matches[0]} vs {c.surface_matches[1]} {surface} matches"
    if factor == "fitness":
        return (f"last played {c.days_since_match[0]} vs {c.days_since_match[1]} days ago, "
                f"{c.matches_last_14d[0]} vs {c.matches_last_14d[1]} matches in the last 2 weeks")
    raise ValueError(factor)


def _strength(impact: float) -> str:
    size = abs(impact)
    return "strong" if size >= STRONG else "moderate" if size >= MODERATE else "slight"


def explain(contributions: np.ndarray, p1_prob: float, ctx: MatchContext) -> dict:
    """
    contributions: per-feature push toward player 1 in log-odds, aligned with FEATURE_NAMES.
    Returns {"summary": str, "factors": [...]}, factors sorted by size of impact.
    """
    factors = []
    for key, (label, features) in FACTORS.items():
        impact = float(sum(contributions[_INDEX[f]] for f in features))
        if abs(impact) < NEGLIGIBLE:
            continue
        factors.append({
            "factor": key,
            "label": label.format(surface=ctx.surface),
            "detail": _detail(key, ctx),
            "favors": 1 if impact > 0 else 2,
            "strength": _strength(impact),
            "impact": round(impact, 3),
        })
    factors.sort(key=lambda f: -abs(f["impact"]))
    return {"summary": _summary(factors, p1_prob, ctx), "factors": factors}


def _summary(factors: list[dict], p1_prob: float, ctx: MatchContext) -> str:
    fav = 1 if p1_prob >= 0.5 else 2
    fav_name = ctx.names[fav - 1]
    fav_prob = p1_prob if fav == 1 else 1 - p1_prob

    if abs(p1_prob - 0.5) < 0.03:
        opening = f"Too close to call ({_pct(fav_prob)} for {fav_name})."
    else:
        opening = f"Favors {fav_name} at {_pct(fav_prob)}."

    toward = [f for f in factors if f["favors"] == fav]
    against = [f for f in factors if f["favors"] != fav]
    parts = [opening]
    if toward:
        main = toward[0]
        parts.append(f"Biggest reason: {main['label']} ({main['detail']}).")
        if len(toward) > 1:
            parts.append(f"{toward[1]['label']} also helps ({toward[1]['detail']}).")
    if against:
        other = ctx.names[2 - fav]
        parts.append(f"Working for {other}: {against[0]['label']} ({against[0]['detail']}).")
    return " ".join(parts)
