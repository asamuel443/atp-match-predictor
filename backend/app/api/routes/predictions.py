import asyncio
from datetime import date, timedelta

from fastapi import APIRouter, HTTPException

from app.ml.data import SURFACES
from app.ml.features.history import HistoryStore, Player, Result
from app.data.news import player_news
from app.ml.explain import MatchContext, explain
from app.ml.models.registry import get_registry, get_store
from app.schemas.prediction import (
    MatchResult,
    ModelPrediction,
    PlayerProfile,
    PlayerSummary,
    PredictionRequest,
    PredictionResponse,
    SurfaceForm,
    SurfaceRecord,
)

router = APIRouter(prefix="/predictions", tags=["predictions"])


def day_to_iso(day: int) -> str:
    return (date(1970, 1, 1) + timedelta(days=day)).isoformat()


def player_summary(p: Player) -> PlayerSummary:
    return PlayerSummary(id=p.id, name=p.name, rank=p.rank, last_match=day_to_iso(p.last_day))


def match_result(r: Result) -> MatchResult:
    return MatchResult(
        date=day_to_iso(r.day), tournament=r.tournament, round=r.round, surface=r.surface,
        winner_id=r.winner_id, winner_name=r.winner_name, loser_name=r.loser_name, score=r.score,
    )


HANDS = {"R": "Right", "L": "Left"}


def player_profile(p: Player, as_of_day: int) -> PlayerProfile:
    age = p.age_on(as_of_day)
    return PlayerProfile(
        **player_summary(p).model_dump(),
        country=p.country,
        hand=HANDS.get(p.hand, ""),
        height_cm=p.height_cm,
        age=round(age, 1) if age is not None else None,
        titles=p.titles,
        days_since_match=(as_of_day - p.match_days[-1]) if p.match_days else None,
        last_withdrawal=day_to_iso(p.last_withdrawal_day) if p.last_withdrawal_day is not None else None,
        surface_records={s: SurfaceRecord(wins=w, losses=l) for s, (w, l) in p.surface_record.items()},
        recent=[match_result(r) for r in reversed(p.recent)],
    )


def require_store() -> HistoryStore:
    store = get_store()
    if store is None:
        raise HTTPException(503, "Models aren't trained yet. Run: python -m app.ml.training.train")
    return store


def surface_form(store: HistoryStore, player_id: str, surface: str) -> SurfaceForm:
    p = store.profile(player_id, surface, store.last_day)
    return SurfaceForm(
        matches=p["match_count"],
        weighted_win_rate=round(p["weighted_win_rate"], 4),
        kde_win_prob=round(p["kde_win_prob"], 4),
        ace_rate=round(p["ace_rate"], 4),
        first_serve_pct=round(p["first_serve_pct"], 4),
        elo=round(store.elo.rating(player_id)),
        surface_elo=round(store.elo.blended(player_id, surface)),
    )


@router.post("/", response_model=PredictionResponse)
async def predict_match(req: PredictionRequest):
    store = require_store()
    surface = req.surface.strip().title()
    if surface not in SURFACES:
        raise HTTPException(400, f"Surface must be one of: {', '.join(SURFACES)}")
    if req.player1_id == req.player2_id:
        raise HTTPException(400, "Pick two different players")

    players = []
    for pid in (req.player1_id, req.player2_id):
        if pid not in store.players:
            raise HTTPException(404, f"Unknown player id {pid}")
        players.append(store.players[pid])
    p1, p2 = players

    selected = {k: m for k, m in get_registry().items() if req.model_ids is None or k in req.model_ids}
    if not selected:
        raise HTTPException(400, "No valid model ids provided")

    # Features as of the last match in the data, using each player's latest ranking.
    features = store.features(p1.id, p2.id, surface, store.last_day, p1.rank, p2.rank)
    p1_form, p2_form = surface_form(store, p1.id, surface), surface_form(store, p2.id, surface)
    p1_wins, total = store.head_to_head(p1.id, p2.id)
    f1, f2 = store.fitness(p1.id, store.last_day), store.fitness(p2.id, store.last_day)
    context = MatchContext(
        surface=surface,
        names=(p1.name, p2.name),
        ranks=(p1.rank, p2.rank),
        surface_elo=(p1_form.surface_elo, p2_form.surface_elo),
        win_rate=(p1_form.weighted_win_rate, p2_form.weighted_win_rate),
        surface_matches=(p1_form.matches, p2_form.matches),
        ace_rate=(p1_form.ace_rate, p2_form.ace_rate),
        h2h=(p1_wins, total - p1_wins),
        days_since_match=(f1["days_since_match"], f2["days_since_match"]),
        matches_last_14d=(f1["matches_last_14d"], f2["matches_last_14d"]),
    )

    predictions = []
    for model_id, model in selected.items():
        result = model.predict(features)
        predictions.append(ModelPrediction(
            model_id=model_id,
            model_name=model.name,
            p1_win_probability=result["p1_win_probability"],
            p2_win_probability=result["p2_win_probability"],
            trained=getattr(model, "is_trained", True),
            explanation=explain(model.contributions(features), result["p1_win_probability"], context),
        ))

    p1_news, p2_news = await asyncio.gather(player_news(p1.name), player_news(p2.name))
    meetings = store.meetings_between(p1.id, p2.id)  # tour-level only
    p1_tour_wins = sum(m.winner_id == p1.id for m in meetings)

    return PredictionResponse(
        player1=player_profile(p1, store.last_day),
        player2=player_profile(p2, store.last_day),
        surface=surface,
        as_of=day_to_iso(store.last_day),
        head_to_head=(p1_tour_wins, len(meetings) - p1_tour_wins),
        head_to_head_all_levels=(p1_wins, total - p1_wins),
        meetings=[match_result(r) for r in meetings],
        p1_form=p1_form,
        p2_form=p2_form,
        p1_news=p1_news,
        p2_news=p2_news,
        predictions=predictions,
    )
