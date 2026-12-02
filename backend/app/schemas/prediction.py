from pydantic import BaseModel, ConfigDict


class PlayerSummary(BaseModel):
    id: str
    name: str
    rank: int
    last_match: str  # YYYY-MM-DD


class SurfaceRecord(BaseModel):
    wins: int
    losses: int


class MatchResult(BaseModel):
    date: str
    tournament: str
    round: str
    surface: str
    winner_id: str
    winner_name: str
    loser_name: str
    score: str


class PlayerProfile(PlayerSummary):
    country: str
    hand: str  # "Right", "Left" or ""
    height_cm: int | None
    age: float | None  # as of the last match in the data
    titles: int  # tour-level titles since 2000
    surface_records: dict[str, SurfaceRecord]  # since 2000
    recent: list[MatchResult]  # most recent first


class PredictionRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    player1_id: str
    player2_id: str
    surface: str
    model_ids: list[str] | None = None


class ModelPrediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    model_name: str
    p1_win_probability: float
    p2_win_probability: float
    trained: bool


class SurfaceForm(BaseModel):
    """What the models see for one player on the chosen surface."""
    matches: int
    weighted_win_rate: float
    kde_win_prob: float
    ace_rate: float
    first_serve_pct: float
    elo: float           # overall Elo rating
    surface_elo: float   # blended toward the surface rating with surface experience


class Headline(BaseModel):
    title: str
    source: str
    link: str
    published: str
    sentiment: float  # VADER compound score in [-1, 1]
    injury: bool


class PlayerNews(BaseModel):
    headlines: list[Headline]
    sentiment: float | None  # average over headlines
    injury_alert: bool


class PredictionResponse(BaseModel):
    player1: PlayerProfile
    player2: PlayerProfile
    surface: str
    as_of: str  # predictions use match history up to this date
    head_to_head: tuple[int, int]  # tour-level (player 1 wins, player 2 wins)
    head_to_head_all_levels: tuple[int, int]  # including Challenger and qualifying; this is what the models use
    meetings: list[MatchResult]  # most recent first
    p1_form: SurfaceForm
    p2_form: SurfaceForm
    # Recent headlines for context only; not a model input. None if news is unavailable.
    p1_news: PlayerNews | None = None
    p2_news: PlayerNews | None = None
    predictions: list[ModelPrediction]
