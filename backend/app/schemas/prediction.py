from pydantic import BaseModel, ConfigDict


class PredictionRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    player1_id: str
    player2_id: str
    player1_name: str
    player2_name: str
    surface: str
    model_ids: list[str] | None = None


class ModelPrediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    model_name: str
    p1_win_probability: float
    p2_win_probability: float
    trained: bool


class PredictionResponse(BaseModel):
    player1_name: str
    player2_name: str
    surface: str
    p1_sentiment: float
    p2_sentiment: float
    predictions: list[ModelPrediction]
