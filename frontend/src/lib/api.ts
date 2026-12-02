import axios from "axios";

export const api = axios.create({ baseURL: "/api" });

export interface ModelInfo {
  id: string;
  name: string;
  description: string;
  trained: boolean;
}

export interface ModelScores {
  [modelId: string]: {
    brier: number;
    log_loss: number;
    cv_log_loss_mean: number;
  };
}

export interface ModelPrediction {
  model_id: string;
  model_name: string;
  p1_win_probability: number;
  p2_win_probability: number;
  trained: boolean;
}

export interface PredictionResponse {
  player1_name: string;
  player2_name: string;
  surface: string;
  p1_sentiment: number;
  p2_sentiment: number;
  predictions: ModelPrediction[];
}

export async function fetchModels(): Promise<ModelInfo[]> {
  const { data } = await api.get("/models/");
  return data.models;
}

export async function fetchModelScores(): Promise<ModelScores> {
  const { data } = await api.get("/models/scores");
  return data;
}

export async function fetchUpcomingMatches(tournamentId?: string) {
  const params = tournamentId ? { tournament_id: tournamentId } : {};
  const { data } = await api.get("/matches/upcoming", { params });
  return data.matches as Record<string, unknown>[];
}

export async function predict(payload: {
  player1_id: string;
  player2_id: string;
  player1_name: string;
  player2_name: string;
  surface: string;
  model_ids?: string[];
}): Promise<PredictionResponse> {
  const { data } = await api.post("/predictions/", payload);
  return data;
}
