import axios from "axios";

// Same-origin "/api" in development (proxied by Vite); set VITE_API_URL for a separately hosted backend.
export const api = axios.create({ baseURL: `${import.meta.env.VITE_API_URL ?? ""}/api` });

export type Surface = "Hard" | "Clay" | "Grass";

export interface Player {
  id: string;
  name: string;
  rank: number;
  last_match: string;
}

export interface TestMetrics {
  accuracy: number;
  log_loss: number;
  brier: number;
}

export interface ModelInfo {
  id: string;
  name: string;
  description: string;
  trained: boolean;
  test: TestMetrics | null;
}

export interface Scores {
  data_through: string;
  latest_event: string;
  train_seasons: string;
  test_seasons: string;
  n_train: number;
  n_test: number;
  baseline_rank_accuracy: number;
  models: Record<string, TestMetrics>;
}

export interface Factor {
  factor: string;
  label: string;
  detail: string;
  favors: 1 | 2;
  strength: "strong" | "moderate" | "slight";
  impact: number;
}

export interface ModelPrediction {
  model_id: string;
  model_name: string;
  p1_win_probability: number;
  p2_win_probability: number;
  trained: boolean;
  explanation: { summary: string; factors: Factor[] };
}

export interface SurfaceForm {
  matches: number;
  weighted_win_rate: number;
  kde_win_prob: number;
  ace_rate: number;
  first_serve_pct: number;
  elo: number;
  surface_elo: number;
}

export interface Headline {
  title: string;
  source: string;
  link: string;
  published: string;
  sentiment: number;
  injury: boolean;
}

export interface PlayerNews {
  headlines: Headline[];
  sentiment: number | null;
  injury_alert: boolean;
}

export interface MatchResult {
  date: string;
  tournament: string;
  round: string;
  surface: Surface;
  winner_id: string;
  winner_name: string;
  loser_name: string;
  score: string;
}

export interface PlayerProfile extends Player {
  country: string;
  hand: string;
  height_cm: number | null;
  age: number | null;
  titles: number;
  days_since_match: number | null;
  last_withdrawal: string | null;
  surface_records: Partial<Record<Surface, { wins: number; losses: number }>>;
  recent: MatchResult[];
}

export interface PredictionResponse {
  player1: PlayerProfile;
  player2: PlayerProfile;
  surface: Surface;
  as_of: string;
  head_to_head: [number, number];
  head_to_head_all_levels: [number, number];
  meetings: MatchResult[];
  p1_form: SurfaceForm;
  p2_form: SurfaceForm;
  p1_news: PlayerNews | null;
  p2_news: PlayerNews | null;
  predictions: ModelPrediction[];
}

export async function searchPlayers(q: string): Promise<Player[]> {
  const { data } = await api.get("/players/", { params: { q, limit: 8 } });
  return data;
}

export async function fetchModels(): Promise<ModelInfo[]> {
  const { data } = await api.get("/models/");
  return data.models;
}

export async function fetchScores(): Promise<Scores> {
  const { data } = await api.get("/models/scores");
  return data;
}

export async function predict(payload: {
  player1_id: string;
  player2_id: string;
  surface: Surface;
  model_ids?: string[];
}): Promise<PredictionResponse> {
  const { data } = await api.post("/predictions/", payload);
  return data;
}

/** The API's error detail when there is one, otherwise the generic message. */
export function errorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) return error.response?.data?.detail ?? error.message;
  return error instanceof Error ? error.message : "Something went wrong";
}

export interface HistoryPoint {
  month: string;
  elo: number;
  elo_hard: number | null;
  elo_clay: number | null;
  elo_grass: number | null;
  rank: number | null;
}

export interface SeasonRecord {
  year: number;
  wins: number;
  losses: number;
  by_surface: Partial<Record<Surface, { wins: number; losses: number }>>;
}

export interface PlayerHistory {
  player: Player;
  monthly: HistoryPoint[];
  seasons: SeasonRecord[];
}

export async function fetchPlayerHistory(playerId: string): Promise<PlayerHistory> {
  const { data } = await api.get(`/players/${playerId}/history`);
  return data;
}
