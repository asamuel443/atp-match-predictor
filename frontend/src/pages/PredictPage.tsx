import { useState } from "react";
import { useQuery, useMutation } from "@tanstack/react-query";
import { fetchModels, fetchModelScores, predict } from "../lib/api";
import type { PredictionResponse, ModelInfo } from "../lib/api";
import PredictionCard from "../components/predictions/PredictionCard";
import SentimentMeter from "../components/predictions/SentimentMeter";
import SurfaceBadge from "../components/common/SurfaceBadge";
import ModelScoreChart from "../components/models/ModelScoreChart";

const SURFACES = ["Hard", "Clay", "Grass"];

export default function PredictPage() {
  const [form, setForm] = useState({
    player1_id: "",
    player2_id: "",
    player1_name: "",
    player2_name: "",
    surface: "Hard",
  });
  const [selectedModels, setSelectedModels] = useState<Set<string>>(new Set());
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const { data: models } = useQuery({ queryKey: ["models"], queryFn: fetchModels });
  const { data: scores } = useQuery({ queryKey: ["scores"], queryFn: fetchModelScores });

  const mutation = useMutation({
    mutationFn: predict,
    onSuccess: setResult,
  });

  const toggleModel = (id: string) => {
    setSelectedModels((prev) => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    mutation.mutate({
      ...form,
      model_ids: selectedModels.size > 0 ? [...selectedModels] : undefined,
    });
  };

  return (
    <div className="max-w-5xl mx-auto px-4 py-8 space-y-8">
      <h1 className="text-3xl font-bold text-white">ATP Match Predictor</h1>

      {/* Input form */}
      <form onSubmit={handleSubmit} className="bg-gray-800 rounded-xl p-6 space-y-5 border border-gray-700">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="space-y-1">
            <label className="text-sm text-gray-400">Player 1 Name</label>
            <input
              className="w-full bg-gray-900 border border-gray-600 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-blue-500"
              placeholder="e.g. Novak Djokovic"
              value={form.player1_name}
              onChange={(e) => setForm((f) => ({ ...f, player1_name: e.target.value }))}
              required
            />
          </div>
          <div className="space-y-1">
            <label className="text-sm text-gray-400">Player 1 ID (RapidAPI)</label>
            <input
              className="w-full bg-gray-900 border border-gray-600 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-blue-500"
              placeholder="e.g. 104925"
              value={form.player1_id}
              onChange={(e) => setForm((f) => ({ ...f, player1_id: e.target.value }))}
              required
            />
          </div>
          <div className="space-y-1">
            <label className="text-sm text-gray-400">Player 2 Name</label>
            <input
              className="w-full bg-gray-900 border border-gray-600 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-blue-500"
              placeholder="e.g. Carlos Alcaraz"
              value={form.player2_name}
              onChange={(e) => setForm((f) => ({ ...f, player2_name: e.target.value }))}
              required
            />
          </div>
          <div className="space-y-1">
            <label className="text-sm text-gray-400">Player 2 ID (RapidAPI)</label>
            <input
              className="w-full bg-gray-900 border border-gray-600 rounded-lg px-3 py-2 text-white focus:outline-none focus:border-blue-500"
              placeholder="e.g. 207989"
              value={form.player2_id}
              onChange={(e) => setForm((f) => ({ ...f, player2_id: e.target.value }))}
              required
            />
          </div>
        </div>

        {/* Surface selector */}
        <div className="space-y-1">
          <label className="text-sm text-gray-400">Surface</label>
          <div className="flex gap-2">
            {SURFACES.map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setForm((f) => ({ ...f, surface: s }))}
                className={`px-4 py-1.5 rounded-lg text-sm font-medium transition-all ${
                  form.surface === s
                    ? s === "Hard" ? "bg-blue-600 text-white"
                    : s === "Clay" ? "bg-amber-700 text-white"
                    : "bg-green-600 text-white"
                    : "bg-gray-700 text-gray-300 hover:bg-gray-600"
                }`}
              >
                {s}
              </button>
            ))}
          </div>
        </div>

        {/* Model selection */}
        {models && (
          <div className="space-y-2">
            <label className="text-sm text-gray-400">
              Models to run <span className="text-gray-600">(none = all)</span>
            </label>
            <div className="flex flex-wrap gap-2">
              {models.map((m: ModelInfo) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => toggleModel(m.id)}
                  className={`px-3 py-1 rounded-lg text-sm transition-all ${
                    selectedModels.has(m.id)
                      ? "bg-indigo-600 text-white border border-indigo-400"
                      : "bg-gray-700 text-gray-300 border border-gray-600 hover:border-gray-400"
                  }`}
                >
                  {m.name}
                  {!m.trained && <span className="ml-1 text-yellow-400">*</span>}
                </button>
              ))}
            </div>
          </div>
        )}

        <button
          type="submit"
          disabled={mutation.isPending}
          className="w-full bg-blue-600 hover:bg-blue-500 disabled:bg-gray-700 text-white font-semibold py-2.5 rounded-lg transition-all"
        >
          {mutation.isPending ? "Predicting..." : "Run Prediction"}
        </button>

        {mutation.isError && (
          <p className="text-red-400 text-sm">
            Error: {(mutation.error as Error).message}
          </p>
        )}
      </form>

      {/* Results */}
      {result && (
        <div className="space-y-6">
          <div className="flex items-center gap-3">
            <h2 className="text-xl font-bold text-white">
              {result.player1_name} vs {result.player2_name}
            </h2>
            <SurfaceBadge surface={result.surface} />
          </div>

          {/* Sentiment */}
          <div className="bg-gray-800 rounded-xl p-4 border border-gray-700 space-y-3">
            <h3 className="text-sm font-semibold text-gray-400 uppercase tracking-wide">News Sentiment</h3>
            <SentimentMeter name={result.player1_name} score={result.p1_sentiment} />
            <SentimentMeter name={result.player2_name} score={result.p2_sentiment} />
          </div>

          {/* Model predictions */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {result.predictions.map((pred) => (
              <PredictionCard
                key={pred.model_id}
                prediction={pred}
                player1Name={result.player1_name}
                player2Name={result.player2_name}
                scores={scores?.[pred.model_id]}
              />
            ))}
          </div>
        </div>
      )}

      {/* Model performance chart */}
      {scores && Object.keys(scores).length > 0 && (
        <div className="bg-gray-800 rounded-xl p-6 border border-gray-700">
          <ModelScoreChart scores={scores} />
        </div>
      )}
    </div>
  );
}
