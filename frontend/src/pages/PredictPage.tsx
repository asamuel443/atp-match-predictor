import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useMutation, useQuery } from "@tanstack/react-query";
import { errorMessage, fetchModels, fetchScores, predict } from "../lib/api";
import type { ModelInfo, Player, Surface } from "../lib/api";
import PlayerPicker from "../components/players/PlayerPicker";
import PlayerComparison from "../components/players/PlayerComparison";
import HeadToHead from "../components/players/HeadToHead";
import PredictionCard from "../components/predictions/PredictionCard";
import MatchupStats from "../components/predictions/MatchupStats";
import SentimentMeter from "../components/predictions/SentimentMeter";
import SurfaceBadge from "../components/common/SurfaceBadge";
import ModelScoreChart from "../components/models/ModelScoreChart";

const SURFACES: Surface[] = ["Hard", "Clay", "Grass"];
const SURFACE_ACTIVE: Record<Surface, string> = {
  Hard: "bg-blue-600 text-white",
  Clay: "bg-amber-700 text-white",
  Grass: "bg-green-600 text-white",
};

export default function PredictPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [player1, setPlayer1] = useState<Player | null>(null);
  const [player2, setPlayer2] = useState<Player | null>(null);
  const [surface, setSurface] = useState<Surface>(() => {
    const s = searchParams.get("surface");
    return SURFACES.includes(s as Surface) ? (s as Surface) : "Hard";
  });
  const [selectedModels, setSelectedModels] = useState<Set<string>>(new Set());

  const { data: models } = useQuery({ queryKey: ["models"], queryFn: fetchModels });
  const { data: scores } = useQuery({ queryKey: ["scores"], queryFn: fetchScores });
  const mutation = useMutation({
    mutationFn: predict,
    onSuccess: (data) => {
      setPlayer1(data.player1);
      setPlayer2(data.player2);
      // Shareable link to this matchup.
      setSearchParams({ p1: data.player1.id, p2: data.player2.id, surface: data.surface }, { replace: true });
    },
  });

  // Run the matchup in the URL on first load, e.g. ?p1=206173&p2=207989&surface=Clay
  useEffect(() => {
    const p1 = searchParams.get("p1");
    const p2 = searchParams.get("p2");
    if (p1 && p2) mutation.mutate({ player1_id: p1, player2_id: p2, surface });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const result = mutation.data;
  const testById = Object.fromEntries((models ?? []).map((m) => [m.id, m.test]));

  const toggleModel = (id: string) => {
    setSelectedModels((prev) => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!player1 || !player2) return;
    mutation.mutate({
      player1_id: player1.id,
      player2_id: player2.id,
      surface,
      model_ids: selectedModels.size > 0 ? [...selectedModels] : undefined,
    });
  };

  const samePlayer = player1 && player2 && player1.id === player2.id;

  return (
    <div className="mx-auto max-w-5xl space-y-8 px-4 py-8">
      <header>
        <h1 className="text-3xl font-bold text-white">ATP Match Predictor</h1>
        <p className="mt-2 text-gray-400">
          Pick two players and a surface to compare their records, form and head-to-head, and see who four models
          expect to win{scores && <>. Uses ATP match data through {scores.data_through}</>}.
        </p>
      </header>

      <form onSubmit={handleSubmit} className="space-y-5 rounded-xl border border-gray-700 bg-gray-800 p-6">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <PlayerPicker label="Player 1" value={player1} onChange={setPlayer1} accent="blue" />
          <PlayerPicker label="Player 2" value={player2} onChange={setPlayer2} accent="rose" />
        </div>

        <fieldset className="space-y-1">
          <legend className="text-sm text-gray-400">Surface</legend>
          <div className="flex gap-2">
            {SURFACES.map((s) => (
              <button
                key={s}
                type="button"
                aria-pressed={surface === s}
                onClick={() => setSurface(s)}
                className={`rounded-lg px-4 py-1.5 text-sm font-medium transition-all ${
                  surface === s ? SURFACE_ACTIVE[s] : "bg-gray-700 text-gray-300 hover:bg-gray-600"
                }`}
              >
                {s}
              </button>
            ))}
          </div>
        </fieldset>

        {models && (
          <fieldset className="space-y-2">
            <legend className="text-sm text-gray-400">
              Models <span className="text-gray-600">(none selected = all)</span>
            </legend>
            <div className="flex flex-wrap gap-2">
              {models.map((m: ModelInfo) => (
                <button
                  key={m.id}
                  type="button"
                  title={m.description}
                  aria-pressed={selectedModels.has(m.id)}
                  onClick={() => toggleModel(m.id)}
                  className={`rounded-lg border px-3 py-1 text-sm transition-all ${
                    selectedModels.has(m.id)
                      ? "border-indigo-400 bg-indigo-600 text-white"
                      : "border-gray-600 bg-gray-700 text-gray-300 hover:border-gray-400"
                  }`}
                >
                  {m.name}
                </button>
              ))}
            </div>
          </fieldset>
        )}

        <button
          type="submit"
          disabled={!player1 || !player2 || !!samePlayer || mutation.isPending}
          className="w-full rounded-lg bg-blue-600 py-2.5 font-semibold text-white transition-all hover:bg-blue-500 disabled:cursor-not-allowed disabled:bg-gray-700 disabled:text-gray-400"
        >
          {mutation.isPending ? "Predicting…" : samePlayer ? "Pick two different players" : "Run prediction"}
        </button>

        {mutation.isError && <p className="text-sm text-red-400">{errorMessage(mutation.error)}</p>}
      </form>

      {result && (
        <section className="space-y-6" aria-live="polite">
          <div className="flex flex-wrap items-center gap-3">
            <h2 className="text-xl font-bold text-white">
              {result.player1.name} vs {result.player2.name}
            </h2>
            <SurfaceBadge surface={result.surface} />
          </div>

          <PlayerComparison player1={result.player1} player2={result.player2} surface={result.surface} />

          <h3 className="pt-2 text-lg font-semibold text-white">Who wins on {result.surface.toLowerCase()}?</h3>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {result.predictions.map((pred) => (
              <PredictionCard
                key={pred.model_id}
                prediction={pred}
                player1Name={result.player1.name}
                player2Name={result.player2.name}
                test={testById[pred.model_id]}
              />
            ))}
          </div>

          <HeadToHead result={result} />
          <MatchupStats result={result} />

          {result.p1_sentiment !== null && result.p2_sentiment !== null && (
            <div className="space-y-3 rounded-xl border border-gray-700 bg-gray-800 p-4">
              <h3 className="text-sm font-semibold uppercase tracking-wide text-gray-400">
                News sentiment <span className="font-normal normal-case text-gray-500">(last 30 days, context only)</span>
              </h3>
              <SentimentMeter name={result.player1.name} score={result.p1_sentiment} />
              <SentimentMeter name={result.player2.name} score={result.p2_sentiment} />
            </div>
          )}
        </section>
      )}

      {scores?.models && models && (
        <section className="rounded-xl border border-gray-700 bg-gray-800 p-6">
          <ModelScoreChart scores={scores} models={models} />
        </section>
      )}
    </div>
  );
}
