import type { ModelPrediction, TestMetrics } from "../../lib/api";

interface Props {
  prediction: ModelPrediction;
  player1Name: string;
  player2Name: string;
  test?: TestMetrics | null;
}

const STRENGTH_BARS = { strong: 3, moderate: 2, slight: 1 } as const;
const MAX_FACTORS = 4;

export default function PredictionCard({ prediction, player1Name, player2Name, test }: Props) {
  const p1Pct = Math.round(prediction.p1_win_probability * 100);
  const p2Pct = 100 - p1Pct;
  const { summary, factors } = prediction.explanation;

  return (
    <div className="flex flex-col rounded-xl border border-gray-700 bg-gray-800 p-5">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="font-semibold text-white">{prediction.model_name}</h3>
        {!prediction.trained && (
          <span className="rounded border border-yellow-700 px-2 py-0.5 text-xs text-yellow-400">untrained</span>
        )}
      </div>

      <div
        className="mb-3 flex h-7 overflow-hidden rounded-full"
        role="img"
        aria-label={`${player1Name} ${p1Pct}%, ${player2Name} ${p2Pct}%`}
      >
        <div className="flex items-center justify-center bg-blue-500 text-xs font-bold text-white transition-all" style={{ width: `${p1Pct}%` }}>
          {p1Pct >= 12 && `${p1Pct}%`}
        </div>
        <div className="flex items-center justify-center bg-rose-500 text-xs font-bold text-white transition-all" style={{ width: `${p2Pct}%` }}>
          {p2Pct >= 12 && `${p2Pct}%`}
        </div>
      </div>

      <p className="text-sm leading-relaxed text-gray-300">{summary}</p>

      {factors.length > 0 && (
        <ul className="mt-3 space-y-1.5" aria-label="What drove this prediction">
          {factors.slice(0, MAX_FACTORS).map((f) => {
            const toP1 = f.favors === 1;
            return (
              <li key={f.factor} className="flex items-center gap-2 text-xs">
                <span className="flex w-8 gap-0.5" title={`${f.strength} effect`} aria-label={`${f.strength} effect`}>
                  {[1, 2, 3].map((i) => (
                    <span
                      key={i}
                      className={`h-2 flex-1 rounded-sm ${
                        i <= STRENGTH_BARS[f.strength] ? (toP1 ? "bg-blue-500" : "bg-rose-500") : "bg-gray-700"
                      }`}
                    />
                  ))}
                </span>
                <span className="w-28 shrink-0 text-gray-300">{f.label}</span>
                <span className="min-w-0 flex-1 truncate text-gray-500" title={f.detail}>{f.detail}</span>
                <span className={`shrink-0 ${toP1 ? "text-blue-300" : "text-rose-300"}`}>
                  → {(toP1 ? player1Name : player2Name).split(" ").slice(-1)[0]}
                </span>
              </li>
            );
          })}
        </ul>
      )}

      {test && (
        <div className="mt-4 flex gap-4 border-t border-gray-700 pt-3 text-xs text-gray-500">
          <span>Test accuracy <span className="text-gray-300">{(test.accuracy * 100).toFixed(1)}%</span></span>
          <span>Log loss <span className="text-gray-300">{test.log_loss.toFixed(3)}</span></span>
        </div>
      )}
    </div>
  );
}
