import type { ModelPrediction, TestMetrics } from "../../lib/api";

interface Props {
  prediction: ModelPrediction;
  player1Name: string;
  player2Name: string;
  test?: TestMetrics | null;
}

export default function PredictionCard({ prediction, player1Name, player2Name, test }: Props) {
  const p1Pct = Math.round(prediction.p1_win_probability * 100);
  const p2Pct = 100 - p1Pct;
  const favorite = p1Pct >= p2Pct ? player1Name : player2Name;

  return (
    <div className="rounded-xl border border-gray-700 bg-gray-800 p-5">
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

      <p className="text-sm text-gray-400">
        Favors <span className="font-medium text-white">{favorite}</span>
      </p>

      {test && (
        <div className="mt-3 flex gap-4 border-t border-gray-700 pt-3 text-xs text-gray-500">
          <span>Test accuracy <span className="text-gray-300">{(test.accuracy * 100).toFixed(1)}%</span></span>
          <span>Log loss <span className="text-gray-300">{test.log_loss.toFixed(3)}</span></span>
        </div>
      )}
    </div>
  );
}
