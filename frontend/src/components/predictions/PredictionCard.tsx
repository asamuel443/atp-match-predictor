import type { ModelPrediction } from "../../lib/api";

interface Props {
  prediction: ModelPrediction;
  player1Name: string;
  player2Name: string;
  scores?: { brier: number; log_loss: number };
}

export default function PredictionCard({ prediction, player1Name, player2Name, scores }: Props) {
  const p1Pct = Math.round(prediction.p1_win_probability * 100);
  const p2Pct = 100 - p1Pct;

  return (
    <div className="bg-gray-800 rounded-xl p-5 border border-gray-700">
      <div className="flex items-center justify-between mb-3">
        <h3 className="font-semibold text-white">{prediction.model_name}</h3>
        {!prediction.trained && (
          <span className="text-xs text-yellow-400 border border-yellow-700 px-2 py-0.5 rounded">
            untrained
          </span>
        )}
      </div>

      {/* Win probability bar */}
      <div className="flex rounded-full overflow-hidden h-7 mb-3">
        <div
          className="bg-blue-500 flex items-center justify-center text-xs font-bold text-white transition-all"
          style={{ width: `${p1Pct}%` }}
        >
          {p1Pct}%
        </div>
        <div
          className="bg-rose-500 flex items-center justify-center text-xs font-bold text-white transition-all"
          style={{ width: `${p2Pct}%` }}
        >
          {p2Pct}%
        </div>
      </div>

      <div className="flex justify-between text-sm text-gray-400">
        <span className="text-blue-300 font-medium">{player1Name}</span>
        <span className="text-rose-300 font-medium">{player2Name}</span>
      </div>

      {scores && (
        <div className="mt-3 pt-3 border-t border-gray-700 flex gap-4 text-xs text-gray-500">
          <span>Brier: <span className="text-gray-300">{scores.brier.toFixed(4)}</span></span>
          <span>LogLoss: <span className="text-gray-300">{scores.log_loss.toFixed(4)}</span></span>
        </div>
      )}
    </div>
  );
}
