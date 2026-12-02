import { Bar, BarChart, Cell, LabelList, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ModelInfo, Scores } from "../../lib/api";

interface Props {
  scores: Scores;
  models: ModelInfo[];
}

const signed = (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}`;

/**
 * Held-out accuracy per model, shown as the gain over "pick the higher-ranked player".
 * Plotting the gain keeps a zero baseline, so small differences aren't visually exaggerated.
 */
export default function ModelScoreChart({ scores, models }: Props) {
  const baseline = scores.baseline_rank_accuracy * 100;
  const data = models
    .filter((m) => scores.models[m.id])
    .map((m) => {
      const s = scores.models[m.id];
      return { name: m.name, gain: s.accuracy * 100 - baseline, accuracy: s.accuracy * 100, logLoss: s.log_loss };
    });

  return (
    <div>
      <h2 className="text-lg font-semibold text-white">How accurate are the models?</h2>
      <p className="mb-4 mt-1 text-sm text-gray-400">
        Trained on {scores.train_seasons}, then tested on {scores.n_test.toLocaleString()} matches from{" "}
        {scores.test_seasons} that the models never saw. Simply picking the higher-ranked player is right{" "}
        <span className="text-gray-200">{baseline.toFixed(1)}%</span> of the time; bars show each model's gain over that,
        in percentage points.
      </p>
      <ResponsiveContainer width="100%" height={240}>
        <BarChart data={data} margin={{ top: 24, right: 16, left: -16, bottom: 0 }}>
          <XAxis dataKey="name" tick={{ fill: "#9ca3af", fontSize: 12 }} axisLine={false} tickLine={false} />
          <YAxis tickFormatter={signed} tick={{ fill: "#9ca3af", fontSize: 12 }} axisLine={false} tickLine={false} />
          <ReferenceLine y={0} stroke="#6b7280" />
          <Tooltip
            cursor={{ fill: "rgba(255,255,255,0.04)" }}
            contentStyle={{ backgroundColor: "#1f2937", border: "1px solid #374151", borderRadius: 8 }}
            labelStyle={{ color: "#f9fafb" }}
            itemStyle={{ color: "#d1d5db" }}
            formatter={(_v, _n, item) => [
              `${item.payload.accuracy.toFixed(1)}% accuracy, log loss ${item.payload.logLoss.toFixed(3)}`,
              "Test set",
            ]}
          />
          <Bar dataKey="gain" radius={[4, 4, 4, 4]} maxBarSize={64} isAnimationActive={false}>
            {data.map((d) => (
              <Cell key={d.name} fill={d.gain >= 0 ? "#3b82f6" : "#6b7280"} />
            ))}
            <LabelList dataKey="gain" position="top" formatter={(v: number) => `${signed(v)} pts`} fill="#d1d5db" fontSize={12} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
