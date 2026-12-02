import { BarChart, Bar, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, Cell } from "recharts";
import type { ModelScores } from "../../lib/api";

const COLORS = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444"];

interface Props {
  scores: ModelScores;
}

export default function ModelScoreChart({ scores }: Props) {
  const data = Object.entries(scores).map(([id, s]) => ({
    name: id,
    "Log Loss": parseFloat(s.log_loss.toFixed(4)),
    "Brier Score": parseFloat(s.brier.toFixed(4)),
  }));

  return (
    <div>
      <h2 className="text-lg font-semibold text-white mb-4">Model Performance (lower = better)</h2>
      <ResponsiveContainer width="100%" height={250}>
        <BarChart data={data} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
          <XAxis dataKey="name" stroke="#9ca3af" tick={{ fill: "#9ca3af", fontSize: 12 }} />
          <YAxis stroke="#9ca3af" tick={{ fill: "#9ca3af", fontSize: 12 }} />
          <Tooltip
            contentStyle={{ backgroundColor: "#1f2937", border: "1px solid #374151", borderRadius: 8 }}
            labelStyle={{ color: "#f9fafb" }}
          />
          <Legend />
          <Bar dataKey="Log Loss" fill="#3b82f6" radius={[4, 4, 0, 0]}>
            {data.map((_, i) => <Cell key={i} fill={COLORS[i % COLORS.length]} />)}
          </Bar>
          <Bar dataKey="Brier Score" fill="#10b981" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
