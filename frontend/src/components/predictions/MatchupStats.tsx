import { rankLabel } from "../players/PlayerPicker";
import type { PredictionResponse } from "../../lib/api";

const pct = (n: number) => `${Math.round(n * 100)}%`;

/** The inputs behind the prediction, side by side, so the result is explainable. */
export default function MatchupStats({ result }: { result: PredictionResponse }) {
  const { player1, player2, p1_form, p2_form, head_to_head_all_levels: h2h, surface } = result;

  const rows: { label: string; p1: string; p2: string; hint?: string }[] = [
    { label: "ATP ranking", p1: rankLabel(player1.rank), p2: rankLabel(player2.rank) },
    { label: "Elo rating", p1: String(p1_form.elo), p2: String(p2_form.elo), hint: "Tour, Challenger and qualifying matches" },
    { label: `${surface} Elo`, p1: String(p1_form.surface_elo), p2: String(p2_form.surface_elo), hint: "Blended with surface results" },
    { label: "Head-to-head", p1: String(h2h[0]), p2: String(h2h[1]), hint: "All surfaces and levels" },
    { label: `${surface} matches`, p1: String(p1_form.matches), p2: String(p2_form.matches), hint: "Most recent 120 used" },
    { label: `${surface} win rate`, p1: pct(p1_form.weighted_win_rate), p2: pct(p2_form.weighted_win_rate), hint: "Recent matches weigh more" },
    { label: "KDE win probability", p1: pct(p1_form.kde_win_prob), p2: pct(p2_form.kde_win_prob), hint: "P(game margin > 0)" },
    { label: "Aces per serve point", p1: pct(p1_form.ace_rate), p2: pct(p2_form.ace_rate) },
    { label: "First serves in", p1: pct(p1_form.first_serve_pct), p2: pct(p2_form.first_serve_pct) },
  ];

  return (
    <div className="rounded-xl border border-gray-700 bg-gray-800 p-5">
      <h3 className="mb-1 text-sm font-semibold uppercase tracking-wide text-gray-400">What the models see</h3>
      <p className="mb-4 text-xs text-gray-500">Match history through {result.as_of}</p>
      <table className="w-full text-sm">
        <thead>
          <tr className="text-gray-400">
            <th className="pb-2 text-left font-normal" />
            <th className="pb-2 text-right font-medium text-blue-300">{player1.name}</th>
            <th className="pb-2 text-right font-medium text-rose-300">{player2.name}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label} className="border-t border-gray-700/60">
              <td className="py-2 text-gray-300">
                {r.label}
                {r.hint && <span className="block text-xs text-gray-500">{r.hint}</span>}
              </td>
              <td className="py-2 text-right tabular-nums text-white">{r.p1}</td>
              <td className="py-2 text-right tabular-nums text-white">{r.p2}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
