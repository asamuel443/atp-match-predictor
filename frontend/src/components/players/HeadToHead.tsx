import type { PredictionResponse } from "../../lib/api";
import SurfaceBadge from "../common/SurfaceBadge";

const SHOWN = 8;

export default function HeadToHead({ result }: { result: PredictionResponse }) {
  const { player1, player2, head_to_head, meetings } = result;
  const [p1Wins, p2Wins] = head_to_head;

  return (
    <div className="rounded-xl border border-gray-700 bg-gray-800 p-5">
      <div className="mb-4 flex items-center justify-between">
        <h3 className="text-sm font-semibold uppercase tracking-wide text-gray-400">
          Head-to-head <span className="font-normal normal-case text-gray-500">(tour level)</span>
        </h3>
        <div className="text-lg font-bold tabular-nums">
          <span className="text-blue-300">{p1Wins}</span>
          <span className="mx-2 text-gray-500">–</span>
          <span className="text-rose-300">{p2Wins}</span>
        </div>
      </div>

      {meetings.length === 0 ? (
        <p className="text-sm text-gray-500">
          {player1.name} and {player2.name} haven't met at tour level since 2000.
        </p>
      ) : (
        <ul className="divide-y divide-gray-700/60">
          {meetings.slice(0, SHOWN).map((m, i) => {
            const p1Won = m.winner_id === player1.id;
            return (
              <li key={i} className="flex flex-wrap items-center gap-x-3 gap-y-1 py-2 text-sm">
                <span className="w-24 tabular-nums text-gray-500">{m.date}</span>
                <span className="min-w-0 flex-1 text-gray-300">
                  {m.tournament} <span className="text-gray-500">{m.round}</span>
                </span>
                <SurfaceBadge surface={m.surface} />
                <span className={`font-medium ${p1Won ? "text-blue-300" : "text-rose-300"}`}>{m.winner_name}</span>
                <span className="whitespace-nowrap text-right tabular-nums text-gray-400 sm:w-44">{m.score}</span>
              </li>
            );
          })}
        </ul>
      )}
      {meetings.length > SHOWN && (
        <p className="mt-2 text-xs text-gray-500">Showing the {SHOWN} most recent of {meetings.length} meetings.</p>
      )}
    </div>
  );
}
