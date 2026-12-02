import { rankLabel } from "./PlayerPicker";
import type { PlayerProfile, Surface } from "../../lib/api";

const SURFACES: Surface[] = ["Hard", "Clay", "Grass"];

function winPct(rec?: { wins: number; losses: number }): string {
  if (!rec || rec.wins + rec.losses === 0) return "—";
  return `${Math.round((rec.wins / (rec.wins + rec.losses)) * 100)}%`;
}

/** A retirement or walkover in the 90 days before the data ends. */
function recentWithdrawal(player: PlayerProfile, asOf: string): boolean {
  if (!player.last_withdrawal) return false;
  return Date.parse(asOf) - Date.parse(player.last_withdrawal) <= 90 * 86_400_000;
}

function PlayerCard({ player, accent, surface, asOf }: { player: PlayerProfile; accent: "blue" | "rose"; surface: Surface; asOf: string }) {
  const border = accent === "blue" ? "border-t-blue-500" : "border-t-rose-500";
  const bio = [
    player.country,
    player.age !== null && `${Math.floor(player.age)} yrs`,
    player.height_cm && `${player.height_cm} cm`,
    player.hand && `${player.hand}-handed`,
  ].filter(Boolean);

  return (
    <div className={`rounded-xl border border-t-4 border-gray-700 ${border} bg-gray-800 p-5`}>
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-lg font-bold text-white">{player.name}</h3>
          <p className="text-sm text-gray-400">{bio.join(" · ")}</p>
        </div>
        <div className="text-right">
          <div className="text-2xl font-bold text-white">{rankLabel(player.rank)}</div>
          <div className="text-xs text-gray-500">ATP rank</div>
        </div>
      </div>

      <dl className="mt-4 grid grid-cols-4 gap-2 text-center">
        <div className="rounded-lg bg-gray-900 p-2">
          <dt className="text-xs text-gray-500">Titles</dt>
          <dd className="text-lg font-semibold text-white">{player.titles}</dd>
        </div>
        {SURFACES.map((s) => {
          const rec = player.surface_records[s];
          return (
            <div key={s} className={`rounded-lg p-2 ${s === surface ? "bg-gray-700 ring-1 ring-gray-500" : "bg-gray-900"}`}>
              <dt className="text-xs text-gray-500">{s}</dt>
              <dd className="text-lg font-semibold text-white">{winPct(rec)}</dd>
              <dd className="text-xs tabular-nums text-gray-500">{rec ? `${rec.wins}–${rec.losses}` : "no matches"}</dd>
            </div>
          );
        })}
      </dl>

      <div className="mt-4">
        <div className="mb-1.5 text-xs text-gray-500">Last {player.recent.length} matches (newest first)</div>
        <ol className="flex gap-1">
          {player.recent.map((m, i) => {
            const won = m.winner_id === player.id;
            const opponent = won ? m.loser_name : m.winner_name;
            return (
              <li
                key={i}
                title={`${m.date} · ${m.tournament} ${m.round} · ${won ? "beat" : "lost to"} ${opponent} ${m.score}`}
                className={`flex h-7 w-7 items-center justify-center rounded text-xs font-bold ${
                  won ? "bg-emerald-600/80 text-white" : "bg-gray-700 text-gray-300"
                }`}
              >
                {won ? "W" : "L"}
              </li>
            );
          })}
        </ol>
      </div>

      {recentWithdrawal(player, asOf) && (
        <p className="mt-3 rounded-lg border border-amber-800 bg-amber-950/50 px-3 py-1.5 text-xs text-amber-200">
          Retired mid-match or withdrew on {player.last_withdrawal}
        </p>
      )}

      <p className="mt-3 text-xs text-gray-600">
        Records and titles since 2000 · last played {player.last_match}
        {player.days_since_match !== null && player.days_since_match > 30 && ` (${player.days_since_match} days before the data ends)`}
      </p>
    </div>
  );
}

export default function PlayerComparison({ player1, player2, surface, asOf }: { player1: PlayerProfile; player2: PlayerProfile; surface: Surface; asOf: string }) {
  return (
    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
      <PlayerCard player={player1} accent="blue" surface={surface} asOf={asOf} />
      <PlayerCard player={player2} accent="rose" surface={surface} asOf={asOf} />
    </div>
  );
}
