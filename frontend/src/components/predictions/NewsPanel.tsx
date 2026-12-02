import type { PlayerNews, PlayerProfile } from "../../lib/api";
import SentimentMeter from "./SentimentMeter";

function PlayerHeadlines({ player, news, accent }: { player: PlayerProfile; news: PlayerNews; accent: "blue" | "rose" }) {
  const nameColor = accent === "blue" ? "text-blue-300" : "text-rose-300";

  return (
    <div className="space-y-3">
      <h4 className={`font-semibold ${nameColor}`}>{player.name}</h4>

      {news.injury_alert && (
        <p className="rounded-lg border border-amber-700 bg-amber-950/60 px-3 py-2 text-sm text-amber-200">
          ⚠ Recent headlines mention an injury or withdrawal. The models can't see this.
        </p>
      )}

      {news.sentiment !== null && <SentimentMeter name="Headline sentiment" score={news.sentiment} />}

      {news.headlines.length === 0 ? (
        <p className="text-sm text-gray-500">No headlines in the last 30 days.</p>
      ) : (
        <ul className="space-y-2">
          {news.headlines.map((h) => (
            <li key={h.link} className="text-sm leading-snug">
              <a href={h.link} target="_blank" rel="noreferrer" className="text-gray-200 hover:text-white hover:underline">
                {h.injury && <span className="mr-1 text-amber-400" aria-label="Injury-related">⚠</span>}
                {h.title}
              </a>
              <div className="text-xs text-gray-500">
                {h.source} · {h.published}
              </div>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

interface Props {
  player1: PlayerProfile;
  player2: PlayerProfile;
  p1News: PlayerNews;
  p2News: PlayerNews;
}

/** Latest headlines per player. Context for the reader; the models never see news. */
export default function NewsPanel({ player1, player2, p1News, p2News }: Props) {
  return (
    <div className="rounded-xl border border-gray-700 bg-gray-800 p-5">
      <h3 className="text-sm font-semibold uppercase tracking-wide text-gray-400">Latest news</h3>
      <p className="mb-4 text-xs text-gray-500">
        Google News, last 30 days. Shown for context: the models only know results through the latest match in the data.
      </p>
      <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
        <PlayerHeadlines player={player1} news={p1News} accent="blue" />
        <PlayerHeadlines player={player2} news={p2News} accent="rose" />
      </div>
    </div>
  );
}
