import { useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import {
  Bar, BarChart, Brush, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { fetchPlayerHistory } from "../../lib/api";
import type { HistoryPoint, PlayerHistory, PlayerProfile, SeasonRecord, Surface } from "../../lib/api";

type Metric = "elo" | "rank" | "winrate";
type SurfaceFilter = "All" | Surface;
type Range = 1 | 3 | 5 | "all";

const P1_COLOR = "#3b82f6";
const P2_COLOR = "#f43f5e";
const AXIS = { fill: "#9ca3af", fontSize: 12 };
const TOOLTIP = {
  contentStyle: { backgroundColor: "#111827", border: "1px solid #374151", borderRadius: 8 },
  labelStyle: { color: "#f9fafb", marginBottom: 4 },
  itemStyle: { padding: 0 },
};

const METRICS: { id: Metric; label: string }[] = [
  { id: "elo", label: "Elo rating" },
  { id: "rank", label: "ATP ranking" },
  { id: "winrate", label: "Season win %" },
];
const SURFACE_FILTERS: SurfaceFilter[] = ["All", "Hard", "Clay", "Grass"];
const RANGES: { id: Range; label: string }[] = [
  { id: 1, label: "1Y" },
  { id: 3, label: "3Y" },
  { id: 5, label: "5Y" },
  { id: "all", label: "All" },
];

function eloFor(point: HistoryPoint, surface: SurfaceFilter): number | null {
  if (surface === "Hard") return point.elo_hard;
  if (surface === "Clay") return point.elo_clay;
  if (surface === "Grass") return point.elo_grass;
  return point.elo;
}

function seasonRecord(season: SeasonRecord, surface: SurfaceFilter) {
  if (surface === "All") return { wins: season.wins, losses: season.losses };
  return season.by_surface[surface] ?? { wins: 0, losses: 0 };
}

/** Months as "YYYY-MM" strings compare correctly as text. */
function cutoffMonth(lastMonth: string, years: Range): string {
  if (years === "all") return "0000-00";
  const [y, m] = lastMonth.split("-").map(Number);
  return `${y - years}-${String(m).padStart(2, "0")}`;
}

function shortMonth(month: string): string {
  const [y, m] = month.split("-");
  return `${["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][Number(m) - 1]} ${y}`;
}

/** One row per month either player played, with each player's value (null when they didn't play). */
function monthlySeries(h1: PlayerHistory, h2: PlayerHistory, pick: (p: HistoryPoint) => number | null, from: string) {
  const rows = new Map<string, { month: string; p1: number | null; p2: number | null }>();
  for (const [key, history] of [["p1", h1], ["p2", h2]] as const) {
    for (const point of history.monthly) {
      if (point.month < from) continue;
      const row = rows.get(point.month) ?? { month: point.month, p1: null, p2: null };
      row[key] = pick(point);
      rows.set(point.month, row);
    }
  }
  return [...rows.values()].sort((a, b) => a.month.localeCompare(b.month));
}

function seasonSeries(h1: PlayerHistory, h2: PlayerHistory, surface: SurfaceFilter, fromYear: number) {
  const years = new Set([...h1.seasons, ...h2.seasons].map((s) => s.year).filter((y) => y >= fromYear));
  const find = (h: PlayerHistory, year: number) => h.seasons.find((s) => s.year === year);
  return [...years].sort().map((year) => {
    const row: Record<string, number | string | null> = { year: String(year) };
    for (const [key, history] of [["p1", h1], ["p2", h2]] as const) {
      const season = find(history, year);
      const rec = season ? seasonRecord(season, surface) : { wins: 0, losses: 0 };
      const played = rec.wins + rec.losses;
      row[key] = played > 0 ? Math.round((rec.wins / played) * 1000) / 10 : null;
      row[`${key}Record`] = played > 0 ? `${rec.wins}–${rec.losses}` : null;
    }
    return row;
  });
}

function Peak({ name, color, history, surface }: { name: string; color: string; history: PlayerHistory; surface: SurfaceFilter }) {
  let bestElo: HistoryPoint | null = null;
  let bestRank: HistoryPoint | null = null;
  for (const p of history.monthly) {
    const elo = eloFor(p, surface);
    if (elo !== null && (!bestElo || elo > (eloFor(bestElo, surface) ?? 0))) bestElo = p;
    if (p.rank !== null && (!bestRank || p.rank < (bestRank.rank ?? Infinity))) bestRank = p;
  }
  return (
    <div className="text-xs text-gray-400">
      <span className="mr-1.5 inline-block h-2 w-2 rounded-full align-middle" style={{ background: color }} />
      <span className="text-gray-200">{name}</span>
      {bestElo && <> · peak {surface === "All" ? "" : `${surface.toLowerCase()} `}Elo {eloFor(bestElo, surface)} ({shortMonth(bestElo.month)})</>}
      {bestRank && <> · career-high #{bestRank.rank} ({shortMonth(bestRank.month)})</>}
    </div>
  );
}

function Toggle<T extends string | number>({ options, value, onChange, disabled, label }: {
  options: { id: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
  disabled?: boolean;
  label: string;
}) {
  return (
    <div role="group" aria-label={label} className={`flex rounded-lg bg-gray-900 p-0.5 ${disabled ? "opacity-40" : ""}`}>
      {options.map((o) => (
        <button
          key={String(o.id)}
          type="button"
          disabled={disabled}
          aria-pressed={value === o.id}
          onClick={() => onChange(o.id)}
          className={`rounded-md px-3 py-1 text-xs font-medium transition-all ${
            value === o.id ? "bg-gray-700 text-white" : "text-gray-400 hover:text-white"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export default function PerformanceCharts({ player1, player2 }: { player1: PlayerProfile; player2: PlayerProfile }) {
  // ?chart=rank or ?chart=winrate opens a specific chart, so links can point at one.
  const [searchParams] = useSearchParams();
  const [metric, setMetric] = useState<Metric>(() => {
    const chart = searchParams.get("chart");
    return METRICS.some((m) => m.id === chart) ? (chart as Metric) : "elo";
  });
  const [surface, setSurface] = useState<SurfaceFilter>("All");
  const [range, setRange] = useState<Range>(5);

  const q1 = useQuery({ queryKey: ["history", player1.id], queryFn: () => fetchPlayerHistory(player1.id) });
  const q2 = useQuery({ queryKey: ["history", player2.id], queryFn: () => fetchPlayerHistory(player2.id) });
  const h1 = q1.data;
  const h2 = q2.data;

  const lastMonth = useMemo(() => {
    const months = [...(h1?.monthly ?? []), ...(h2?.monthly ?? [])].map((p) => p.month);
    return months.length ? months.reduce((a, b) => (a > b ? a : b)) : "2026-01";
  }, [h1, h2]);
  const from = cutoffMonth(lastMonth, range);

  const data = useMemo(() => {
    if (!h1 || !h2) return [];
    if (metric === "winrate") return seasonSeries(h1, h2, surface, Number(from.slice(0, 4)));
    return monthlySeries(h1, h2, metric === "elo" ? (p) => eloFor(p, surface) : (p) => p.rank, from);
  }, [h1, h2, metric, surface, from]);

  const legend = (key: string) => (key === "p1" ? player1.name : player2.name);
  const showBrush = metric !== "winrate" && data.length > 24;
  // Rankings are discrete positions: steps, not smoothed curves that overshoot #1.
  const lineType = metric === "rank" ? "stepAfter" : "monotone";
  const eloTicks = useMemo(() => {
    const values = data.flatMap((d) => [d.p1, d.p2]).filter((v): v is number => typeof v === "number");
    if (values.length === 0) return [1500];
    const lo = Math.floor((Math.min(...values) - 25) / 100) * 100;
    const hi = Math.ceil((Math.max(...values) + 25) / 100) * 100;
    const step = hi - lo > 800 ? 200 : 100;
    const ticks = [];
    for (let t = Math.floor(lo / step) * step; t < hi + step; t += step) ticks.push(t);
    return ticks;
  }, [data]);
  const rankTicks = useMemo(() => {
    const worst = Math.max(1, ...data.flatMap((d) => [d.p1, d.p2]).filter((v): v is number => typeof v === "number"));
    return [1, 3, 10, 30, 100, 300, 1000, 3000].filter((t, i, all) => t <= worst || all[i - 1] < worst);
  }, [data]);

  return (
    <section className="rounded-xl border border-gray-700 bg-gray-800 p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-sm font-semibold uppercase tracking-wide text-gray-400">Performance over time</h3>
        <div className="flex flex-wrap gap-2">
          <Toggle label="Metric" options={METRICS} value={metric} onChange={setMetric} />
          <Toggle
            label="Surface"
            options={SURFACE_FILTERS.map((s) => ({ id: s, label: s === "All" ? "All courts" : s }))}
            value={surface}
            onChange={setSurface}
            disabled={metric === "rank"}
          />
          <Toggle label="Time range" options={RANGES} value={range} onChange={setRange} />
        </div>
      </div>

      {q1.isLoading || q2.isLoading ? (
        <p className="py-16 text-center text-sm text-gray-500">Loading history…</p>
      ) : q1.isError || q2.isError || !h1 || !h2 ? (
        <p className="py-16 text-center text-sm text-red-400">Couldn't load player history.</p>
      ) : data.length === 0 ? (
        <p className="py-16 text-center text-sm text-gray-500">No matches in this period.</p>
      ) : (
        <ResponsiveContainer width="100%" height={showBrush ? 340 : 300}>
          {metric === "winrate" ? (
            <BarChart data={data} margin={{ top: 8, right: 8, left: -12, bottom: 0 }} barGap={2}>
              <CartesianGrid vertical={false} stroke="#374151" />
              <XAxis dataKey="year" tick={AXIS} axisLine={{ stroke: "#4b5563" }} tickLine={false} />
              <YAxis domain={[0, 100]} tickFormatter={(v) => `${v}%`} tick={AXIS} axisLine={false} tickLine={false} />
              <Tooltip
                {...TOOLTIP}
                cursor={{ fill: "rgba(255,255,255,0.04)" }}
                formatter={(v: number, key: string, item) => [`${v}% (${item.payload[`${key}Record`]})`, legend(key)]}
              />
              <Legend formatter={legend} iconType="circle" iconSize={8} wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="p1" fill={P1_COLOR} radius={[3, 3, 0, 0]} maxBarSize={28} isAnimationActive={false} />
              <Bar dataKey="p2" fill={P2_COLOR} radius={[3, 3, 0, 0]} maxBarSize={28} isAnimationActive={false} />
            </BarChart>
          ) : (
            <LineChart data={data} margin={{ top: 16, right: 8, left: -4, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke="#374151" />
              <XAxis dataKey="month" tickFormatter={shortMonth} minTickGap={48} tick={AXIS} axisLine={{ stroke: "#4b5563" }} tickLine={false} />
              {metric === "rank" ? (
                <YAxis
                  reversed
                  scale="log"
                  domain={[1, "dataMax"]}
                  ticks={rankTicks}
                  tickFormatter={(v) => `#${v}`}
                  tick={AXIS}
                  axisLine={false}
                  tickLine={false}
                />
              ) : (
                <YAxis
                  domain={[eloTicks[0], eloTicks[eloTicks.length - 1]]}
                  ticks={eloTicks}
                  tick={AXIS}
                  axisLine={false}
                  tickLine={false}
                />
              )}
              <Tooltip
                {...TOOLTIP}
                cursor={{ stroke: "#6b7280" }}
                labelFormatter={shortMonth}
                formatter={(v: number, key: string) => [metric === "rank" ? `#${v}` : v, legend(key)]}
              />
              <Legend formatter={legend} iconType="circle" iconSize={8} wrapperStyle={{ fontSize: 12 }} />
              <Line type={lineType} dataKey="p1" stroke={P1_COLOR} strokeWidth={2} dot={false} activeDot={{ r: 4 }} connectNulls isAnimationActive={false} />
              <Line type={lineType} dataKey="p2" stroke={P2_COLOR} strokeWidth={2} dot={false} activeDot={{ r: 4 }} connectNulls isAnimationActive={false} />
              {showBrush && (
                <Brush dataKey="month" height={22} stroke="#4b5563" fill="#111827" travellerWidth={8} tickFormatter={shortMonth} />
              )}
            </LineChart>
          )}
        </ResponsiveContainer>
      )}

      {h1 && h2 && (
        <div className="mt-3 space-y-1">
          <Peak name={player1.name} color={P1_COLOR} history={h1} surface={surface} />
          <Peak name={player2.name} color={P2_COLOR} history={h2} surface={surface} />
          <p className="pt-1 text-xs text-gray-600">
            {metric === "winrate"
              ? "Tour-level matches per season."
              : "Monthly, including Challenger and qualifying matches. Drag the handles below the chart to zoom."}
          </p>
        </div>
      )}
    </section>
  );
}
