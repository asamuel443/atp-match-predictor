import { useEffect, useId, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { searchPlayers } from "../../lib/api";
import type { Player } from "../../lib/api";

/** Players outside the rankings carry a placeholder rank of 500 or more. */
export function rankLabel(rank: number): string {
  return rank >= 500 ? "unranked" : `#${rank}`;
}

interface Props {
  label: string;
  value: Player | null;
  onChange: (player: Player | null) => void;
  accent: "blue" | "rose";
}

/** Search-as-you-type player selector backed by /api/players. */
export default function PlayerPicker({ label, value, onChange, accent }: Props) {
  const id = useId();
  const [query, setQuery] = useState("");
  const [debounced, setDebounced] = useState("");
  const [open, setOpen] = useState(false);
  const [highlight, setHighlight] = useState(0);

  useEffect(() => {
    const t = setTimeout(() => setDebounced(query), 150);
    return () => clearTimeout(t);
  }, [query]);

  const { data: results = [] } = useQuery({
    queryKey: ["players", debounced],
    queryFn: () => searchPlayers(debounced),
    enabled: open,
  });

  function choose(player: Player) {
    onChange(player);
    setQuery("");
    setOpen(false);
  }

  function onKeyDown(e: React.KeyboardEvent) {
    if (!open || results.length === 0) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setHighlight((h) => (h + 1) % results.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setHighlight((h) => (h - 1 + results.length) % results.length);
    } else if (e.key === "Enter") {
      e.preventDefault();
      choose(results[highlight]);
    } else if (e.key === "Escape") {
      setOpen(false);
    }
  }

  const ring = accent === "blue" ? "focus:border-blue-500" : "focus:border-rose-500";
  const dot = accent === "blue" ? "bg-blue-500" : "bg-rose-500";

  return (
    <div className="relative space-y-1">
      <label htmlFor={id} className="flex items-center gap-2 text-sm text-gray-400">
        <span className={`h-2 w-2 rounded-full ${dot}`} aria-hidden />
        {label}
      </label>

      {value && !open ? (
        <button
          type="button"
          onClick={() => setOpen(true)}
          className="flex w-full items-center justify-between rounded-lg border border-gray-600 bg-gray-900 px-3 py-2 text-left text-white hover:border-gray-400"
        >
          <span>{value.name}</span>
          <span className="text-xs text-gray-500">{rankLabel(value.rank)} · change</span>
        </button>
      ) : (
        <input
          id={id}
          role="combobox"
          aria-expanded={open}
          aria-controls={`${id}-list`}
          autoComplete="off"
          autoFocus={open && value !== null}
          className={`w-full rounded-lg border border-gray-600 bg-gray-900 px-3 py-2 text-white placeholder-gray-600 focus:outline-none ${ring}`}
          placeholder="Search players, e.g. Sinner"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setHighlight(0);
            setOpen(true);
          }}
          onFocus={() => setOpen(true)}
          onBlur={() => setTimeout(() => setOpen(false), 120)}
          onKeyDown={onKeyDown}
        />
      )}

      {open && results.length === 0 && debounced === query && query.trim() !== "" && (
        <div className="absolute z-10 mt-1 w-full rounded-lg border border-gray-700 bg-gray-900 px-3 py-2 text-sm text-gray-500 shadow-xl">
          No players match "{query}". Only players active on tour since mid-2023 are included.
        </div>
      )}

      {open && results.length > 0 && (
        <ul
          id={`${id}-list`}
          role="listbox"
          className="absolute z-10 mt-1 max-h-80 w-full overflow-auto rounded-lg border border-gray-700 bg-gray-900 pb-1 shadow-xl"
        >
          <li role="presentation" className="sticky top-0 border-b border-gray-800 bg-gray-900 px-3 py-1.5 text-xs text-gray-500">
            {results.length} {results.length === 1 ? "player" : "players"}
            {query ? ` matching "${query}"` : ", best-ranked first. Type to search."}
          </li>
          {results.map((p, i) => (
            <li
              key={p.id}
              role="option"
              aria-selected={i === highlight}
              onMouseDown={(e) => {
                e.preventDefault();
                choose(p);
              }}
              onMouseEnter={() => setHighlight(i)}
              ref={(el) => {
                if (i === highlight && el) el.scrollIntoView({ block: "nearest" });
              }}
              className={`flex cursor-pointer justify-between px-3 py-2 text-sm ${i === highlight ? "bg-gray-700 text-white" : "text-gray-300"}`}
            >
              <span>{p.name}</span>
              <span className="text-gray-500">{rankLabel(p.rank)}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
