import clsx from "clsx";

const SURFACE_COLORS: Record<string, string> = {
  Hard: "bg-blue-600 text-white",
  Clay: "bg-amber-700 text-white",
  Grass: "bg-green-600 text-white",
  Carpet: "bg-purple-700 text-white",
};

export default function SurfaceBadge({ surface }: { surface: string }) {
  return (
    <span className={clsx("px-2 py-0.5 rounded text-xs font-semibold", SURFACE_COLORS[surface] ?? "bg-gray-700 text-white")}>
      {surface}
    </span>
  );
}
