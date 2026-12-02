interface Props {
  name: string;
  score: number;
}

export default function SentimentMeter({ name, score }: Props) {
  const pct = Math.round(((score + 1) / 2) * 100); // [-1,1] → [0,100]
  const color =
    score > 0.1 ? "bg-green-500" : score < -0.1 ? "bg-red-500" : "bg-gray-500";
  const label =
    score > 0.1 ? "Positive" : score < -0.1 ? "Negative" : "Neutral";

  return (
    <div className="flex flex-col gap-1">
      <div className="flex justify-between text-xs text-gray-400">
        <span>{name}</span>
        <span className={score > 0.1 ? "text-green-400" : score < -0.1 ? "text-red-400" : "text-gray-400"}>
          {label} ({score > 0 ? "+" : ""}{score.toFixed(3)})
        </span>
      </div>
      <div className="w-full bg-gray-700 rounded-full h-2">
        <div className={`${color} h-2 rounded-full transition-all`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}
