import { scaledDotProductAttention } from '@/engine/attention';
import { cx, fmt, fmtPercent } from '@/lib/format';
import { useWidth } from '@/lib/hooks';

const tokens = ['The', 'cat', 'sat', 'because', 'it', 'was', 'tired'];
/** Hand-written vectors, chosen so different queries give visibly different patterns. */
const K = [
  [0.1, 0.2, 0.0, 0.3],
  [2.1, 0.3, 0.2, 0.4],
  [0.3, 1.9, 0.2, 0.1],
  [0.0, 0.4, 1.6, 0.2],
  [1.0, 0.1, 0.3, 0.8],
  [0.2, 1.1, 0.5, 0.3],
  [0.9, 0.5, 0.1, 1.9],
];
const Q = [
  [1.2, 0.3, 0.0, 0.2],
  [0.6, 1.4, 0.1, 1.1],
  [1.8, 0.5, 0.4, 0.2],
  [0.2, 1.3, 0.9, 1.2],
  [2.2, 0.1, 0.0, 1.3],
  [0.9, 0.2, 0.3, 1.8],
  [1.5, 0.8, 0.2, 0.7],
];
const V = [
  [0.1, 0.0, 0.2, 0.1],
  [1.6, 0.2, 0.1, 0.3],
  [0.2, 1.5, 0.3, 0.1],
  [0.0, 0.3, 1.4, 0.2],
  [0.7, 0.2, 0.3, 0.5],
  [0.2, 0.9, 0.4, 0.4],
  [0.4, 0.3, 0.1, 1.7],
];
export const attentionToy = {
  tokens,
  Q,
  K,
  V,
  compute: (temperature: number) => scaledDotProductAttention(Q, K, V, { temperature }),
};

/**
 * One query's weighted average, drawn literally: each thread's thickness is that token's attention
 * weight, and the bars at the bottom are the output vector.
 */
export function AttentionThreads({
  selected,
  onSelect,
  weights,
  output,
}: {
  selected: number;
  onSelect: (i: number) => void;
  weights: readonly (readonly number[])[];
  output: readonly (readonly number[])[];
}) {
  const [ref, width] = useWidth<HTMLDivElement>(720);
  const row = weights[selected] ?? [];
  const out = output[selected] ?? [];
  const n = tokens.length;
  const height = 190;
  const xOf = (i: number) => ((i + 0.5) * width) / n;
  const peak = Math.max(...V.flat());
  return (
    <div className="min-w-0">
      <div
        role="group"
        aria-label="Choose the query token"
        ref={ref}
        className="grid"
        style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}
      >
        {tokens.map((t, i) => (
          <button
            key={t}
            type="button"
            aria-pressed={i === selected}
            aria-label={`${t}, weight ${fmtPercent(row[i] ?? 0)}`}
            onClick={() => onSelect(i)}
            className={cx(
              'mx-0.5 min-h-11 truncate rounded-md px-0.5 text-sm sm:text-lg',
              i === selected ? 'bg-text font-bold text-bg' : 'hover:bg-raised',
            )}
          >
            {t}
          </button>
        ))}
      </div>
      <svg width={width} height={height} className="block" aria-hidden>
        {row.map((w, i) => {
          const x = xOf(i);
          return (
            <path
              key={i}
              d={`M${x},26 C${x},${height * 0.62} ${width / 2},${height * 0.42} ${width / 2},${height}`}
              fill="none"
              stroke="var(--input)"
              strokeWidth={Math.max(0.75, w * 34)}
              strokeOpacity={0.3 + 0.6 * w}
              className="transition-[stroke-width,stroke-opacity] duration-300"
            />
          );
        })}
        {row.map((w, i) => (
          <text
            key={i}
            x={xOf(i)}
            y={17}
            textAnchor="middle"
            fontSize={14}
            fill="var(--text)"
            className="font-mono"
          >
            {Math.round(w * 100)}%
          </text>
        ))}
      </svg>
      <div className="mx-auto max-w-xs">
        <div className="flex h-16 items-end justify-center gap-2 border-b-2 border-output">
          {out.map((v, i) => (
            <div
              key={i}
              className="w-12 rounded-t-sm bg-output transition-[height] duration-300"
              style={{ height: `${(v / peak) * 100}%` }}
            />
          ))}
        </div>
        <div className="mt-1 flex justify-center gap-2 font-mono text-sm tabular-nums">
          {out.map((v, i) => (
            <span key={i} className="w-12 text-center">
              {fmt(v, 2)}
            </span>
          ))}
        </div>
        <p className="mt-1 text-center text-sm" aria-live="polite">
          Output for “{tokens[selected]}”: the weighted average of all {n} value vectors
        </p>
      </div>
    </div>
  );
}
