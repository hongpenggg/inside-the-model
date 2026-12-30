import { cx, fmtPercent, fmtVec } from '@/lib/format';
import { useWidth } from '@/lib/hooks';

/**
 * The picture from the "Attention at a glance" lab: one button per token, and threads whose thickness
 * is that token's weight for the selected query, gathering into its output vector.
 */
export function Threads({
  tokens,
  selected,
  onSelect,
  weights,
  output,
  removed,
}: {
  tokens: readonly string[];
  selected: number;
  onSelect: (i: number) => void;
  /** The selected query's row. */
  weights: readonly number[];
  output: readonly number[];
  /** Keys the mask removes for this query. */
  removed: readonly boolean[];
}) {
  const [ref, width] = useWidth<HTMLDivElement>(520);
  const n = tokens.length;
  const height = 72;
  const columns = { gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` };
  return (
    <div className="max-w-xl min-w-0" ref={ref}>
      <p className="mb-1 text-sm font-semibold" id="query-token-label">
        Query token
      </p>
      <div role="group" aria-labelledby="query-token-label" className="grid" style={columns}>
        {tokens.map((t, i) => (
          <button
            key={i}
            type="button"
            aria-pressed={i === selected}
            onClick={() => onSelect(i)}
            className={cx(
              'mx-0.5 min-h-11 truncate rounded-md border px-0.5 text-sm sm:text-base',
              i === selected
                ? 'border-text bg-text font-bold text-bg'
                : 'border-line hover:border-line-strong',
            )}
          >
            {t}
          </button>
        ))}
      </div>
      <ul aria-label="Attention weights" className="mt-1 grid text-center text-sm" style={columns}>
        {weights.map((w, i) => (
          <li key={i} className="min-w-0 font-mono tabular-nums">
            <span className="sr-only">{tokens[i]}: </span>
            {removed[i] ? <span className="text-muted">masked</span> : fmtPercent(w)}
          </li>
        ))}
      </ul>
      <svg width={width} height={height} className="block max-w-full" aria-hidden>
        {weights.map((w, i) => {
          const x = ((i + 0.5) * width) / n;
          return removed[i] ? null : (
            <path
              key={i}
              d={`M${x},2 C${x},${height * 0.6} ${width / 2},${height * 0.4} ${width / 2},${height}`}
              fill="none"
              stroke="var(--input)"
              strokeWidth={Math.max(0.75, w * 22)}
              strokeOpacity={0.3 + 0.6 * w}
              className="transition-[stroke-width,stroke-opacity] duration-300"
            />
          );
        })}
      </svg>
      <div
        role="group"
        aria-label="Output"
        className="border-t-2 border-output pt-1 text-center text-sm"
      >
        Output for “{tokens[selected]}”:{' '}
        <span className="font-mono whitespace-nowrap text-output tabular-nums">
          {fmtVec(output)}
        </span>
      </div>
    </div>
  );
}
