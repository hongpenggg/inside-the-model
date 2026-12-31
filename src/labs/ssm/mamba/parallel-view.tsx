import { useMemo } from 'react';
import { Segmented } from '@/components/controls';
import { ScrollX } from '@/components/ui/ScrollX';
import { parallelScan, scanAffineMaps, type ScanTrace } from '@/engine/mamba';
import { fmt } from '@/lib/format';

/** The same states, computed by combining the steps in a tree. */
export function ParallelView({
  trace,
  channel,
  component,
  onComponent,
}: {
  trace: ScanTrace;
  channel: number;
  component: number;
  onComponent: (n: number) => void;
}) {
  const result = useMemo(
    () => parallelScan(scanAffineMaps(trace, channel, component)),
    [trace, channel, component],
  );
  const L = trace.steps.length;
  const n = trace.finalState[channel]?.length ?? 0;
  const sequential = trace.steps.map((s) => s.after[channel]?.[component] ?? 0);
  const error = Math.max(...result.states.map((s, t) => Math.abs(s - (sequential[t] ?? 0))));
  return (
    <section aria-label="In parallel" className="space-y-3">
      <h3 className="text-base font-semibold">In parallel</h3>
      <p className="max-w-[68ch] text-sm">
        One step of one state component is the map h → a h + b, with a = Ā and b = B̄u. Two such maps
        combine into one: (a₂, b₂) after (a₁, b₁) is (a₂a₁, a₂b₁ + b₂). The grouping does not
        matter, so neighbouring ranges can be combined at the same time.
      </p>
      <Segmented
        label="State component shown in the tree"
        value={String(component)}
        options={Array.from({ length: n }, (_, k) => ({ value: String(k), label: `h${k + 1}` }))}
        onChange={(v) => onComponent(Number(v))}
      />
      <ScrollX label="Parallel scan tree" className="relative">
        <table className="border-separate border-spacing-1 text-sm tabular-nums">
          <caption className="sr-only">
            Composed maps at each round of the parallel scan for one state component
          </caption>
          <thead>
            <tr>
              <th scope="col" className="pr-2 text-left font-medium text-muted">
                Round
              </th>
              {trace.steps.map((_, t) => (
                <th key={t} scope="col" className="px-2 font-medium text-muted">
                  step {t + 1}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {result.levels.map((level, k) => (
              <tr key={k}>
                <th scope="row" className="pr-2 text-left font-normal whitespace-nowrap">
                  {k === 0 ? 'Single steps' : `Round ${k}`}
                </th>
                {level.map((s, t) => (
                  <td
                    key={t}
                    className={`rounded-md border px-2 py-1 text-center font-mono whitespace-nowrap ${
                      s.combined ? 'border-text bg-raised' : 'border-line'
                    }`}
                  >
                    <span className="block font-sans text-muted">
                      {s.from === s.to ? `${s.from + 1}` : `${s.from + 1} to ${s.to + 1}`}
                    </span>
                    <span className="block">a {fmt(s.a, 2)}</span>
                    <span className="block">b {fmt(s.b, 2)}</span>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </ScrollX>
      <p className="max-w-[68ch] text-sm">
        Sequentially the {L} states need {L} steps, one after another. The tree needs {result.depth}{' '}
        rounds (the ceiling of log₂ {L}) and {result.compositions} compositions. In the last round
        each b is the state h{component + 1} after that step: the largest difference from the loop
        above is {error < 1e-12 ? 'below 10⁻¹²' : fmt(error, 3)}.
      </p>
      <p className="max-w-[68ch] text-sm text-muted">
        Fewer rounds does not mean less work or a faster program. This browser runs the tree one
        composition at a time. Mamba is published with a hardware-aware CUDA kernel that fuses the
        discretization and the scan and manages GPU memory; this lab does not reproduce it.
      </p>
    </section>
  );
}
