import { Link } from 'react-router';
import { Callout } from '@/components/ui/misc';

/** Shown in both comparison labs, always. */
export function Caveat({ topic, assumptions }: { topic: string; assumptions: string[] }) {
  return (
    <section aria-label={`Caveats for ${topic}`}>
      <Callout title="Read the comparison with care">
        <ul className="list-disc space-y-1 pl-5">
          <li>
            Asymptotic complexity is not latency. Kernels, parallelism, batching, sequence length,
            model size and implementation quality all matter.
          </li>
          <li>Neither architecture is the universal winner.</li>
        </ul>
        <p className="mt-2 font-semibold">Assumptions used here</p>
        <ul className="mt-1 list-disc space-y-1 pl-5">
          {assumptions.map((a) => (
            <li key={a}>{a}</li>
          ))}
        </ul>
      </Callout>
    </section>
  );
}

interface Cell {
  text: string;
  link?: [string, string];
}

const ROWS: [string, Cell, Cell][] = [
  [
    'Core operation',
    { text: 'Softmax-weighted sum of values.', link: ['/learn/self-attention', 'Self-attention'] },
    { text: 'Gated, convolved recurrence.', link: ['/learn/mamba-block', 'Mamba block'] },
  ],
  [
    'How positions mix',
    { text: 'Each position reads every earlier one directly.' },
    {
      text: 'Through the state, plus a short convolution.',
      link: ['/learn/selective-scan', 'Selective scan'],
    },
  ],
  [
    'What is remembered',
    { text: 'A key and a value per earlier token.', link: ['/learn/kv-cache', 'KV cache'] },
    { text: 'A fixed-size state and the last few inputs.' },
  ],
  [
    'Training computation',
    { text: 'All positions at once, as matrix products.' },
    { text: 'All positions at once; the scan can run as a tree.' },
  ],
  [
    'Inference computation',
    { text: 'New query against all cached keys.' },
    { text: 'One state update per block.' },
  ],
  [
    'Scaling with length L',
    {
      text: 'Attention work grows as L², the rest as L. Cache grows as L.',
      link: ['/learn/attention-complexity', 'Complexity'],
    },
    { text: 'Work grows as L. State does not grow.' },
  ],
  [
    'Intermediate objects stored',
    {
      text: 'Q, K, V, scores unless fused, hidden activations.',
      link: ['/learn/flash-attention', 'FlashAttention'],
    },
    { text: 'Δ, B, C and activations; states are recomputed in fused kernels.' },
  ],
  [
    'Work per token',
    { text: 'Fixed part plus a part that grows with position.' },
    { text: 'The same at every position.' },
  ],
];

const Content = ({ cell }: { cell: Cell }) => (
  <>
    {cell.text}
    {cell.link && (
      <>
        {' '}
        <Link
          to={cell.link[0]}
          className="underline decoration-line-strong underline-offset-4 hover:decoration-text"
        >
          {cell.link[1]}
        </Link>
      </>
    )}
  </>
);

/** A table where there is room, one block per row where there is not. */
export function ComparisonTable() {
  return (
    <section aria-label="The two side by side" className="space-y-2">
      <p className="font-semibold">The two side by side</p>
      <table className="hidden w-full text-sm @2xl:table">
        <thead>
          <tr className="text-left">
            <th scope="col" className="w-1/5 py-2 pr-3 font-medium text-muted">
              Aspect
            </th>
            <th scope="col" className="w-2/5 py-2 pr-3">
              Transformer layer
            </th>
            <th scope="col" className="w-2/5 py-2">
              Mamba block
            </th>
          </tr>
        </thead>
        <tbody>
          {ROWS.map(([name, t, m]) => (
            <tr key={name} className="border-t border-line align-top">
              <th scope="row" className="py-2 pr-3 text-left font-medium">
                {name}
              </th>
              <td className="py-2 pr-3">
                <Content cell={t} />
              </td>
              <td className="py-2">
                <Content cell={m} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <dl className="text-sm @2xl:hidden">
        {ROWS.map(([name, t, m]) => (
          <div key={name} className="border-t border-line py-2">
            <dt className="font-semibold">{name}</dt>
            <dd className="mt-1">
              <span className="text-muted">Transformer layer: </span>
              <Content cell={t} />
            </dd>
            <dd className="mt-1">
              <span className="text-muted">Mamba block: </span>
              <Content cell={m} />
            </dd>
          </div>
        ))}
      </dl>
    </section>
  );
}
