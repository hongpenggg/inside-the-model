import { useMemo } from 'react';
import { ControlGroup, NumberInput, Segmented, Select, Toggle } from '@/components/controls';
import { usePublish } from '@/components/inspector/store';
import { DecisionBoundary } from '@/components/plot/DecisionBoundary';
import { ChartData, Dot, Legend, Line, Plot } from '@/components/plot/Plot';
import { Button } from '@/components/ui/Button';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { ablationEquations } from '@/content/equations/interpretability';
import { sigmoid } from '@/engine/core';
import {
  ablate,
  ablatedGrid,
  ablatedLogits,
  rankUnits,
  redundantPairModel,
  replacements,
  toyModel,
  type AblationMode,
  type ToyModel,
  type Unit,
} from '@/engine/interpretability';
import { choice, custom, defineConfig, num, seed } from '@/lib/config';
import { fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { Panel, parseUnit, percent, StudyNote, unitId, unitName, WeightSeed } from './common';

interface Config {
  network: 'plane' | 'rule' | 'redundant';
  weightSeed: number;
  mode: AblationMode;
  /** "layer:unit"; layer 0 is the inputs. */
  removed: string[];
  example: number;
}

const config = defineConfig<Config>({
  network: choice(['plane', 'rule', 'redundant'], 'plane'),
  weightSeed: seed(1),
  mode: choice(['zero', 'mean'], 'zero'),
  removed: custom<string[]>([], (v) =>
    Array.isArray(v) &&
    v.length <= 16 &&
    v.every((s) => typeof s === 'string' && /^[01]:\d{1,2}$/.test(s))
      ? (v as string[])
      : undefined,
  ),
  example: num(0, { min: 0, max: 999, integer: true }),
});

const GRID = 50;

function Ablation({ config: c, set }: LabProps<Config>) {
  const redundant = c.network === 'redundant';
  const model: ToyModel = useMemo(
    () => (c.network === 'redundant' ? redundantPairModel() : toyModel(c.network, c.weightSeed)),
    [c.network, c.weightSeed],
  );
  const { mlp, train, test } = model;
  const layers = c.network === 'rule' ? [0, 1] : [1];
  const all: Unit[] = layers.flatMap((layer) =>
    Array.from({ length: mlp.sizes[layer]! }, (_, unit) => ({ layer, unit })),
  );
  const off = all.filter((u) => c.removed.includes(unitId(u)));
  const offKey = off.map(unitId).join(',');
  const label = (u: Unit) =>
    redundant && u.unit === 6
      ? 'unit 7 (copy of unit 3)'
      : u.layer === 0
        ? `input ${unitName(model, u)}`
        : unitName(model, u);

  const before = useMemo(() => ablate(mlp, test, [], c.mode, train.x), [mlp, test, train, c.mode]);
  const after = useMemo(
    () => ablate(mlp, test, offKey ? offKey.split(',').map(parseUnit) : [], c.mode, train.x),
    [mlp, test, train, c.mode, offKey],
  );
  const ranking = useMemo(
    () => rankUnits(mlp, test, c.mode, train.x, all),
    [mlp, test, train, c.mode, c.network], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const replaced = useMemo(
    () => replacements(mlp, offKey ? offKey.split(',').map(parseUnit) : [], c.mode, train.x),
    [mlp, offKey, c.mode, train],
  );
  const grids = useMemo(
    () =>
      mlp.sizes[0] === 2
        ? [ablatedGrid(mlp, [], 1.6, GRID), ablatedGrid(mlp, replaced, 1.6, GRID)]
        : null,
    [mlp, replaced],
  );
  const example = Math.min(c.example, test.x.length - 1);
  const p = [
    sigmoid(before.logits[example]!),
    sigmoid(ablatedLogits(mlp, [test.x[example]!], replaced)[0]!),
  ];

  usePublish(
    useMemo(
      () => ({
        symbols: {
          L: fmt(before.loss, 3),
          La: fmt(after.loss, 3),
          delta: fmt(after.loss - before.loss, 3),
          c: replaced.length ? replaced.map((r) => fmt(r.value, 2)).join(', ') : 'nothing removed',
        },
        tensors: [
          {
            id: 'z',
            name: 'held-out logits, ablated',
            shape: [after.logits.length],
            axes: ['example'],
            data: after.logits,
            role: 'output' as const,
            operationId: 'recompute',
          },
        ],
      }),
      [before, after, replaced],
    ),
  );

  const toggle = (u: Unit, on: boolean) => {
    const id = unitId(u);
    const rest = off.map(unitId).filter((x) => x !== id);
    set({ removed: on ? [...rest, id] : rest });
  };
  const worst = Math.max(1e-9, ...ranking.map((r) => Math.abs(r.lossIncrease)));
  const single = (u: Unit) => before.accuracy - ablate(mlp, test, [u], c.mode, train.x).accuracy;
  const limits = [
    Math.min(...before.logits, ...after.logits) - 1,
    Math.max(...before.logits, ...after.logits) + 1,
  ] as const;

  return (
    <LabLayout
      controls={
        <>
          <ControlGroup title="Setup">
            <Select
              label="Network"
              value={c.network}
              options={[
                { value: 'plane', label: 'Two inputs' },
                { value: 'rule', label: 'Five inputs' },
                { value: 'redundant', label: 'Redundant pair (built)' },
              ]}
              onChange={(network) => set({ network, removed: [], example: 0 })}
            />
            {!redundant && (
              <WeightSeed value={c.weightSeed} onChange={(weightSeed) => set({ weightSeed })} />
            )}
            <Segmented
              label="Replace with"
              value={c.mode}
              options={[
                { value: 'zero', label: 'Zero' },
                { value: 'mean', label: 'Mean' },
              ]}
              onChange={(mode) => set({ mode })}
            />
          </ControlGroup>
        </>
      }
    >
      <StudyNote
        model={model}
        seed={redundant ? 5 : c.weightSeed}
        limit={
          redundant
            ? 'Unit 3 was then split by hand into two copies that each carry half of its outgoing weight, so the network computes exactly the same function. The redundancy is built in on purpose.'
            : 'Ablation shows what this network does without a part, with no retraining. It does not show what another network would need.'
        }
      />
      <Panel title="Intact and ablated" ops={['replace', 'recompute', 'compare']}>
        <div className="space-y-2">
          {layers.map((layer) => (
            <fieldset key={layer} className="min-w-0">
              <legend className="text-sm text-muted">
                {layer === 0 ? 'Switch off inputs' : 'Switch off hidden units'}
              </legend>
              <div className="flex flex-wrap gap-x-5">
                {all
                  .filter((u) => u.layer === layer)
                  .map((u) => (
                    <Toggle
                      key={unitId(u)}
                      label={`Remove ${label(u)}`}
                      checked={off.some((o) => unitId(o) === unitId(u))}
                      onChange={(on) => toggle(u, on)}
                    />
                  ))}
              </div>
            </fieldset>
          ))}
          <Button variant="ghost" disabled={off.length === 0} onClick={() => set({ removed: [] })}>
            Restore everything
          </Button>
        </div>
        <p role="status" className="text-sm">
          {off.length === 0
            ? 'Nothing is removed, so both sides are the same. Switch off a unit.'
            : `Removed: ${off.map(label).join(', ')}, replaced by ${c.mode === 'zero' ? 'zero' : 'its training mean'}.`}
        </p>
        <Readouts>
          <Readout label="Accuracy, intact" value={percent(before.accuracy, 1)} role="output" />
          <Readout label="Accuracy, ablated" value={percent(after.accuracy, 1)} role="output" />
          <Readout label="Loss, intact" value={fmt(before.loss, 3)} role="loss" />
          <Readout label="Loss, ablated" value={fmt(after.loss, 3)} role="loss" />
          <Readout label="Predictions changed" value={`${after.flipped} of ${test.x.length}`} />
        </Readouts>
        {grids ? (
          <div className="grid gap-4 @md:grid-cols-2">
            {(['Intact', 'Ablated'] as const).map((side, i) => (
              <div key={side} className="min-w-0">
                <h4 className="text-sm font-semibold">{side}</h4>
                <DecisionBoundary
                  title={`${side} decision boundary with the held-out points. Accuracy ${percent((i ? after : before).accuracy, 1)}.`}
                  field={grids[i]!}
                  nx={GRID}
                  ny={GRID}
                  extent={1.6}
                  data={{ train: test as never, validation: { x: [], y: [] } }}
                  maxSize={300}
                />
              </div>
            ))}
          </div>
        ) : (
          <div className="min-w-0 max-w-md space-y-2">
            <Plot
              title="Output logit of every held-out example, intact against ablated"
              x={limits}
              y={limits}
              height={320}
              xLabel="intact logit"
              yLabel="ablated logit"
              origin
            >
              <Line
                points={[
                  [limits[0], limits[0]],
                  [limits[1], limits[1]],
                ]}
                color="var(--muted)"
                style="dashed"
                width={1.5}
              />
              {before.logits.map((z, i) => (
                <Dot
                  key={i}
                  at={[z, after.logits[i]!]}
                  role={test.y[i] ? 'output' : 'input'}
                  hollow={test.y[i] === 1}
                  r={3}
                />
              ))}
            </Plot>
            <Legend
              items={[{ label: 'unchanged', color: 'var(--muted)', style: 'dashed' as const }]}
            />
            <p className="text-sm text-muted">
              Filled is label 0, hollow label 1. A point off the dashed line changed; a point that
              crossed zero on the vertical axis changed its prediction.
            </p>
          </div>
        )}
        <div className="flex flex-wrap items-end gap-3">
          <NumberInput
            label={`Held-out example, 1 to ${test.x.length}`}
            value={example + 1}
            min={1}
            max={test.x.length}
            integer
            onChange={(v) => set({ example: v - 1 })}
            className="w-48"
          />
          <p className="pb-2 text-sm">
            Probability of label 1: <span className="text-output">{p[0]!.toFixed(3)}</span> intact,{' '}
            <span className="text-output">{p[1]!.toFixed(3)}</span> ablated. Its label is{' '}
            {test.y[example]}.
          </p>
        </div>
      </Panel>

      {off.length >= 2 && (
        <Panel title="One at a time against all together" ops={['compare']}>
          <table className="w-full max-w-md text-sm">
            <caption className="sr-only">Accuracy lost for each removed part and for all</caption>
            <thead>
              <tr>
                <th scope="col" className="text-left font-medium text-muted">
                  Removed
                </th>
                <th scope="col" className="text-right font-medium text-muted">
                  Accuracy lost
                </th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {off.map((u) => (
                <tr key={unitId(u)} className="border-t border-line">
                  <th scope="row" className="py-1 text-left font-sans font-normal">
                    only {label(u)}
                  </th>
                  <td className="text-right">{percent(single(u), 1)}</td>
                </tr>
              ))}
              <tr className="border-t border-line-strong font-semibold">
                <th scope="row" className="py-1 text-left font-sans">
                  all {off.length} together
                </th>
                <td className="text-right">{percent(before.accuracy - after.accuracy, 1)}</td>
              </tr>
            </tbody>
          </table>
          <p className="text-sm">
            The effects need not add up. When two parts can stand in for each other, each looks
            unimportant alone and the loss appears only when both are gone. A negative number means
            accuracy rose.
          </p>
        </Panel>
      )}

      <Panel title="Each part removed on its own" ops={['compare']}>
        <ul aria-label="Importance of each part removed alone" className="space-y-1 text-sm">
          {ranking.map((r) => (
            <li
              key={unitId(r.unit)}
              className="grid grid-cols-[5.5rem_minmax(0,1fr)_2.75rem_3.5rem] @md:grid-cols-[11rem_minmax(0,1fr)_3.5rem_4rem] items-center gap-2"
            >
              <span>{label(r.unit)}</span>
              <span aria-hidden className="h-3 rounded-sm bg-bg">
                <span
                  className="block h-full rounded-sm bg-loss"
                  style={{ width: `${(100 * Math.max(0, r.lossIncrease)) / worst}%` }}
                />
              </span>
              <span className="text-right font-mono tabular-nums">{fmt(r.lossIncrease, 2)}</span>
              <span className="text-right font-mono tabular-nums">
                {percent(r.accuracyDrop, 1)}
              </span>
            </li>
          ))}
        </ul>
        <p className="text-sm text-muted">
          Bars and the first number are the increase in loss; the second is the accuracy lost.
          Largest first. This ranking looks at one part at a time only.
        </p>
        <ChartData
          caption={`Each part removed alone, ${c.mode} ablation, on held-out examples.`}
          columns={['Part', 'Loss increase', 'Accuracy lost', 'Mean change in probability']}
          rows={ranking.map((r) => [label(r.unit), r.lossIncrease, r.accuracyDrop, r.meanChange])}
        />
      </Panel>
      {c.network === 'plane' && c.weightSeed === 1 && (
        <Callout>
          Try units 4 and 5 with zero, then with mean. With this weight seed their values barely
          vary, so the mean removes almost nothing while zero removes a large constant offset. The
          choice of replacement value is part of the result.
        </Callout>
      )}
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'ablation',
  title: 'Ablate units and inputs',
  summary: 'Switch parts of a trained network off and measure what changes.',
  config,
  Component: Ablation,
  presets: [
    { id: 'none', label: 'Nothing removed', config: config.defaults },
    { id: 'one', label: 'Remove one unit', config: { removed: ['1:0'] } },
    { id: 'modes', label: 'Zero and mean disagree', config: { removed: ['1:3', '1:4'] } },
    {
      id: 'one-copy',
      label: 'One redundant copy',
      config: { network: 'redundant', removed: ['1:2'] },
    },
    {
      id: 'both-copies',
      label: 'Both redundant copies',
      config: { network: 'redundant', removed: ['1:2', '1:6'] },
    },
    {
      id: 'shadow',
      label: 'Remove the shadow input',
      config: { network: 'rule', mode: 'mean', removed: ['0:3'] },
    },
  ],
  equations: ablationEquations,
  code: [
    {
      language: 'steps',
      code: `
Choose units and a replacement: zero, or each unit's training mean  #@replace
Run the examples again, overwriting those units as they are computed  #@recompute
Compare loss, accuracy and outputs with the intact network  #@compare`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (200, 2))
W1, b1 = rng.normal(0, 1, (6, 2)), rng.normal(0, 0.3, 6)
W2 = rng.normal(0, 1, 6)

H = np.tanh(X @ W1.T + b1)
intact = H @ W2
value = H[:, 2].mean()          # or 0.0          #@replace
A = H.copy()
A[:, 2] = value                                   #@replace
ablated = A @ W2                                  #@recompute
print(np.mean((intact > 0) != (ablated > 0)))     #@compare`,
      note: 'Random weights, not the trained network.',
    },
  ],
  simplifications: [
    'Nothing is retrained after a part is removed. A network retrained without it might do just as well.',
    'Overwriting a value can push later layers into inputs they never saw in training.',
    'Removing one part at a time cannot find parts that back each other up, and testing every set grows exponentially with the number of parts.',
  ],
});
