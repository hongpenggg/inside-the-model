import { useMemo } from 'react';
import { ControlGroup, NumberInput, Segmented, Select } from '@/components/controls';
import { useActiveOp, usePublish, type NamedTensor } from '@/components/inspector/store';
import { DecisionBoundary } from '@/components/plot/DecisionBoundary';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { ChartData, Dot, Legend, Line, Plot } from '@/components/plot/Plot';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { activationEquations } from '@/content/equations/interpretability';
import { sigmoid } from '@/engine/core';
import {
  ablate,
  captureActivations,
  classHistogram,
  coActivation,
  correlationMatrix,
  topExamples,
  toyModel,
  unitValues,
  type ModelId,
  type ToyModel,
} from '@/engine/interpretability';
import { predictGrid } from '@/engine/training';
import { choice, defineConfig, num, seed, text } from '@/lib/config';
import { cx, fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import {
  exampleText,
  NETWORK_OPTIONS,
  Panel,
  parseUnit,
  percent,
  StudyNote,
  unitId,
  unitName,
  WeightSeed,
} from './common';

interface Config {
  network: ModelId;
  weightSeed: number;
  example: number;
  unit: string;
  group: 'hidden' | 'inputs';
  first: number;
  second: number;
}

const config = defineConfig<Config>({
  network: choice(['rule', 'plane', 'plane-relu'], 'rule'),
  weightSeed: seed(1),
  example: num(0, { min: 0, max: 999, integer: true }),
  unit: text('1:0', 8),
  group: choice(['hidden', 'inputs'], 'hidden'),
  first: num(0, { min: 0, max: 15, integer: true }),
  second: num(2, { min: 0, max: 15, integer: true }),
});

const GRID = { xDomain: [-1.6, 1.6], yDomain: [-1.6, 1.6], nx: 50, ny: 50 } as const;

/** Counts per class as two stepped outlines over shared bins. */
function ClassHistogram({
  values,
  model,
  name,
}: {
  values: number[];
  model: ToyModel;
  name: string;
}) {
  const h = classHistogram(values, model.train.y);
  const outline = (counts: number[]) =>
    counts.flatMap((c, i): [number, number][] => [
      [h.edges[i]!, c],
      [h.edges[i + 1]!, c],
    ]);
  const top = Math.max(...h.counts.flat());
  return (
    <div className="min-w-0 space-y-2">
      <Plot
        title={`Histogram of the activation of ${name}, separately for the two classes`}
        x={[h.edges[0]!, h.edges.at(-1)!]}
        y={[0, top * 1.1]}
        height={220}
        xLabel="activation"
        yLabel="examples"
      >
        <Line points={outline(h.counts[0]!)} role="input" />
        <Line points={outline(h.counts[1]!)} role="output" style="dashed" />
      </Plot>
      <Legend
        items={[
          { label: 'label 0', role: 'input' },
          { label: 'label 1', role: 'output', style: 'dashed' },
        ]}
      />
      <ChartData
        caption={`Activation of ${name}, counted by bin and label.`}
        columns={['From', 'To', 'Label 0', 'Label 1']}
        rows={h.counts[0]!.map((c, i) => [h.edges[i]!, h.edges[i + 1]!, c, h.counts[1]![i]!])}
      />
    </div>
  );
}

function Activations({ config: c, set }: LabProps<Config>) {
  const model = useMemo(() => toyModel(c.network, c.weightSeed), [c.network, c.weightSeed]);
  const { mlp, train, featureNames } = model;
  const captured = useMemo(() => captureActivations(mlp, train.x), [mlp, train]);
  const example = Math.min(c.example, train.x.length - 1);
  const x = train.x[example]!;
  const output = mlp.layers.length;

  const wanted = parseUnit(c.unit);
  const unit =
    wanted.layer === 1 && wanted.unit >= 0 && wanted.unit < mlp.sizes[1]!
      ? wanted
      : { layer: 1, unit: 0 };
  const name = unitName(model, unit);
  const values = useMemo(() => unitValues(captured, unit), [captured, unit.layer, unit.unit]); // eslint-disable-line react-hooks/exhaustive-deps

  const layer = c.group === 'inputs' ? 0 : 1;
  const count = mlp.sizes[layer]!;
  const names = useMemo(
    () =>
      Array.from({ length: count }, (_, i) => (layer === 0 ? featureNames[i]! : `unit ${i + 1}`)),
    [count, layer, featureNames],
  );
  const columns = useMemo(
    () => Array.from({ length: count }, (_, i) => unitValues(captured, { layer, unit: i })),
    [captured, layer, count],
  );
  const matrix = useMemo(() => correlationMatrix(columns), [columns]);
  const first = Math.min(c.first, count - 1);
  const second = Math.min(c.second, count - 1);
  const a = columns[first]!;
  const b = columns[second]!;
  const r = matrix[first]![second]!;
  const together = coActivation(a, b);
  const removal = useMemo(
    () =>
      [first, second].map((i) => {
        const base = ablate(mlp, model.test, [], 'mean', train.x);
        const without = ablate(mlp, model.test, [{ layer, unit: i }], 'mean', train.x);
        return base.accuracy - without.accuracy;
      }),
    [mlp, model, train, layer, first, second],
  );

  const field = useMemo(
    () => (mlp.sizes[0] === 2 ? predictGrid(mlp, GRID, unit) : null),
    [mlp, unit.layer, unit.unit], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const z = captured[output]![example]![0]!;
  const [activeOp] = useActiveOp();

  usePublish(
    useMemo(() => {
      const tensors: NamedTensor[] = [
        {
          id: 'x',
          name: `example ${example + 1}`,
          shape: [x.length],
          axes: ['input'],
          data: x,
          role: 'input',
        },
        {
          id: 'h',
          name: 'hidden activations',
          shape: [mlp.sizes[1]!],
          axes: ['unit'],
          data: captured[1]![example]!,
          role: 'hidden',
          operationId: 'forward',
        },
        {
          id: 'r',
          name: 'correlation',
          shape: [count, count],
          axes: [c.group, c.group],
          data: matrix.flat(),
          operationId: 'correlation',
          rowLabels: names,
          colLabels: names,
          note: 'NaN marks an undefined correlation: one of the two never changes.',
        },
      ];
      return {
        symbols: { h: fmt(values[example]!, 3), r: Number.isNaN(r) ? 'undefined' : fmt(r, 3) },
        tensors,
      };
    }, [example, x, mlp, captured, count, c.group, matrix, names, values, r]),
  );

  const describe = (i: number) =>
    `Example ${i + 1}: ${exampleText(model, train.x[i]!)}; label ${train.y[i]}`;

  return (
    <LabLayout
      controls={
        <ControlGroup title="What to inspect">
          <Select
            label="Network"
            value={c.network}
            options={NETWORK_OPTIONS}
            onChange={(network) => set({ network, unit: '1:0', example: 0 })}
          />
          <WeightSeed value={c.weightSeed} onChange={(weightSeed) => set({ weightSeed })} />
          <NumberInput
            label={`Example, 1 to ${train.x.length}`}
            value={example + 1}
            min={1}
            max={train.x.length}
            integer
            onChange={(v) => set({ example: v - 1 })}
            className="w-32"
          />
          <Select
            label="Unit to profile"
            value={unitId(unit)}
            options={Array.from({ length: mlp.sizes[1]! }, (_, k) => ({
              value: `1:${k}`,
              label: `unit ${k + 1}`,
            }))}
            onChange={(u) => set({ unit: u })}
          />
        </ControlGroup>
      }
    >
      <StudyNote
        model={model}
        seed={c.weightSeed}
        limit="What its units respond to says nothing about units in other networks, and a different weight seed gives different units."
      />
      <Panel title="Every value for one example" ops={['forward']}>
        <p className="text-sm">
          {describe(example)}. The network gives probability{' '}
          <span className="text-output">{sigmoid(z).toFixed(3)}</span> to label 1.
        </p>
        <MatrixGrid
          label="Input values"
          role="input"
          data={[x]}
          colLabels={featureNames}
          rowLabels={['input']}
          domain={1}
        />
        <MatrixGrid
          label="Hidden unit activations, select one to profile it"
          data={[captured[1]![example]!]}
          colLabels={Array.from({ length: mlp.sizes[1]! }, (_, k) => `unit ${k + 1}`)}
          rowLabels={['hidden']}
          selected={[0, unit.unit]}
          onSelect={(_, k) => set({ unit: `1:${k}` })}
          highlight={() => activeOp === 'forward'}
        />
      </Panel>

      <Panel title={`Profile of ${name}`} ops={['profile']}>
        <div className={cx('grid items-start gap-5', field && '@lg:grid-cols-2')}>
          {field && (
            <div className="min-w-0 space-y-2">
              <DecisionBoundary
                title={`Activation of ${name} across the input plane`}
                field={field}
                nx={GRID.nx}
                ny={GRID.ny}
                extent={1.6}
                kind="activation"
                data={{ train: model.train as never, validation: { x: [], y: [] } }}
                maxSize={300}
              />
              <p className="text-sm text-muted">
                Teal is positive, grey negative, the line 0. Circles are label 0, triangles label 1.
              </p>
            </div>
          )}
          <ClassHistogram values={values} model={model} name={name} />
        </div>
        <div className="grid gap-4 @3xl:grid-cols-2">
          {(['highest', 'lowest'] as const).map((direction) => (
            <div key={direction} className="min-w-0 overflow-x-auto" tabIndex={0}>
              <table className="w-full font-mono text-sm tabular-nums">
                <caption className="pb-1 text-left font-sans">
                  Examples with the {direction} activation
                </caption>
                <thead className="font-sans">
                  <tr>
                    {['Example', ...featureNames, 'label', 'value'].map((h) => (
                      <th key={h} scope="col" className="px-1 text-right font-medium text-muted">
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {topExamples(values, 4, direction).map((t) => (
                    <tr key={t.index} className="border-t border-line">
                      <td className="px-1 py-1 text-right">
                        <button
                          type="button"
                          className="min-h-7 min-w-8 underline underline-offset-4"
                          aria-label={`Show example ${t.index + 1}`}
                          onClick={() => set({ example: t.index })}
                        >
                          {t.index + 1}
                        </button>
                      </td>
                      {train.x[t.index]!.map((v, i) => (
                        <td key={i} className="px-1 text-right">
                          {fmt(v, 1)}
                        </td>
                      ))}
                      <td className="px-1 text-right">{train.y[t.index]}</td>
                      <td className="px-1 text-right text-hidden">{fmt(t.value, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
        </div>
      </Panel>

      <Panel title="Which values move together" ops={['correlation']}>
        <Segmented
          label="Correlate"
          value={c.group}
          options={[
            { value: 'hidden', label: 'Hidden units' },
            { value: 'inputs', label: 'Inputs' },
          ]}
          onChange={(group) => set({ group, first: 0, second: group === 'inputs' ? 1 : 2 })}
        />
        <p className="text-sm">
          Pearson correlation over the {train.x.length} training examples. Select a cell to see the
          pair.
        </p>
        <MatrixGrid
          label="Correlation matrix"
          data={matrix}
          rowLabels={names}
          colLabels={names}
          domain={1}
          selected={[first, second]}
          onSelect={(i, j) => set({ first: i, second: j })}
          format={(v) => (Number.isNaN(v) ? 'none' : fmt(v, 2))}
        />
        <div className="grid items-start gap-5 @lg:grid-cols-2">
          <div className="min-w-0 space-y-2">
            <Plot
              title={`Scatter of ${names[first]} against ${names[second]}`}
              x={[Math.min(...a) - 0.05, Math.max(...a) + 0.05]}
              y={[Math.min(...b) - 0.05, Math.max(...b) + 0.05]}
              height={260}
              xLabel={names[first]}
              yLabel={names[second]}
            >
              {a.map((v, i) => (
                <Dot
                  key={i}
                  at={[v, b[i]!]}
                  role={train.y[i] ? 'output' : 'input'}
                  hollow={train.y[i] === 1}
                  r={3}
                />
              ))}
            </Plot>
            <p className="text-sm text-muted">Filled is label 0, hollow is label 1.</p>
          </div>
          <div className="min-w-0 space-y-3">
            <Readouts>
              <Readout label="Correlation r" value={Number.isNaN(r) ? 'undefined' : fmt(r, 3)} />
              <Readout label="Both above 0" value={percent(together.both)} />
            </Readouts>
            {Number.isNaN(r) && (
              <Callout tone="warning">
                Correlation is undefined here: one of the two has the same value on every example,
                so its standard deviation is 0 and the formula divides by zero. A ReLU unit that
                never fires does this.
              </Callout>
            )}
            <p className="text-sm">
              Accuracy lost on held-out examples when one is replaced by its mean: {names[first]}{' '}
              <strong>{percent(removal[0]!, 1)}</strong>, {names[second]}{' '}
              <strong>{percent(removal[1]!, 1)}</strong>.
            </p>
            <p className="text-sm">
              Correlated is not the same as doing the same job. Two values can move together while
              the network leans on one and hardly reads the other. Try signal and shadow under
              Inputs.
            </p>
          </div>
        </div>
      </Panel>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'activations',
  title: 'Inspect activations',
  summary: 'Record what every unit does over the data, and see which units move together.',
  config,
  Component: Activations,
  presets: [
    { id: 'rule', label: 'Five inputs', config: config.defaults },
    { id: 'plane', label: 'Two inputs', config: { network: 'plane', second: 3 } },
    {
      id: 'shadow',
      label: 'Signal and its shadow',
      config: { group: 'inputs', first: 0, second: 3 },
    },
    {
      id: 'dead',
      label: 'A unit silent on the data',
      config: { network: 'plane-relu', unit: '1:4', first: 0, second: 4 },
    },
  ],
  equations: activationEquations,
  code: [
    {
      language: 'steps',
      code: `
Run every example through the network and keep each unit's value  #@forward
For one unit, group its values by label and find the largest  #@profile
For each pair of units, subtract the means and compute Pearson's r  #@correlation`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (400, 5))
W, b = rng.normal(0, 0.8, (6, 5)), rng.normal(0, 0.3, 6)

H = np.tanh(X @ W.T + b)              #@forward
top = np.argsort(-H[:, 0])[:4]        #@profile
R = np.corrcoef(H, rowvar=False)      #@correlation
print(top, R.shape)`,
      note: 'Random weights, not the trained network, so the numbers differ from the lab.',
    },
  ],
  simplifications: [
    'A handful of units and inputs. Large models have thousands to millions of units, and a single unit often responds to several unrelated things.',
    'Profiles describe these examples only. Other inputs could drive a unit very differently.',
    'Correlation measures only how close two values come to a straight line.',
  ],
});
