import { useMemo } from 'react';
import { ControlGroup, ParameterSlider, PlaybackControls, Select } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { DecisionBoundary } from '@/components/plot/DecisionBoundary';
import { usePlot } from '@/components/plot/Plot';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { featureVisualizationEquations } from '@/content/equations/interpretability';
import {
  ascend,
  captureActivations,
  nearestDistance,
  norm,
  randomStarts,
  topExamples,
  toyModel,
  unitModel,
  unitValues,
  type AscentStep,
} from '@/engine/interpretability';
import { predictGrid } from '@/engine/training';
import { choice, defineConfig, num, seed } from '@/lib/config';
import { fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { NETWORK_OPTIONS, Panel, StudyNote, unitName, WeightSeed } from './common';

interface Config {
  network: 'plane' | 'plane-relu';
  weightSeed: number;
  /** 0 to 5 are hidden units; 6 is the output logit. */
  unit: number;
  radius: number;
  starts: number;
  startSeed: number;
  stepSize: number;
}

const config = defineConfig<Config>({
  network: choice(['plane', 'plane-relu'], 'plane'),
  weightSeed: seed(1),
  unit: num(2, { min: 0, max: 6, integer: true }),
  radius: num(2, { min: 0.3, max: 4 }),
  starts: num(4, { min: 1, max: 6, integer: true }),
  startSeed: seed(3),
  stepSize: num(0.2, { min: 0.02, max: 0.6 }),
});

/** The limit circle and each path up to the current step. The letter marks where a path has got to. */
function Paths({ paths, step, radius }: { paths: AscentStep[][]; step: number; radius: number }) {
  const { x, y } = usePlot();
  const [activeOp] = useActiveOp();
  return (
    <g pointerEvents="none">
      <ellipse
        cx={x(0)}
        cy={y(0)}
        rx={Math.max(0, x(radius) - x(0))}
        ry={Math.max(0, y(0) - y(radius))}
        fill="none"
        stroke="var(--text)"
        strokeWidth={activeOp === 'project' ? 4 : 2}
        strokeDasharray="2 6"
      />
      {paths.map((path, k) => {
        const shown = path.slice(0, step + 1);
        const [first, last] = [shown[0]!, shown.at(-1)!];
        const at = (p: AscentStep) => `${x(p.x[0]!)},${y(p.x[1]!)}`;
        return (
          <g key={k}>
            <polyline
              points={shown.map(at).join(' ')}
              fill="none"
              stroke="var(--text)"
              strokeWidth={activeOp === 'step' || activeOp === 'gradient' ? 4 : 2}
            />
            <circle
              cx={x(first.x[0]!)}
              cy={y(first.x[1]!)}
              r={4}
              fill="var(--surface)"
              stroke="var(--text)"
              strokeWidth={2}
            />
            <circle cx={x(last.x[0]!)} cy={y(last.x[1]!)} r={9} fill="var(--text)" />
            <text
              x={x(last.x[0]!)}
              y={y(last.x[1]!)}
              dy="0.35em"
              textAnchor="middle"
              fontSize={14}
              fontWeight={700}
              fill="var(--surface)"
            >
              {'ABCDEF'[k]}
            </text>
          </g>
        );
      })}
    </g>
  );
}

function FeatureVisualization({ config: c, set }: LabProps<Config>) {
  const model = useMemo(() => toyModel(c.network, c.weightSeed), [c.network, c.weightSeed]);
  const { mlp, train } = model;
  const ref = useMemo(
    () => (c.unit === 6 ? { layer: 2, unit: 0 } : { layer: 1, unit: c.unit }),
    [c.unit],
  );
  const name = c.unit === 6 ? 'the output logit' : unitName(model, ref);
  const extent = Math.max(1.6, c.radius * 1.1);
  const grid = useMemo(
    () => ({ xDomain: [-extent, extent], yDomain: [-extent, extent], nx: 60, ny: 60 }) as const,
    [extent],
  );
  const field = useMemo(() => predictGrid(mlp, grid, ref), [mlp, grid, ref]);
  const runs = useMemo(() => {
    const f = unitModel(mlp, ref);
    return randomStarts(c.starts, 2, c.startSeed).map((s) =>
      ascend(f, s, { maxNorm: c.radius, stepSize: c.stepSize, steps: 60 }),
    );
  }, [mlp, ref, c.starts, c.startSeed, c.radius, c.stepSize]);
  const length = Math.max(...runs.map((r) => r.steps.length));
  // Starts at the end, so the whole path is visible; Play replays it from the beginning.
  const playback = usePlayback(length, { stepMs: 350, initial: 1000 });
  const step = playback.index;
  const at = runs.map((r) => r.steps[Math.min(step, r.steps.length - 1)]!);
  const best = at.reduce((a, b) => (b.value > a.value ? b : a));
  const values = useMemo(
    () => unitValues(captureActivations(mlp, train.x), ref),
    [mlp, train, ref],
  );
  const real = topExamples(values, 3);
  const top = real[0]!;
  const flat = runs.filter((r) => r.flat).length;

  usePublish(
    useMemo(
      () => ({
        symbols: {
          xt: `(${fmt(best.x[0]!, 2)}, ${fmt(best.x[1]!, 2)})`,
          s: String(c.stepSize),
          g: fmt(best.gradientNorm, 3),
        },
        tensors: [
          {
            id: 'x',
            name: 'best input so far',
            shape: [2],
            axes: ['input'],
            data: best.x,
            role: 'input' as const,
            operationId: 'step',
          },
        ],
      }),
      [best, c.stepSize],
    ),
  );

  return (
    <LabLayout
      controls={
        <>
          <ControlGroup title="Ascent">
            <Select
              label="Network"
              value={c.network}
              options={NETWORK_OPTIONS.filter((o) => o.value !== 'rule')}
              onChange={(network) => set({ network: network as Config['network'] })}
            />
            <Select
              label="Unit to maximise"
              value={String(c.unit)}
              options={Array.from({ length: 7 }, (_, k) => ({
                value: String(k),
                label: k === 6 ? 'output logit' : `unit ${k + 1}`,
              }))}
              onChange={(u) => set({ unit: Number(u) })}
            />
            <ParameterSlider
              label="Norm limit R"
              role="input"
              value={c.radius}
              min={0.3}
              max={4}
              step={0.1}
              digits={1}
              onChange={(v) => set({ radius: Number(v.toFixed(1)) })}
            />
            <ParameterSlider
              label="Step length"
              value={c.stepSize}
              min={0.02}
              max={0.6}
              step={0.02}
              onChange={(v) => set({ stepSize: Number(v.toFixed(2)) })}
            />
            <ParameterSlider
              label="Number of starts"
              role="input"
              value={c.starts}
              min={1}
              max={6}
              step={1}
              digits={0}
              onChange={(v) => set({ starts: Math.round(v) })}
            />
          </ControlGroup>
          <ControlGroup title="Seeds">
            <WeightSeed value={c.weightSeed} onChange={(weightSeed) => set({ weightSeed })} />
            <ParameterSlider
              label="Seed for the starting points"
              role="input"
              value={c.startSeed % 20}
              min={0}
              max={19}
              step={1}
              digits={0}
              onChange={(v) => set({ startSeed: Math.round(v) })}
            />
          </ControlGroup>
        </>
      }
    >
      <StudyNote
        model={model}
        seed={c.weightSeed}
        limit="An optimised input shows what would raise a unit, not what the unit meets in the data or how much the network relies on it."
      />
      <Panel title={`Climbing ${name}`} ops={['gradient', 'step', 'project']}>
        <DecisionBoundary
          title={`Response of ${name} over the input plane with ${c.starts} ascent paths inside a circle of radius ${fmt(c.radius, 1)}`}
          field={field}
          nx={grid.nx}
          ny={grid.ny}
          extent={extent}
          kind="activation"
          data={{ train: train as never, validation: { x: [], y: [] } }}
        >
          <Paths paths={runs.map((r) => r.steps)} step={step} radius={c.radius} />
        </DecisionBoundary>
        <p className="text-sm text-muted">
          Shading is the value of {name}: teal positive, grey negative, line 0. Lettered dots are
          optimised inputs, hollow dots their starts, the dotted circle the norm limit. Circles and
          triangles are training examples.
        </p>
        <PlaybackControls
          playback={playback}
          describe={(i) =>
            `After ${i} step${i === 1 ? '' : 's'}: the best path gives ${fmt(best.value, 3)}.`
          }
        />
      </Panel>
      {flat > 0 && (
        <Callout tone="warning">
          {flat === runs.length ? 'Every start' : `${flat} of ${runs.length} starts`} began where
          the gradient is exactly 0, so there is no direction to follow. A ReLU unit is flat
          wherever it is off, so it can be silent on all the data and still switch on far outside
          it, but a search that starts on the flat part never finds that out.
        </Callout>
      )}
      <Readouts>
        <Readout label="Best optimised value" value={fmt(best.value, 3)} role="hidden" />
        <Readout label="Largest on real data" value={fmt(top.value, 3)} role="hidden" />
        <Readout
          label="Optimised input to nearest example"
          value={fmt(nearestDistance(best.x, train.x), 2)}
          role="input"
        />
      </Readouts>
      <div className="grid gap-5 @xl:grid-cols-2">
        {[
          {
            caption: 'Optimised inputs',
            rows: at.map((p, k) => ({
              key: 'ABCDEF'[k]!,
              x: p.x,
              value: p.value,
              extra: fmt(nearestDistance(p.x, train.x), 2),
            })),
            first: 'path',
            last: 'to data',
          },
          {
            caption: 'Real examples that activate it most',
            rows: real.map((t) => ({
              key: String(t.index + 1),
              x: train.x[t.index]!,
              value: t.value,
              extra: String(train.y[t.index]),
            })),
            first: 'example',
            last: 'label',
          },
        ].map((t) => (
          <div key={t.caption} className="min-w-0 overflow-x-auto" tabIndex={0}>
            <table className="w-full font-mono text-sm tabular-nums">
              <caption className="pb-1 text-left font-sans font-semibold">{t.caption}</caption>
              <thead className="font-sans">
                <tr>
                  {[t.first, 'x₁', 'x₂', 'norm', 'value', t.last].map((h) => (
                    <th key={h} scope="col" className="px-1 text-right font-medium text-muted">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {t.rows.map((r) => (
                  <tr key={r.key} className="border-t border-line">
                    <th scope="row" className="px-1 py-1 text-right">
                      {r.key}
                    </th>
                    <td className="px-1 text-right">{fmt(r.x[0]!, 2)}</td>
                    <td className="px-1 text-right">{fmt(r.x[1]!, 2)}</td>
                    <td className="px-1 text-right">{fmt(norm(r.x), 2)}</td>
                    <td className="px-1 text-right text-hidden">{fmt(r.value, 3)}</td>
                    <td className="px-1 text-right">{r.extra}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ))}
      </div>
      <p className="text-sm">
        The data lie within about 1.3 of the origin. Raise the norm limit and the optimised inputs
        can move into regions that hold no data, where the network was never trained and its answer
        was never checked.
      </p>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'feature-visualization',
  title: 'Feature visualization',
  summary: 'Change the input, not the weights, until one unit is as large as it can be.',
  config,
  Component: FeatureVisualization,
  presets: [
    { id: 'unit', label: 'One hidden unit', config: config.defaults },
    { id: 'far', label: 'A loose norm limit', config: { radius: 4 } },
    { id: 'tight', label: 'A tight norm limit', config: { radius: 0.8 } },
    { id: 'flat', label: 'A unit with no slope', config: { network: 'plane-relu', unit: 4 } },
  ],
  equations: featureVisualizationEquations,
  code: [
    {
      language: 'steps',
      code: `
Pick a unit, a norm limit R and several starting inputs
Compute the gradient of the unit with respect to the input  #@gradient
Move a fixed length along that direction  #@step
If the input is longer than R, rescale it to length R  #@project
Keep the step if the unit went up; otherwise halve the length and try again`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

w, b, R = np.array([2.0, -1.0]), 0.3, 2.0
unit = lambda x: np.tanh(w @ x + b)

x, s = np.array([-0.5, 0.5]), 0.2
for _ in range(40):
    g = (1 - unit(x) ** 2) * w                     #@gradient
    new = x + s * g / np.linalg.norm(g)            #@step
    new *= min(1.0, R / np.linalg.norm(new))       #@project
    if unit(new) > unit(x):
        x = new
    else:
        s /= 2
print(x, unit(x))`,
      note: 'One hand-picked unit, not a unit of the trained network.',
    },
  ],
  simplifications: [
    'Two inputs, so the whole response can be drawn. For images this search needs extra penalties to produce readable pictures, and what comes out depends on them.',
    'Each path finds a high point near its start, not necessarily the highest one.',
  ],
});
