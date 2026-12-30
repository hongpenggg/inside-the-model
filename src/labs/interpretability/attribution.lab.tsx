import { useMemo } from 'react';
import { ControlGroup, NumberInput, ParameterSlider, Segmented } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { ChartData, Dot, Legend, Line, Plot } from '@/components/plot/Plot';
import { Callout, Readout, Readouts } from '@/components/ui/misc';
import { attributionEquations } from '@/content/equations/interpretability';
import {
  captureActivations,
  gradientTimesInput,
  integratedGradients,
  occlusion,
  outputModel,
  ruleGradient,
  ruleScore,
  toyModel,
  type Target,
} from '@/engine/interpretability';
import { mean } from '@/engine/core';
import { choice, defineConfig, num, seed } from '@/lib/config';
import { fmt } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';
import { exampleText, NETWORK_OPTIONS, Panel, SignedBars, StudyNote, WeightSeed } from './common';

interface Config {
  network: 'rule' | 'plane';
  weightSeed: number;
  example: number;
  target: Target;
  baseline: 'zero' | 'mean' | 'example';
  baselineExample: number;
  steps: number;
}

const config = defineConfig<Config>({
  network: choice(['rule', 'plane'], 'rule'),
  weightSeed: seed(1),
  example: num(71, { min: 0, max: 999, integer: true }),
  target: choice(['probability', 'logit'], 'probability'),
  baseline: choice(['zero', 'mean', 'example'], 'zero'),
  baselineExample: num(1, { min: 0, max: 999, integer: true }),
  steps: num(64, { min: 1, max: 256, integer: true }),
});

function Attribution({ config: c, set }: LabProps<Config>) {
  const model = useMemo(() => toyModel(c.network, c.weightSeed), [c.network, c.weightSeed]);
  const { mlp, train, test, featureNames } = model;
  const example = Math.min(c.example, test.x.length - 1);
  const other = Math.min(c.baselineExample, test.x.length - 1);
  const x = test.x[example]!;
  const baseline = useMemo(
    () =>
      c.baseline === 'zero'
        ? x.map(() => 0)
        : c.baseline === 'mean'
          ? x.map((_, i) => mean(captureActivations(mlp, train.x)[0]!.map((r) => r[i]!)))
          : test.x[other]!,
    [c.baseline, other, x, mlp, train, test],
  );
  const results = useMemo(() => {
    const f = outputModel(mlp, c.target);
    const ig = integratedGradients(f, x, baseline, c.steps);
    const gxi = gradientTimesInput(f, x);
    const occ = occlusion(f, x, baseline);
    const path = Array.from({ length: 101 }, (_, k): [number, number] => [
      k / 100,
      f.f(x.map((v, i) => baseline[i]! + (k / 100) * (v - baseline[i]!))),
    ]);
    return { ig, gxi, occ, path, fx: f.f(x), fb: f.f(baseline), grad: f.grad(x) };
  }, [mlp, c.target, x, baseline, c.steps]);
  const rule = useMemo(
    () =>
      c.network === 'rule'
        ? integratedGradients({ f: ruleScore, grad: ruleGradient }, x, baseline, c.steps)
        : null,
    [c.network, x, baseline, c.steps],
  );
  const { ig, gxi, occ, path, fx, fb } = results;
  const [activeOp] = useActiveOp();
  const output = c.target === 'probability' ? 'probability of label 1' : 'logit';
  const bars = (values: number[]) => values.map((value, i) => ({ name: featureNames[i]!, value }));
  const peak = Math.max(1e-12, ...[...ig.attributions, ...gxi, ...occ].map(Math.abs));
  const total = (v: number[]) => v.reduce((a, b) => a + b, 0);
  const saturated = c.target === 'probability' && (fx > 0.99 || fx < 0.01);

  usePublish(
    useMemo(
      () => ({
        symbols: {
          ig: ig.attributions.map((v) => fmt(v, 3)).join(', '),
          gxi: gxi.map((v) => fmt(v, 3)).join(', '),
          occ: occ.map((v) => fmt(v, 3)).join(', '),
          x: x.map((v) => fmt(v, 2)).join(', '),
          base: baseline.map((v) => fmt(v, 2)).join(', '),
        },
        tensors: [
          {
            id: 'x',
            name: 'input',
            shape: [x.length],
            axes: ['input'],
            data: x,
            role: 'input' as const,
          },
          {
            id: 'base',
            name: 'baseline',
            shape: [baseline.length],
            axes: ['input'],
            data: baseline,
            role: 'input' as const,
            operationId: 'baseline',
          },
          {
            id: 'ig',
            name: 'integrated gradients',
            shape: [x.length],
            axes: ['input'],
            data: ig.attributions,
            role: 'output' as const,
            operationId: 'integrate',
          },
          {
            id: 'grad',
            name: 'gradient at the input',
            shape: [x.length],
            axes: ['input'],
            data: results.grad,
            role: 'grad' as const,
            operationId: 'gradient',
          },
        ],
      }),
      [ig, gxi, occ, x, baseline, results],
    ),
  );

  return (
    <LabLayout
      controls={
        <>
          <ControlGroup title="What is explained">
            <Segmented
              label="Network"
              value={c.network}
              options={NETWORK_OPTIONS.filter((o) => o.value !== 'plane-relu').map((o) => ({
                value: o.value as Config['network'],
                label: o.value === 'rule' ? '5 inputs' : '2 inputs',
              }))}
              onChange={(network) => set({ network })}
            />
            <WeightSeed value={c.weightSeed} onChange={(weightSeed) => set({ weightSeed })} />
            <NumberInput
              label={`Held-out example, 1 to ${test.x.length}`}
              value={example + 1}
              min={1}
              max={test.x.length}
              integer
              onChange={(v) => set({ example: v - 1 })}
              className="w-32"
            />
            <Segmented
              label="Output"
              value={c.target}
              options={[
                { value: 'probability', label: 'Probability' },
                { value: 'logit', label: 'Logit' },
              ]}
              onChange={(target) => set({ target })}
            />
          </ControlGroup>
          <ControlGroup title="Reference">
            <Segmented
              label="Baseline"
              value={c.baseline}
              options={[
                { value: 'zero', label: 'Zero' },
                { value: 'mean', label: 'Mean' },
                { value: 'example', label: 'Example' },
              ]}
              onChange={(baseline) => set({ baseline })}
            />
            {c.baseline === 'example' && (
              <NumberInput
                label="Baseline example"
                value={other + 1}
                min={1}
                max={test.x.length}
                integer
                onChange={(v) => set({ baselineExample: v - 1 })}
                className="w-32"
              />
            )}
            <ParameterSlider
              label="Integration steps"
              value={c.steps}
              min={1}
              max={256}
              step={1}
              digits={0}
              onChange={(v) => set({ steps: Math.round(v) })}
            />
          </ControlGroup>
        </>
      }
    >
      <StudyNote
        model={model}
        seed={c.weightSeed}
        limit="Attributions describe this network at this input. They do not show how the labels were made, or that changing an input in the world would change the outcome."
      />
      <Panel title="The input and the baseline" ops={['baseline']}>
        <p className="text-sm">
          Input: {exampleText(model, x)}; label {test.y[example]}.
        </p>
        <p className="text-sm">Baseline: {exampleText(model, baseline)}.</p>
        <Readouts>
          <Readout label={`Output at the input`} value={fmt(fx, 4)} role="output" />
          <Readout label="Output at the baseline" value={fmt(fb, 4)} role="output" />
          <Readout label="Difference to explain" value={fmt(ig.difference, 4)} role="output" />
        </Readouts>
      </Panel>
      <p className="text-sm">
        The three charts share one scale and explain the {output}. Right is positive; left is
        negative and striped.
      </p>
      <div className="grid gap-5 @3xl:grid-cols-2">
        <Panel title="Integrated gradients" ops={['integrate', 'complete']}>
          <SignedBars label="Integrated gradients" items={bars(ig.attributions)} peak={peak} />
          <p className="text-sm">
            Sum {fmt(total(ig.attributions), 4)}; difference {fmt(ig.difference, 4)}; gap{' '}
            {Math.abs(ig.gap) < 1e-4 ? ig.gap.toExponential(1) : fmt(ig.gap, 4)} with {c.steps}{' '}
            steps. Completeness: the two should agree.
          </p>
        </Panel>
        <Panel title="Gradient times input" ops={['gradient']}>
          <SignedBars label="Gradient times input" items={bars(gxi)} peak={peak} role="grad" />
          <p className="text-sm">
            Sum {fmt(total(gxi), 4)}. Uses only the slope at the input and ignores the baseline
            chosen here.
          </p>
        </Panel>
        <Panel title="Occlusion" ops={['occlude']}>
          <SignedBars label="Occlusion" items={bars(occ)} peak={peak} />
          <p className="text-sm">
            Sum {fmt(total(occ), 4)}. One input at a time is set to its baseline. Inputs that act
            together are each credited with the whole joint effect, so the sum can overshoot.
          </p>
        </Panel>
        {rule ? (
          <Panel title="The rule that made the labels">
            <SignedBars
              label="Attribution of the generating rule"
              items={bars(rule.attributions)}
              role="param"
            />
            <p className="text-sm">
              Integrated gradients of signal + 2 × left × right from the same baseline, on its own
              scale. It is not the network’s output, so compare which inputs matter and their signs,
              not the sizes. The rule never reads shadow or noise.
            </p>
          </Panel>
        ) : (
          <Callout>
            This network has two inputs, both used by the rule that made its labels: distance from
            the centre.
          </Callout>
        )}
      </div>
      {saturated && (
        <Callout tone="warning">
          This output is saturated: it is within 0.01 of {fx > 0.5 ? '1' : '0'}, where the curve is
          almost flat. Gradient times input is near zero because the local slope is near zero, not
          because the inputs do not matter.
        </Callout>
      )}
      <Panel title="The path from the baseline to the input" ops={['integrate', 'gradient']}>
        <Plot
          title={`The ${output} along the straight line from the baseline to the input`}
          x={[0, 1]}
          y={[
            Math.min(...path.map((p) => p[1])) - 0.05 * Math.max(0.2, Math.abs(ig.difference)),
            Math.max(...path.map((p) => p[1])) + 0.05 * Math.max(0.2, Math.abs(ig.difference)),
          ]}
          height={220}
          xLabel="position α"
        >
          <Line points={path} role="output" width={activeOp === 'integrate' ? 4 : 2.5} />
          <Dot at={[0, fb]} role="input" />
          <Dot at={[1, fx]} role="output" />
        </Plot>
        <Legend items={[{ label: output, role: 'output' }]} />
        <p className="text-sm">
          At 0 is the baseline, at 1 the input. Integrated gradients adds up the slope along the
          whole curve. Gradient times input looks at the slope at the right-hand end only.
        </p>
        <ChartData
          caption={`The ${output} along the path.`}
          columns={['α', 'output']}
          rows={path}
          maxRows={21}
        />
      </Panel>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'attribution',
  title: 'Attribute an output to the inputs',
  summary: 'Compare integrated gradients, gradient times input and occlusion on one example.',
  config,
  Component: Attribution,
  presets: [
    { id: 'typical', label: 'A typical example', config: config.defaults },
    { id: 'saturated', label: 'Saturated output', config: { example: 15 } },
    { id: 'interaction', label: 'Two inputs that act together', config: { example: 47 } },
    { id: 'few', label: 'Too few steps', config: { example: 15, steps: 2 } },
    { id: 'mean', label: 'Mean baseline', config: { baseline: 'mean' } },
  ],
  equations: attributionEquations,
  code: [
    {
      language: 'steps',
      code: `
Choose an input x and a baseline x'  #@baseline
Gradient times input: multiply the gradient at x by x  #@gradient
Integrated gradients: average the gradient at m points between x' and x, times x - x'  #@integrate
Check that the attributions add up to F(x) - F(x')  #@complete
Occlusion: reset one input at a time to its baseline and measure the change  #@occlude`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

w = np.array([3.0, -2.0, 0.5])
F = lambda x: 1 / (1 + np.exp(-(x @ w)))
grad = lambda x: F(x) * (1 - F(x)) * w

x, base, m = np.array([2.0, -1.0, 1.0]), np.zeros(3), 64    #@baseline
gxi = grad(x) * x                                            #@gradient
alphas = (np.arange(m) + 0.5) / m
ig = (x - base) * np.mean([grad(base + a * (x - base)) for a in alphas], 0)  #@integrate
print(ig.sum(), F(x) - F(base))                              #@complete
occ = [F(x) - F(np.where(np.arange(3) == i, base, x)) for i in range(3)]  #@occlude
print(gxi, ig, occ)`,
      note: 'A single hand-picked unit in place of the trained network.',
    },
  ],
  simplifications: [
    'Two or five inputs. For images or text there are thousands, and the choice of baseline is harder.',
    'A straight path is one choice among many, and integrated gradients depends on it.',
    'No attribution method here says what would happen if an input changed in the real world.',
  ],
});
