import { useMemo, type KeyboardEvent, type PointerEvent } from 'react';
import { ParameterSlider, PlaybackControls } from '@/components/controls';
import { useActiveOp, usePublish } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { Arrow, Legend, Line, Plot, PlotLabel, usePlot } from '@/components/plot/Plot';
import { Readout, roleColor } from '@/components/ui/misc';
import { infoNceEquations } from '@/content/equations/losses';
import type { Role } from '@/content/types';
import { at, range, linspace } from '@/engine/core';
import { fromAngle, infoNce, symmetricInfoNce } from '@/engine/losses';
import { defineConfig, num, vec } from '@/lib/config';
import { fmt } from '@/lib/format';
import { usePlayback } from '@/lib/hooks';
import { defineLab, type LabProps } from '../types';
import { ElementTable, LossCurve, LossLayout, tensor } from './common';

const N = 3;
const angles = (def: number[]) => vec(def, { min: -180, max: 180 });
interface Config {
  anchors: number[];
  positives: number[];
  temperature: number;
}
const config = defineConfig<Config>({
  anchors: angles([100, -20, -140]),
  positives: angles([60, 20, -110]),
  temperature: num(0.5, { min: 0.05, max: 2 }),
});

/** Keeps an angle within -180..180 degrees. */
const wrap = (d: number) => Math.round(((((d + 180) % 360) + 360) % 360) - 180);

/** A draggable point that stays on the unit circle. */
function AngleHandle({
  angle,
  onChange,
  label,
  text,
  role,
  square,
}: {
  angle: number;
  onChange: (degrees: number) => void;
  label: string;
  text: string;
  role: Role;
  square: boolean;
}) {
  const { x, y, locate } = usePlot();
  const [a, b] = fromAngle(angle);
  const onPointer = (e: PointerEvent<SVGGElement>) => {
    if (e.type === 'pointerdown') e.currentTarget.setPointerCapture?.(e.pointerId);
    else if (!e.currentTarget.hasPointerCapture?.(e.pointerId)) return;
    const [px, py] = locate(e);
    if (px !== 0 || py !== 0) onChange(wrap((Math.atan2(py, px) * 180) / Math.PI));
  };
  const onKeyDown = (e: KeyboardEvent) => {
    const k = e.shiftKey ? 30 : 5;
    const d = { ArrowLeft: k, ArrowUp: k, ArrowRight: -k, ArrowDown: -k }[e.key];
    if (d === undefined) return;
    e.preventDefault();
    onChange(wrap(angle + d));
  };
  const c = roleColor(role);
  return (
    <g
      role="slider"
      tabIndex={0}
      aria-label={label}
      aria-valuemin={-180}
      aria-valuemax={180}
      aria-valuenow={angle}
      aria-valuetext={`${angle} degrees`}
      transform={`translate(${x(a)},${y(b)})`}
      onKeyDown={onKeyDown}
      onPointerDown={onPointer}
      onPointerMove={onPointer}
      className="group cursor-grab touch-none outline-none active:cursor-grabbing"
    >
      <circle r={20} fill="transparent" />
      <circle
        r={14}
        fill={c}
        fillOpacity={0.2}
        className="group-focus-visible:stroke-text group-focus-visible:stroke-2"
      />
      {square ? (
        <rect
          x={-8}
          y={-8}
          width={16}
          height={16}
          fill="var(--surface)"
          stroke={c}
          strokeWidth={3}
        />
      ) : (
        <circle r={8.5} fill={c} stroke="var(--surface)" strokeWidth={2} />
      )}
      <text
        x={a >= 0 ? 17 : -17}
        y={b >= 0 ? -8 : 18}
        textAnchor={a >= 0 ? 'start' : 'end'}
        fontSize={16}
        fontWeight={600}
        fill={c}
        stroke="var(--surface)"
        strokeWidth={4}
        paintOrder="stroke"
      >
        {text}
      </text>
    </g>
  );
}

const circle = linspace(0, 360, 121).map(fromAngle);
const ids = range(N).map((i) => String(i + 1));

function InfoNceLab({ config: c, set }: LabProps<Config>) {
  const { anchors, positives, temperature } = c;
  const r = useMemo(() => {
    const a = anchors.map(fromAngle);
    const b = positives.map(fromAngle);
    return { a, b, ...infoNce(a, b, temperature), symmetric: symmetricInfoNce(a, b, temperature) };
  }, [anchors, positives, temperature]);
  const playback = usePlayback(N, { stepMs: 1800 });
  const row = playback.index;
  const [activeOp] = useActiveOp();
  const setAngle = (key: 'anchors' | 'positives', i: number, v: number) =>
    set({ [key]: c[key].map((x, j) => (j === i ? v : x)) });

  usePublish(
    useMemo(() => {
      const matrix = (id: string, name: string, data: number[][], role: Role, op: string) => ({
        id,
        name,
        shape: [data.length, at(data, 0).length],
        axes: ['anchor', id === 'similarity' || id === 'probs' ? 'positive' : 'dimension'],
        data: data.flat(),
        role,
        operationId: op,
      });
      return {
        symbols: {
          loss: fmt(r.value, 4),
          n: String(N),
          tau: fmt(temperature, 2),
          s: fmt(at(at(r.similarities, row), row), 3),
        },
        tensors: [
          matrix('anchors', 'Anchors', r.a, 'input', 'normalise'),
          matrix('positives', 'Positives', r.b, 'output', 'normalise'),
          matrix('similarity', 'Cosine similarities', r.similarities, 'hidden', 'similarity'),
          matrix('probs', 'Row softmax', r.probabilities, 'output', 'softmax'),
          tensor('losses', 'Per-example loss', r.perExample, 'loss', 'loss', ids, 'anchor'),
          matrix('grad', 'Gradient for anchors', r.gradAnchors, 'grad', 'loss'),
        ],
      };
    }, [r, temperature, row]),
  );

  // Arrows share one scale: the longest gradient is drawn 0.45 long, unless all are tiny.
  const longest = Math.max(...[...r.gradAnchors, ...r.gradPositives].map((g) => Math.hypot(...g)));
  const scale = 0.45 / Math.max(longest, 0.05);

  const grid = (title: string, data: number[][], role: Role, digits: number, op: string) => (
    <div className={activeOp === op ? 'rounded-md bg-raised' : undefined}>
      <p className="mb-1 text-sm font-semibold">{title}</p>
      <MatrixGrid
        label={title}
        data={data}
        role={role}
        digits={digits}
        domain={1}
        rowLabels={ids.map((i) => `a${i}`)}
        colLabels={ids.map((i) => `p${i}`)}
        highlight={(i) => i === row}
      />
    </div>
  );

  return (
    <LossLayout
      loss={r.value}
      lossHint="Mean over the 3 anchors"
      readouts={
        <>
          <Readout label="Symmetric variant" value={fmt(r.symmetric, 4)} />
          <Readout label="Guessing at random" value={fmt(Math.log(N), 4)} hint="ln 3" />
        </>
      }
      controls={
        <>
          <ParameterSlider
            label="Temperature"
            value={temperature}
            min={0.05}
            max={2}
            log
            onChange={(v) => set({ temperature: v })}
          />
          <p className="text-sm text-muted">
            Drag a point around the circle, or focus it and use the arrow keys (Shift for larger
            steps).
          </p>
        </>
      }
      picture={
        <div className="space-y-2">
          <Plot
            title="Anchor and positive embeddings on the unit circle"
            x={[-1.5, 1.5]}
            y={[-1.45, 1.45]}
            height={380}
            square
            origin
          >
            <Line points={circle} color="var(--line-strong)" width={1.5} />
            <Line
              points={[at(r.a, row), at(r.b, row)]}
              color="var(--text)"
              style="dotted"
              width={2}
            />
            {r.a.map((p, i) => {
              const g = at(r.gradAnchors, i);
              const h = at(r.gradPositives, i);
              const b = at(r.b, i);
              return (
                <g key={i}>
                  <Arrow
                    from={p}
                    to={[p[0] - at(g, 0) * scale, p[1] - at(g, 1) * scale]}
                    role="grad"
                  />
                  <Arrow
                    from={b}
                    to={[b[0] - at(h, 0) * scale, b[1] - at(h, 1) * scale]}
                    role="grad"
                    style="dashed"
                  />
                </g>
              );
            })}
            <PlotLabel at={[0, 0]} dx={-4} dy={5}>
              +
            </PlotLabel>
            {positives.map((deg, i) => (
              <AngleHandle
                key={i}
                angle={deg}
                role="output"
                square
                text={`p${i + 1}`}
                label={`Positive ${i + 1}, angle`}
                onChange={(v) => setAngle('positives', i, v)}
              />
            ))}
            {anchors.map((deg, i) => (
              <AngleHandle
                key={i}
                angle={deg}
                role="input"
                square={false}
                text={`a${i + 1}`}
                label={`Anchor ${i + 1}, angle`}
                onChange={(v) => setAngle('anchors', i, v)}
              />
            ))}
          </Plot>
          <Legend
            items={[
              { label: 'Anchors (circles)', role: 'input' },
              { label: 'Positives (squares)', role: 'output' },
              { label: 'Downhill direction of the loss (arrows rescaled)', role: 'grad' },
            ]}
          />
          <PlaybackControls
            playback={playback}
            unit="Anchor"
            describe={(i) =>
              `Anchor ${i + 1} gives its positive probability ${fmt(at(at(r.probabilities, i), i), 3)}, so its loss is ${fmt(at(r.perExample, i), 3)}.`
            }
          />
        </div>
      }
      table={
        <>
          <div className="flex flex-wrap gap-x-6 gap-y-3">
            {grid('Cosine similarity', r.similarities, 'hidden', 2, 'similarity')}
            {grid('Softmax over each row', r.probabilities, 'output', 3, 'softmax')}
          </div>
          <ElementTable
            caption="Per anchor"
            selected={row}
            onSelect={playback.seek}
            columns={[
              { header: 'p of positive', role: 'output', operationId: 'softmax' },
              { header: 'Loss', role: 'loss', operationId: 'loss' },
              { header: 'Contribution', role: 'loss' },
              { header: 'Gradient x, y', role: 'grad' },
            ]}
            rows={ids.map((id, i) => ({
              label: `a${id}`,
              cells: [
                fmt(at(at(r.probabilities, i), i), 4),
                fmt(at(r.perExample, i), 4),
                fmt(at(r.contributions, i), 4),
                at(r.gradAnchors, i)
                  .map((g) => fmt(g, 3))
                  .join(', '),
              ],
            }))}
          />
        </>
      }
      curve={
        <LossCurve
          heading={`Loss as positive ${row + 1} moves around the circle`}
          xLabel="angle in degrees"
          x={[-180, 180]}
          current={at(positives, row)}
          onMove={(v) => setAngle('positives', row, wrap(v))}
          moveLabel="Selected positive on the loss curve"
          step={1}
          series={[
            {
              label: 'Loss',
              role: 'loss',
              f: (v) =>
                infoNce(
                  r.a,
                  r.b.map((b, j) => (j === row ? fromAngle(v) : b)),
                  temperature,
                ).value,
            },
          ]}
        />
      }
    >
      <p className="max-w-[68ch] text-sm">
        Row i is a classification over the 3 positives with positive i as the correct answer, so the
        other 2 are negatives. This is one direction, from anchors to positives. The symmetric
        variant, used by CLIP, averages it with the direction from positives to anchors. Gradients
        are tangent to the circle, because changing an embedding’s length does not change a cosine.
      </p>
    </LossLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'loss-info-nce',
  title: 'InfoNCE contrastive loss',
  summary: 'Drag embeddings on a circle and see which positive each anchor picks.',
  config,
  Component: InfoNceLab,
  presets: [
    { id: 'near', label: 'Roughly matched', config: {} },
    { id: 'aligned', label: 'Aligned pairs', config: { positives: [100, -20, -140] } },
    { id: 'swapped', label: 'Two swapped', config: { positives: [-20, 100, -140] } },
    {
      id: 'collapsed',
      label: 'All collapsed',
      config: { anchors: [30, 30, 30], positives: [30, 30, 30] },
    },
  ],
  equations: infoNceEquations,
  code: [
    {
      language: 'steps',
      code: `
Scale every embedding to length 1  #@normalise
Take the cosine similarity of every anchor with every positive  #@similarity
Divide by the temperature and apply softmax to each row  #@softmax
Average minus the log of the diagonal entries  #@loss`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

deg = np.radians
a = np.array([[np.cos(t), np.sin(t)] for t in deg([100, -20, -140])])
b = np.array([[np.cos(t), np.sin(t)] for t in deg([60, 20, -110])])
tau = 0.5

a = a / np.linalg.norm(a, axis=1, keepdims=True)  #@normalise
b = b / np.linalg.norm(b, axis=1, keepdims=True)  #@normalise
s = a @ b.T / tau  # [N, N]  #@similarity
s = s - s.max(axis=1, keepdims=True)
log_p = s - np.log(np.exp(s).sum(axis=1, keepdims=True))  #@softmax
loss = -np.mean(np.diag(log_p))  #@loss`,
    },
    {
      language: 'pytorch',
      code: `
import torch
import torch.nn.functional as F

deg = torch.deg2rad(torch.tensor([[100.0, -20.0, -140.0], [60.0, 20.0, -110.0]]))
a, b = (torch.stack([d.cos(), d.sin()], dim=1) for d in deg)
tau = 0.5

logits = F.normalize(a, dim=1) @ F.normalize(b, dim=1).T / tau  #@similarity
loss = F.cross_entropy(logits, torch.arange(len(a)))  # diagonal is correct  #@loss`,
    },
  ],
  simplifications: [
    'Three pairs in two dimensions. Real batches have hundreds or thousands of pairs and far more dimensions.',
    'You move the embeddings by hand. In training they are the outputs of an encoder, and the gradient continues into its weights.',
  ],
});
