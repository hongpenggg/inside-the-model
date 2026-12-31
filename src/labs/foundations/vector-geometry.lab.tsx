import { useMemo } from 'react';
import { ControlGroup, NumberInput, Toggle } from '@/components/controls';
import { usePublish, type NamedTensor } from '@/components/inspector/store';
import { Arrow, DragHandle, Line, Plot, PlotLabel } from '@/components/plot/Plot';
import { Readout, Readouts } from '@/components/ui/misc';
import { dotAndCosineEquations } from '@/content/equations/vectors';
import { add, angleBetween, cosineSimilarity, dot, norm, project } from '@/engine/linear-algebra';
import { bool, defineConfig, vec } from '@/lib/config';
import { fmt, fmtVec } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';

const LIMIT = 5;
interface Config {
  a: number[];
  b: number[];
  showSum: boolean;
  showProjection: boolean;
}
const config = defineConfig<Config>({
  a: vec([3, 1], { min: -LIMIT, max: LIMIT }),
  b: vec([2, 3], { min: -LIMIT, max: LIMIT }),
  showSum: bool(false),
  showProjection: bool(true),
});

function describeAlignment(cos: number | null): string {
  if (cos === null)
    return 'One vector has zero length, so it has no direction and the angle is undefined.';
  if (cos > 0.999)
    return 'The vectors point the same way, so the dot product is as large as their lengths allow.';
  if (cos < -0.999)
    return 'The vectors point in opposite directions, so the dot product is as negative as possible.';
  if (Math.abs(cos) < 0.001)
    return 'The vectors are orthogonal: neither has any component along the other, so the dot product is 0.';
  return cos > 0
    ? 'The angle is under 90°, so the vectors partly agree and the dot product is positive.'
    : 'The angle is over 90°, so the vectors partly oppose and the dot product is negative.';
}

function VectorGeometry({ config: { a, b, showSum, showProjection }, set }: LabProps<Config>) {
  const pair = (v: number[]): [number, number] => [v[0] ?? 0, v[1] ?? 0];
  const [A, B] = [pair(a), pair(b)];
  const r = useMemo(
    () => ({
      dot: dot(a, b),
      normA: norm(a),
      normB: norm(b),
      cos: cosineSimilarity(a, b),
      angle: angleBetween(a, b),
      sum: add(a, b),
      projection: project(a, b),
    }),
    [a, b],
  );
  usePublish(
    useMemo(() => {
      const vector = (
        id: string,
        data: readonly number[],
        role: NamedTensor['role'],
        op?: string,
      ): NamedTensor => ({
        id,
        name: id,
        shape: [2],
        axes: ['component'],
        data,
        role,
        operationId: op,
        colLabels: ['x', 'y'],
      });
      return {
        symbols: {
          a: fmtVec(a),
          b: fmtVec(b),
          dot: fmt(r.dot),
          normA: fmt(r.normA),
          normB: fmt(r.normB),
          cos: r.cos === null ? 'undefined (zero vector)' : fmt(r.cos),
        },
        tensors: [
          vector('a', a, 'input'),
          vector('b', b, 'param'),
          {
            id: 'products',
            name: 'a * b',
            shape: [2],
            axes: ['component'],
            data: a.map((x, i) => x * (b[i] ?? 0)),
            role: 'hidden',
            operationId: 'dot',
            note: 'Element-wise products. Adding them gives the dot product.',
            colLabels: ['x', 'y'],
          },
          {
            id: 'dot',
            name: 'a · b',
            shape: [],
            axes: [],
            data: [r.dot],
            role: 'output',
            note: 'A scalar: the two vectors reduce to one number.',
          },
        ],
      };
    }, [a, b, r]),
  );
  const products = a.map((x, i) => `(${fmt(x, 1)} × ${fmt(b[i] ?? 0, 1)})`).join(' + ');
  const degrees = r.angle === null ? null : (r.angle * 180) / Math.PI;
  return (
    <LabLayout
      controls={
        <>
          <ControlGroup title="Coordinates">
            {(['a', 'b'] as const).map((k) => (
              <div key={k} className="grid grid-cols-2 gap-2">
                {[0, 1].map((i) => (
                  <NumberInput
                    key={i}
                    label={`${k}, ${i === 0 ? 'x' : 'y'}`}
                    value={(k === 'a' ? a : b)[i] ?? 0}
                    min={-LIMIT}
                    max={LIMIT}
                    onChange={(v) =>
                      set({ [k]: (k === 'a' ? a : b).map((x, j) => (j === i ? v : x)) })
                    }
                  />
                ))}
              </div>
            ))}
          </ControlGroup>
          <ControlGroup title="Show">
            <Toggle
              label="Projection of a onto b"
              checked={showProjection}
              onChange={(v) => set({ showProjection: v })}
            />
            <Toggle label="Sum a + b" checked={showSum} onChange={(v) => set({ showSum: v })} />
          </ControlGroup>
        </>
      }
      footer={
        <>
          <Readouts>
            <Readout label="Dot product" value={fmt(r.dot, 2)} role="output" />
            <Readout label="Length of a" value={fmt(r.normA, 2)} role="input" />
            <Readout label="Length of b" value={fmt(r.normB, 2)} role="param" />
            <Readout label="Angle" value={degrees === null ? 'undefined' : `${fmt(degrees, 1)}°`} />
            <Readout
              label="Cosine similarity"
              value={r.cos === null ? 'undefined' : fmt(r.cos, 3)}
            />
          </Readouts>
          <p className="font-mono text-sm">
            a · b = {products} = {fmt(r.dot, 2)}
          </p>
          <p className="max-w-[68ch]" aria-live="polite">
            {describeAlignment(r.cos)}
          </p>
        </>
      }
    >
      <Plot
        title={`Vectors a ${fmtVec(a)} and b ${fmtVec(b)} drawn from the origin`}
        x={[-5, 5]}
        y={[-5, 5]}
        height={400}
        square
        origin
      >
        {showSum && (
          <>
            <Line points={[A, pair(r.sum)]} role="param" style="dotted" />
            <Line points={[B, pair(r.sum)]} role="input" style="dotted" />
            <Arrow from={[0, 0]} to={pair(r.sum)} role="output" />
            <PlotLabel at={pair(r.sum)} role="output">
              a + b
            </PlotLabel>
          </>
        )}
        {showProjection && r.projection && (
          <>
            <Line points={[A, pair(r.projection)]} color="var(--muted)" style="dashed" width={2} />
            <Arrow from={[0, 0]} to={pair(r.projection)} role="hidden" width={13} opacity={0.5} />
          </>
        )}
        <Arrow from={[0, 0]} to={A} role="input" />
        <Arrow from={[0, 0]} to={B} role="param" />
        <PlotLabel at={A} role="input" dy={-14}>
          a
        </PlotLabel>
        <PlotLabel at={B} role="param" dy={-14}>
          b
        </PlotLabel>
        <DragHandle
          at={A}
          role="input"
          label="Tip of vector a"
          onMove={(p) => set({ a: p })}
          bounds={[-LIMIT, LIMIT, -LIMIT, LIMIT]}
        />
        <DragHandle
          at={B}
          role="param"
          label="Tip of vector b"
          onMove={(p) => set({ b: p })}
          bounds={[-LIMIT, LIMIT, -LIMIT, LIMIT]}
        />
      </Plot>
      <p className="text-sm text-muted">Drag either tip, or focus it and use the arrow keys.</p>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'vector-geometry',
  title: 'Vector geometry',
  summary: 'Two vectors in the plane, with their dot product, angle, projection and sum.',
  config,
  Component: VectorGeometry,
  presets: [
    { id: 'aligned', label: 'Aligned', config: { a: [2, 1], b: [4, 2] } },
    { id: 'orthogonal', label: 'Orthogonal', config: { a: [3, 1], b: [-1, 3] } },
    { id: 'opposed', label: 'Opposed', config: { a: [3, 1], b: [-3, -1] } },
    { id: 'zero', label: 'Zero vector', config: { a: [3, 1], b: [0, 0] } },
  ],
  equations: dotAndCosineEquations,
  code: [
    {
      language: 'steps',
      code: `
Multiply matching components of a and b  #@dot
Add the products to get the dot product  #@dot
Measure the length of each vector  #@norm
Divide the dot product by both lengths  #@cosine
If either length is 0, report "undefined"`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

a = np.array([3.0, 1.0])
b = np.array([2.0, 3.0])

dot = np.sum(a * b)              # same as a @ b  #@dot
norm_a = np.sqrt(np.sum(a**2))  #@norm
norm_b = np.sqrt(np.sum(b**2))  #@norm

if norm_a > 0 and norm_b > 0:
    cos = dot / (norm_a * norm_b)  #@cosine
    angle = np.degrees(np.arccos(cos))  #@cosine
    projection = (dot / norm_b**2) * b  # a onto b`,
    },
    {
      language: 'pytorch',
      code: `
import torch
import torch.nn.functional as F

a = torch.tensor([3.0, 1.0])
b = torch.tensor([2.0, 3.0])

dot = torch.dot(a, b)  #@dot
norms = a.norm() * b.norm()  #@norm
cos = F.cosine_similarity(a, b, dim=0)  # eps-guarded  #@cosine`,
    },
  ],
});
