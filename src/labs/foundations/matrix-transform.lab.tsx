import { useMemo, type SVGProps } from 'react';
import { NumberInput, Segmented } from '@/components/controls';
import { usePublish, type NamedTensor } from '@/components/inspector/store';
import { MatrixGrid } from '@/components/plot/MatrixGrid';
import { Arrow, DragHandle, Legend, Line, Plot, PlotLabel, usePlot } from '@/components/plot/Plot';
import { Callout, Readout } from '@/components/ui/misc';
import { matrixTransformEquations } from '@/content/equations/matrices';
import {
  collapse,
  det2,
  identity,
  inverse2,
  matmul,
  matvec,
  reflection,
  rotation,
  scaling,
  shear,
  transformGrid,
  transpose,
  unitSquareImage,
  type Point,
} from '@/engine/linear-algebra';
import { choice, defineConfig, mat, vec } from '@/lib/config';
import { fmt, fmtVec } from '@/lib/format';
import { useWidth } from '@/lib/hooks';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';

const ENTRY = 3;
const REACH = 4;
const EXTENT = 10;

interface Config {
  w: number[][];
  v: number[][];
  mode: 'w' | 'vw' | 'wv';
  x: number[];
}
const config = defineConfig<Config>({
  w: mat(
    [
      [2, 1],
      [0, 1],
    ],
    { min: -ENTRY, max: ENTRY },
  ),
  v: mat(rotation(Math.PI / 2), { min: -ENTRY, max: ENTRY }),
  mode: choice(['w', 'vw', 'wv'], 'w'),
  x: vec([1, 2], { min: -REACH, max: REACH }),
});

function Polygon({
  points,
  ...style
}: { points: Point[] } & Omit<SVGProps<SVGPolygonElement>, 'points'>) {
  const { x, y } = usePlot();
  return <polygon points={points.map(([a, b]) => `${x(a)},${y(b)}`).join(' ')} {...style} />;
}

/** Labels whose anchors nearly coincide are merged, so they never print on top of each other. */
function mergeLabels(items: { at: Point; text: string }[]) {
  const merged: { at: Point; text: string }[] = [];
  for (const item of items) {
    const near = merged.find((m) => Math.hypot(m.at[0] - item.at[0], m.at[1] - item.at[1]) < 0.35);
    if (near) near.text += ` = ${item.text}`;
    else merged.push({ ...item });
  }
  return merged;
}

const show = (m: readonly (readonly number[])[]) =>
  m.every((r) => r.every(Number.isInteger)) ? 0 : 2;

/** Whole numbers are shown without decimals, which keeps the headline results short. */
const compact = (v: readonly number[]) => fmtVec(v, v.every(Number.isInteger) ? 0 : 2);

function describe(det: number, singular: boolean): string {
  if (singular)
    return 'The determinant is 0: the unit square is flattened and the whole plane lands on a line or a point. Different inputs share the same output, so no matrix can undo this one.';
  const area = `Areas are multiplied by ${fmt(Math.abs(det), 2)}`;
  return det < 0
    ? `${area}, and the negative sign means the plane has been flipped over.`
    : `${area}, and the plane keeps its orientation.`;
}

function Matrices({ label, data }: { label: string; data: readonly (readonly number[])[] }) {
  return (
    <div className="min-w-0">
      <p className="mb-1 text-sm text-muted">{label}</p>
      <MatrixGrid label={label} data={data} role="param" digits={show(data)} />
    </div>
  );
}

function MatrixTransform({ config: { w, v, mode, x }, set }: LabProps<Config>) {
  const composed = mode !== 'w';
  const r = useMemo(() => {
    const vw = matmul(v, w);
    const wv = matmul(w, v);
    const m = mode === 'vw' ? vw : mode === 'wv' ? wv : w;
    const inverse = inverse2(m);
    return {
      m,
      vw,
      wv,
      y: matvec(m, x),
      det: det2(m),
      inverse,
      transpose: transpose(m),
      grid: transformGrid(m, EXTENT),
      square: unitSquareImage(m),
      columns: transpose(m),
    };
  }, [w, v, mode, x]);
  const name = mode === 'vw' ? 'VW' : mode === 'wv' ? 'WV' : 'W';
  const singular = r.inverse === null;
  const X: Point = [x[0] ?? 0, x[1] ?? 0];
  const Y: Point = [r.y[0] ?? 0, r.y[1] ?? 0];
  const col = (j: number): Point => [r.columns[j]?.[0] ?? 0, r.columns[j]?.[1] ?? 0];
  const [C1, C2] = [col(0), col(1)];

  usePublish(
    useMemo(() => {
      const tensor = (
        id: string,
        label: string,
        data: readonly (readonly number[])[],
        role: NamedTensor['role'],
        operationId?: string,
        note?: string,
      ): NamedTensor => ({
        id,
        name: label,
        shape: [data.length, data[0]?.length ?? 0],
        axes: ['row', 'column'],
        data: data.flat(),
        role,
        operationId,
        note,
      });
      const [[a, b], [c, d]] = r.m as [[number, number], [number, number]];
      return {
        symbols: {
          w: `[${fmtVec(w[0] ?? [])}, ${fmtVec(w[1] ?? [])}]`,
          v: `[${fmtVec(v[0] ?? [])}, ${fmtVec(v[1] ?? [])}]`,
          m: `[${r.m.map((row) => fmtVec(row)).join(', ')}]`,
          x: fmtVec(x),
          x1: fmt(x[0] ?? 0),
          x2: fmt(x[1] ?? 0),
          c1: fmtVec(r.columns[0] ?? []),
          c2: fmtVec(r.columns[1] ?? []),
          y: fmtVec(r.y),
          a: fmt(a),
          b: fmt(b),
          c: fmt(c),
          d: fmt(d),
          det: fmt(r.det),
          inv: r.inverse ? `[${r.inverse.map((row) => fmtVec(row)).join(', ')}]` : 'does not exist',
          vw: `[${r.vw.map((row) => fmtVec(row)).join(', ')}]`,
        },
        tensors: [
          tensor('w', 'W', w, 'param', 'transform'),
          ...(mode === 'w'
            ? []
            : [
                tensor('v', 'V', v, 'param'),
                tensor('m', name, r.m, 'param', 'compose', 'The one matrix with both effects.'),
              ]),
          {
            id: 'x',
            name: 'x',
            shape: [2],
            axes: ['component'],
            data: x,
            role: 'input',
          },
          {
            id: 'y',
            name: 'y',
            shape: [2],
            axes: ['component'],
            data: r.y,
            role: 'output',
            operationId: 'transform',
          },
          tensor('transpose', `transpose of ${name}`, r.transpose, 'param', 'transpose'),
          ...(r.inverse
            ? [tensor('inverse', `inverse of ${name}`, r.inverse, 'output', 'inverse')]
            : []),
        ],
      };
    }, [w, v, mode, x, r, name]),
  );

  const labels = mergeLabels([
    { at: C1, text: mode === 'w' ? 'We₁' : `${name}e₁` },
    { at: C2, text: mode === 'w' ? 'We₂' : `${name}e₂` },
    { at: X, text: 'x' },
    { at: Y, text: 'y' },
  ]);
  // A drawing no taller than it is wide keeps at least −5 to 5 visible across on narrow screens.
  const [frame, width] = useWidth<HTMLDivElement>();
  const height = Math.min(420, Math.max(240, width - 12));
  // Half the visible x range, using the plot's margins (68 px across, 56 px down).
  const reachX = (5 * (width - 68)) / (height - 56);
  const offscreen = Math.abs(Y[1]) > 5 || Math.abs(Y[0]) > reachX;
  const editor = (key: 'w' | 'v', data: number[][]) => (
    <div>
      <p className="mb-1 text-sm font-semibold">Matrix {key.toUpperCase()}</p>
      <MatrixGrid
        label={`Matrix ${key.toUpperCase()}`}
        data={data}
        role="param"
        min={-ENTRY}
        max={ENTRY}
        onEdit={(i, j, value) =>
          set({
            [key]: data.map((row, a) => row.map((n, b) => (a === i && b === j ? value : n))),
          })
        }
      />
    </div>
  );
  const same = JSON.stringify(r.vw) === JSON.stringify(r.wv);

  return (
    <LabLayout
      controls={
        <>
          {editor('w', w)}
          <Segmented
            label="Apply"
            value={mode}
            onChange={(value) => set({ mode: value })}
            options={[
              { value: 'w', label: 'W' },
              { value: 'vw', label: 'W then V' },
              { value: 'wv', label: 'V then W' },
            ]}
          />
          {composed && editor('v', v)}
          <div className="grid grid-cols-2 gap-2">
            {[0, 1].map((i) => (
              <NumberInput
                key={i}
                label={`x, component ${i + 1}`}
                value={x[i] ?? 0}
                min={-REACH}
                max={REACH}
                onChange={(value) => set({ x: x.map((n, j) => (j === i ? value : n)) })}
              />
            ))}
          </div>
        </>
      }
      footer={
        <>
          <dl className="grid grid-cols-1 gap-x-6 gap-y-3 @md:grid-cols-3">
            <Readout label="Input x" value={compact(x)} role="input" />
            <Readout label={`Output y = ${name}x`} value={compact(r.y)} role="output" />
            <Readout label={`Determinant of ${name}`} value={fmt(r.det, 2)} />
          </dl>
          <p className="max-w-[68ch]" aria-live="polite">
            {describe(r.det, singular)}
          </p>
          <div className="flex flex-wrap gap-x-8 gap-y-4">
            <Matrices label={`Transpose of ${name}`} data={r.transpose} />
            {r.inverse ? (
              <Matrices label={`Inverse of ${name}`} data={r.inverse} />
            ) : (
              <Callout title={`${name} has no inverse`}>
                Its two columns lie on one line, so information is lost.
              </Callout>
            )}
          </div>
          {composed && (
            <div className="space-y-2">
              <div className="flex flex-wrap gap-x-8 gap-y-4">
                <Matrices label="VW: W acts first" data={r.vw} />
                <Matrices label="WV: V acts first" data={r.wv} />
              </div>
              <p className="max-w-[68ch] text-sm">
                {same
                  ? 'These two matrices happen to commute, so the order makes no difference here.'
                  : 'The two products differ, so the order of the transformations matters.'}
              </p>
            </div>
          )}
        </>
      }
    >
      <div ref={frame}>
        <Plot
          title={`The plane transformed by ${name}. x ${fmtVec(x)} lands on y ${fmtVec(r.y)}`}
          x={[-5, 5]}
          y={[-5, 5]}
          height={height}
          square
          origin
        >
          {r.grid.map((points, i) => (
            <Line key={i} points={points} role="param" width={1} opacity={0.35} />
          ))}
          <Polygon
            points={r.square}
            fill="var(--param)"
            fillOpacity={0.2}
            stroke="var(--param)"
            strokeWidth={1.5}
          />
          <Polygon
            points={unitSquareImage(identity(2))}
            fill="none"
            stroke="var(--text)"
            strokeWidth={1.5}
            strokeDasharray="4 4"
          />
          <Arrow from={[0, 0]} to={C1} role="param" />
          <Arrow from={[0, 0]} to={C2} role="param" />
          <Line points={[X, Y]} color="var(--muted)" style="dotted" width={2} />
          <Arrow from={[0, 0]} to={Y} role="output" />
          <DragHandle
            at={X}
            role="input"
            label="Input point x"
            onMove={(p) => set({ x: p })}
            bounds={[-REACH, REACH, -REACH, REACH]}
          />
          {labels.map((l) => (
            <PlotLabel
              key={l.text}
              at={l.at}
              // Left of the y axis the label goes on the left, so neighbouring labels stay apart.
              dx={l.at[0] < 0 ? -8 - 9 * l.text.length : 10}
              dy={l.at[1] < 0 ? 22 : -12}
            >
              {l.text}
            </PlotLabel>
          ))}
        </Plot>
      </div>
      <Legend
        items={[
          { label: `grid and columns of ${name}`, role: 'param' },
          { label: 'unit square before', color: 'var(--text)', style: 'dashed' },
          { label: 'output y', role: 'output' },
          { label: 'from x to y', style: 'dotted' },
        ]}
      />
      <p className="text-sm text-muted">
        Drag the blue point x, or focus it and use the arrow keys.
        {offscreen && ' The output y is currently outside the drawing.'}
      </p>
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'matrix-transform',
  title: 'Matrix transformations',
  summary: 'What a 2×2 matrix does to the plane, a point and the unit square.',
  config,
  Component: MatrixTransform,
  presets: [
    { id: 'identity', label: 'Identity', config: { w: identity(2) } },
    { id: 'rotation', label: 'Rotate 45°', config: { w: rotation(Math.PI / 4) } },
    { id: 'scaling', label: 'Scale', config: { w: scaling(2, 0.5) } },
    { id: 'reflection', label: 'Reflect', config: { w: reflection('x') } },
    { id: 'shear', label: 'Shear', config: { w: shear(1) } },
    { id: 'singular', label: 'Collapse', config: { w: collapse() } },
    {
      id: 'compose',
      label: 'Shear and rotate',
      config: { w: shear(1), v: rotation(Math.PI / 2), mode: 'vw' },
    },
  ],
  equations: matrixTransformEquations,
  code: [
    {
      language: 'steps',
      code: `
Send each basis vector to the matching column of W  #@transform
Mix those columns using the components of x to get y  #@transform
To apply W and then V, multiply V by W  #@compose
Compute ad - bc, the determinant  #@det
If it is not 0, divide the rearranged entries by it  #@inverse
Swap rows and columns to get the transpose  #@transpose`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

W = np.array([[2.0, 1.0], [0.0, 1.0]])
V = np.array([[0.0, -1.0], [1.0, 0.0]])
x = np.array([1.0, 2.0])

y = W @ x  #@transform
composed = V @ W  # W first, then V  #@compose
det = W[0, 0] * W[1, 1] - W[0, 1] * W[1, 0]  #@det

if not np.isclose(det, 0.0):
    inverse = np.linalg.inv(W)  #@inverse
transposed = W.T  #@transpose`,
    },
    {
      language: 'pytorch',
      code: `
import torch

W = torch.tensor([[2.0, 1.0], [0.0, 1.0]])
V = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
x = torch.tensor([1.0, 2.0])

y = W @ x  #@transform
composed = V @ W  #@compose
det = torch.linalg.det(W)  #@det
inverse = torch.linalg.inv(W)  # raises if W is singular  #@inverse
transposed = W.T  #@transpose`,
    },
  ],
  simplifications: [
    'The plane has two dimensions. Weight matrices in real models map between spaces with hundreds or thousands.',
    'A neural network layer usually adds a bias and applies a nonlinear function after the matrix. Neither is included.',
    'A determinant that is tiny compared with the entries is treated as 0.',
  ],
});
