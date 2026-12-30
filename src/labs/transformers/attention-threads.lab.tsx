import { useMemo } from 'react';
import { ControlGroup, ParameterSlider } from '@/components/controls';
import { usePublish } from '@/components/inspector/store';
import { attentionEquation } from '@/content/equations/attention';
import { AttentionThreads, attentionToy } from './AttentionThreads';
import { choice, defineConfig, num } from '@/lib/config';
import { fmt, fmtVec } from '@/lib/format';
import { LabLayout } from '../LabHost';
import { defineLab, type LabProps } from '../types';

interface Config {
  query: string;
  temperature: number;
}
const TOKENS = attentionToy.tokens;

function AttentionGlance({ config: { query, temperature }, set }: LabProps<Config>) {
  const q = Math.max(0, TOKENS.indexOf(query));
  const trace = useMemo(() => attentionToy.compute(temperature), [temperature]);
  usePublish(
    useMemo(() => {
      const n = TOKENS.length;
      const seq = { rowLabels: TOKENS };
      const { Q, K, V } = attentionToy;
      const d = Q[0]?.length ?? 0;
      return {
        symbols: {
          Q: `row "${query}": ${fmtVec(Q[q] ?? [])}`,
          K: `shape [${n}, ${d}]`,
          V: `shape [${n}, ${d}]`,
          dk: `${trace.dk} (√ = ${fmt(Math.sqrt(trace.dk), 3)})`,
          weights: fmtVec(trace.weights[q] ?? []),
          out: fmtVec(trace.output[q] ?? []),
        },
        tensors: [
          {
            id: 'Q',
            name: 'Q',
            shape: [n, d],
            axes: ['token', 'feature'],
            data: Q.flat(),
            role: 'param' as const,
            ...seq,
          },
          {
            id: 'K',
            name: 'K',
            shape: [n, d],
            axes: ['token', 'feature'],
            data: K.flat(),
            role: 'param' as const,
            ...seq,
          },
          {
            id: 'V',
            name: 'V',
            shape: [n, d],
            axes: ['token', 'feature'],
            data: V.flat(),
            role: 'input' as const,
            ...seq,
          },
          {
            id: 'scores',
            name: 'Scores',
            shape: [n, n],
            axes: ['query token', 'key token'],
            data: trace.scaled.flat(),
            role: 'hidden' as const,
            operationId: 'scores',
            note: 'Q Kᵀ divided by √d_k.',
            ...seq,
            colLabels: TOKENS,
          },
          {
            id: 'weights',
            name: 'Weights',
            shape: [n, n],
            axes: ['query token', 'key token'],
            data: trace.weights.flat(),
            role: 'hidden' as const,
            operationId: 'weights',
            note: 'Each row sums to 1.',
            ...seq,
            colLabels: TOKENS,
          },
          {
            id: 'output',
            name: 'Output',
            shape: [n, d],
            axes: ['token', 'feature'],
            data: trace.output.flat(),
            role: 'output' as const,
            operationId: 'output',
            ...seq,
          },
        ],
      };
    }, [q, query, trace]),
  );
  return (
    <LabLayout
      controls={
        <ControlGroup title="Exploration">
          <ParameterSlider
            label="Temperature"
            value={temperature}
            min={0.1}
            max={5}
            log
            onChange={(v) => set({ temperature: v })}
            hint="Low values concentrate the weights. 1 is the standard formula."
          />
        </ControlGroup>
      }
    >
      <AttentionThreads
        selected={q}
        onSelect={(i) => set({ query: TOKENS[i] })}
        weights={trace.weights}
        output={trace.output}
      />
    </LabLayout>
  );
}

export const lab = defineLab<Config>({
  id: 'attention-threads',
  title: 'Attention at a glance',
  summary: 'One query token gathering information from every token in a short sentence.',
  config: defineConfig<Config>({
    query: choice(TOKENS, 'it'),
    temperature: num(1, { min: 0.1, max: 5 }),
  }),
  Component: AttentionGlance,
  equations: [attentionEquation],
  simplifications: [
    'The query, key and value vectors were written by hand. They do not come from a trained model, so the pattern says nothing about how a real model reads this sentence.',
    'One head, no batch dimension, no mask and no learned projections.',
    'Temperature is an exploration control. It is not part of the original attention formula.',
  ],
  code: [
    {
      language: 'steps',
      code: `
Compare the query with every key (dot product)  #@scores
Divide each score by the square root of d_k  #@scores
Turn the scores into weights that sum to 1  #@weights
Average the value vectors using those weights  #@output`,
    },
    {
      language: 'numpy',
      code: `
import numpy as np

def attention(Q, K, V):
    d_k = K.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)  #@scores
    scores -= scores.max(-1, keepdims=True)  # stable
    weights = np.exp(scores)  #@weights
    weights /= weights.sum(-1, keepdims=True)  #@weights
    return weights @ V  #@output`,
    },
    {
      language: 'pytorch',
      code: `
import torch.nn.functional as F

def attention(Q, K, V):
    # one fused call for all three steps
    return F.scaled_dot_product_attention(Q, K, V)  #@output`,
    },
  ],
});
