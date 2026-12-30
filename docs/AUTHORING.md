# Authoring guide

How to add engine code, labs and lessons. The vectors topic is the reference example:
`src/labs/foundations/vector-geometry.lab.tsx`, `src/content/lessons/foundations/vectors.ts`,
`src/content/equations/vectors.ts`. Read those three files before writing anything.

## Layers

```text
engine/   pure TypeScript numerics. No React, DOM, Math.random or imports from other layers.
content/  typed lessons, equations, concepts, catalog. Data only.
components/ shared UI: controls, plots, inspector.
labs/     one file per lab: turns a configuration into engine calls and draws the results.
app/      routes and pages.
```

Labs, lessons, catalogs and concepts are discovered by file name. There is no registry to edit.

## Rules that are not negotiable

1. **The engine computes, the lab displays.** A component never repeats a formula or contains a
   hard-coded result. If a lab needs a number, add it to the engine and test it.
2. **No fake functionality.** Every control changes the computation or the view. No placeholders.
3. **Reproducible.** All randomness goes through `createRng(seed)`, with a `SeedControl` in the lab.
4. **Fail clearly.** Throw `EngineError` (via `assert`) with a message a learner can act on; `LabHost`
   shows it. Never let NaN or Infinity reach the screen unexplained.
5. **Disclose simplifications** in the lab's `simplifications`. Never claim a toy model is trained, that
   attention explains reasoning, or that asymptotic cost predicts speed.
6. **Do not mutate arguments.**

## Engine

- One folder per domain with an `index.ts` barrel and a `*.test.ts` beside the code.
- Return traces with every intermediate a learner should see, not only the final answer.
- Use the stable helpers in `engine/core` (`softmax`, `logSoftmax`, `logSumExp`, `sigmoid`, `softplus`).
- Tests need hand-calculable cases plus properties (shape, normalisation, symmetry). Every analytic
  gradient is compared with central finite differences.
- `noUncheckedIndexedAccess` is on. Use `at(xs, i)` or `.map`; do not use `any` or blanket `!` in source.

## Labs

`src/labs/<area>/<id>.lab.tsx` exports `lab = defineLab<Config>({...})`. The id equals the file name.

- Describe the configuration with `defineConfig` (`num`, `choice`, `bool`, `vec`, `mat`, `seed`, `text`,
  `custom`). It must be plain JSON. `LabHost` then supplies title, presets, Reset, Save and Copy link: do
  not build those yourself. Play position and selection are local `useState`, not configuration.
- The component gets `{ config, set }`. Compute with `useMemo`, send the same numbers to the inspector with
  `usePublish(useMemo(...))`, and draw.
- Lay out with `<LabLayout controls footer>`. Labs run from 320 px to 950 px wide: use container queries
  (`@md:`, `@2xl:`), not viewport breakpoints.
- `usePlayback(length)` + `<PlaybackControls>` steps through a precomputed trace. For long-running work
  use `useTicker`, which pauses in hidden tabs. Nothing animates until the user asks.
- Operation ids link the four views. The same id goes in `SymbolDefinition.operationId`,
  `NamedTensor.operationId`, `#@id` code markers, and in the lab through `useActiveOp()`.
- Code samples: `steps`, `numpy`, and `pytorch` where relevant. NumPy samples must run as written.

### Shared components

`@/components/controls`: ControlGroup, ParameterSlider (`log` for learning rates), NumberInput, TextInput,
Select, Segmented, Toggle, SeedControl, PlaybackControls.
`@/components/plot/Plot`: Plot, Line, Dot, Arrow, PlotLabel, DragHandle, Legend, ChartData, usePlot.
`@/components/plot/MatrixGrid`: heatmap, selectable or editable matrix.
`@/components/ui/*`: Button, Tabs, Tex, Prose, Callout, Readout(s), RoleTag, CopyButton.

Extend these when something is genuinely missing, without breaking existing callers.

## Colour and design

The interface is neutral. Colour marks a mathematical role and nothing else:
`input` blue, `param` violet, `hidden` teal, `grad` amber, `loss` rose, `output` green
(`roleColor(role)`, or classes such as `text-param`). Buttons, links, tabs and selection are neutral.

Never rely on colour alone: label directly, and vary line style or marker shape. When a chart compares
several series that share a role (optimizers, heads), distinguish them by line style and direct labels.
Every chart has a `title` and a `ChartData` table. No text under 14 px (`text-sm`).

Avoid: all-caps labels, eyebrow text above headings, middle-dot separators, arrows in link text, gradients,
drop shadows, cards inside cards, numbered markers on things that are not sequences.

## Lessons

`src/content/lessons/<area>/<slug>.ts` exports `lesson`. Add a `Topic` with the same slug to
`src/content/catalog/NN-area.ts` with `minutes` set.

- Three to six sections: intuition, then mathematics, then computation. Put deeper material in `advanced`.
- One idea per paragraph. Plain verbs, "you", concrete numbers. Define a term when it first appears.
  No hype, no "simply" or "just", no rhetorical questions as headings.
- At least one lab, one `tryThis` whose result you have actually checked, and two or three `checks`.
  Choice options should be similar in length, with the right answer not always in the same place.
- The same lab can appear in several sections with different `labConfig`. The first is open; later ones
  start closed behind a button. Prefer two or three uses at most.
- Architecture and research lessons need `references` (primary sources, each saying what it supports) and
  `lastReviewed`.
- `Prose` supports only the markup described in `src/components/ui/Prose.tsx`. Escape backslashes.

`src/content/content.test.tsx` verifies slugs, links, LaTeX, symbol definitions and code markers.

## Before you finish

```bash
npx prettier --write <your files>
npm run typecheck && npm run lint && npm test
```

To look at your work, start a dev server on your own port and capture both themes, wide and narrow:

```bash
npx vite --port 5201 --strictPort --bypass-lock
node scripts/screenshot.cjs http://localhost:5201 /tmp/shot dark 1440 1000 1 /learn/vectors
```
