# Implementation plan

Source: the product brief. Decisions made with the owner on 2026-12-30: "colour is meaning" visual
direction, one review checkpoint after Phase 1, deployment on Vercel.

**Status: all six phases are built. What is left is listed under Known limits.**

## Decisions and deviations

| Topic                | Decision                                     | Why                                                             |
| -------------------- | -------------------------------------------- | --------------------------------------------------------------- |
| Dependencies         | No D3, Motion or React Flow                  | Native SVG and Canvas cover every planned visualization         |
| TypeScript           | Pinned to 6.0                                | typescript-eslint does not support 7 yet                        |
| Accessibility checks | axe through Playwright, not an ESLint plugin | jsx-a11y does not support ESLint 10                             |
| Lab state            | JSON configuration held in the URL           | Refresh, share and save all use one validated format            |
| Python execution     | Not planned                                  | Optional in the brief; large download for little learning value |

## Phase 0: foundation

- [x] Repository audit, toolchain, strict TypeScript, lint, formatting
- [x] App shell, routes, responsive navigation, theme with persistence
- [x] Unit, component, end-to-end and accessibility test setup
- [x] CI workflow

## Phase 1: learning system and mathematical foundations

- [x] Lesson layout, equation, tensor, code and details inspector, playback, saved experiments
- [x] A1 vectors, A2 matrices and transformations, A3 matrix multiplication
- [x] A4 derivatives, A5 softmax, A6 tensors
- [x] Concepts and prerequisites
- [x] Checkpoint: owner review

## Phase 2: neural networks, losses, optimization

- [x] B1 perceptron, B2 activations, B3 forward pass, B4 autodiff, B5 training
- [x] C eight losses in one playground
- [x] D1 1-D descent, D2 surfaces, D3 learning rates, D4 optimizers, D5 further topics

## Phase 3: Transformer laboratory

- [x] E1 overview, E2 self-attention, E3 multi-head, E4 block, E5 positions, E6 feed-forward
- [x] E7 generation, E8 KV cache, E9 complexity, E10 FlashAttention

## Phase 4: state-space models and Mamba

- [x] F1 fundamentals, F2 state evolution, F3 selectivity, F4 block, F5 selective scan, F6 Mamba-2, F7 metadata

## Phase 5: comparison, interpretability, builder

- [x] G comparison, H interpretability, I network builder, J knowledge graph

## Phase 6: ecosystem and polish

- [x] Learning paths, exercises, progress, accessibility, performance, documentation, deployment

## Known limits

- Networks, vocabularies and weights are small and synthetic, and are labelled so where they appear.
- Work and memory comparisons count operations and bytes. They are not timings.
- The whole concept map is unreadably small on a phone when fitted; the list view is the default there.
- Browser tests run in Chromium only. Firefox and Safari have not been tested.

## Verification

Each phase ends with formatting, lint, types, unit and gradient checks, component tests, Playwright
journeys, axe in both themes, and a production build. `e2e/progress.spec.ts` also opens every page linked
from the index pages and fails on any console error. Attention and state-space code is also compared with
reference values from independent NumPy implementations. All 51 NumPy and 35 PyTorch
code samples were run once by hand (PyTorch 2.15, CPU); CI does not run them.
