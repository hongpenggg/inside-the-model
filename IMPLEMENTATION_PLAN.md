# Implementation plan

Source: the product brief. Decisions made with the owner on 2026-12-30: "colour is meaning" visual
direction, one review checkpoint after Phase 1, deployment on Vercel.

**Status: Phase 1 complete, at the owner review checkpoint. Next: Phase 2.**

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
- [ ] **Checkpoint: owner review**

## Phase 2: neural networks, losses, optimization

- [ ] B1 perceptron, B2 activations, B3 forward pass, B4 autodiff, B5 training
- [ ] C eight losses in one playground
- [ ] D1 1-D descent, D2 surfaces, D3 learning rates, D4 optimizers, D5 further topics

## Phase 3: Transformer laboratory

- [ ] E1 overview, E2 self-attention, E3 multi-head, E4 block, E5 positions, E6 feed-forward
- [ ] E7 generation, E8 KV cache, E9 complexity, E10 FlashAttention

## Phase 4: state-space models and Mamba

- [ ] F1 fundamentals, F2 state evolution, F3 selectivity, F4 block, F5 selective scan, F6 Mamba-2, F7 metadata

## Phase 5: comparison, interpretability, builder

- [ ] G comparison, H interpretability, I network builder, J knowledge graph

## Phase 6: ecosystem and polish

- [ ] Learning paths, exercises, progress, accessibility, performance, documentation, deployment

## Verification

Each phase ends with formatting, lint, types, unit and gradient checks, component tests, Playwright
journeys, axe in both themes, and a production build. Attention and state-space code is also compared with
reference values from independent NumPy implementations.
