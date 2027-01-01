# Inside the Model

Understand what happens inside the model: an interactive laboratory for the mathematics, tensors and
computation behind machine learning. Everything runs in the browser, and every number shown is computed
by the engine in `src/engine`.

Live at [model-inside.vercel.app](https://model-inside.vercel.app). A personal project by
[hongpenggg](https://hongpenggg.github.io).

## What is in it

- **Foundations:** vectors, matrices, derivatives, tensors, softmax.
- **Training:** neurons, backpropagation, eight loss functions, optimizers, and a network builder that
  trains in the browser.
- **Transformers:** attention, positions, the block and architecture, generation, KV cache, cost.
- **State-space models:** state evolution, discretization, selective scan, the Mamba block, duality.
- **Beyond:** Transformer and Mamba side by side, interpretability, a concept graph, six learning paths.

Models are small and mostly untrained. They show how the computation works, not how a production model
behaves.

## Run it

Requires Node 22.22 or later.

```bash
npm install
npm run dev
```

## Commands

| Command           | Purpose                                                    |
| ----------------- | ---------------------------------------------------------- |
| `npm run dev`     | Development server                                         |
| `npm run build`   | Type check and production build into `dist/`               |
| `npm run preview` | Serve the production build                                 |
| `npm test`        | Unit, numerical and component tests                        |
| `npm run e2e`     | Playwright journeys and accessibility checks (build first) |
| `npm run check`   | Formatting, lint, types, build and tests                   |

The first `npm run e2e` on a new machine needs `npx playwright install chromium`.

## How it is organised

`src/engine` holds pure numerics, `src/content` typed lessons and metadata, `src/labs` the interactive
experiments, `src/components` shared UI, and `src/app` the pages. See
[docs/AUTHORING.md](docs/AUTHORING.md) for adding a lesson or lab, and
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for status.

## Deployment

A static single-page application. `vercel.json` sets the build, the SPA rewrite and caching. Any static
host works if unknown paths are served `index.html`.

## Privacy

No accounts, analytics or server. Progress and saved experiments stay in the browser's local storage.

## Licence

GPL-3.0. See [LICENSE](LICENSE).
