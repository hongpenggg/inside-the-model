import { useMemo, useState } from 'react';
import { Link } from 'react-router';
import { ParameterSlider } from '@/components/controls';
import { ButtonLink } from '@/components/ui/Button';
import { MadeBy } from '@/components/ui/MadeBy';
import { learningPaths, playgrounds, topics } from '@/content';
import { CATEGORIES } from '@/content/types';
import { AttentionThreads, attentionToy } from '@/labs/transformers/AttentionThreads';
import { useTitle } from '../page';

const wrap = 'mx-auto w-full max-w-[90rem] px-4 sm:px-8';

export function HomePage() {
  useTitle();
  const [query, setQuery] = useState(4);
  const [temperature, setTemperature] = useState(1);
  const trace = useMemo(() => attentionToy.compute(temperature), [temperature]);
  const present = CATEGORIES.filter((c) => topics.some((t) => t.category === c));
  return (
    <>
      <section
        className={`${wrap} grid items-center gap-x-14 gap-y-12 py-12 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)] lg:py-20`}
      >
        <div>
          <h1 className="text-3xl font-extrabold tracking-[-0.03em]">
            Understand what happens inside the model.
          </h1>
          <p className="mt-6 max-w-[46ch] text-lg text-muted">
            Explore the mathematics, mechanisms and architectures behind modern machine learning.
            Follow every operation, inspect every tensor and experiment with the ideas yourself.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <ButtonLink to="/explore" variant="primary" size="md">
              Start exploring
            </ButtonLink>
            <ButtonLink to="/learn" size="md">
              Browse learning paths
            </ButtonLink>
          </div>
          <div className="mt-8">
            <MadeBy badge />
          </div>
        </div>
        <figure className="min-w-0">
          <AttentionThreads
            selected={query}
            onSelect={setQuery}
            weights={trace.weights}
            output={trace.output}
          />
          <figcaption className="mt-8 grid items-start gap-x-8 gap-y-4 border-t border-line pt-5 sm:grid-cols-2">
            <p className="text-sm text-muted">
              Self-attention, computed as you watch. Choose a word to see how much it draws from the
              others. The vectors are hand-written, not from a trained model.{' '}
              <Link to="/playground/attention" className="text-text underline underline-offset-4">
                Open it up
              </Link>
            </p>
            <ParameterSlider
              label="Temperature"
              value={temperature}
              min={0.1}
              max={5}
              log
              onChange={setTemperature}
            />
          </figcaption>
        </figure>
      </section>

      <section className="border-y border-line bg-surface">
        <div className={`${wrap} py-14`}>
          <h2 className="text-2xl">Pick up an instrument</h2>
          <ul className="mt-8 grid gap-x-12 md:grid-cols-2">
            {playgrounds.slice(0, 6).map((p) => (
              <li key={p.path} className="border-t border-line py-5">
                <Link to={p.path} className="group block">
                  <span className="text-lg font-bold group-hover:underline group-hover:underline-offset-4">
                    {p.title}
                  </span>
                  <span className="mt-1 block max-w-[52ch] text-muted">{p.summary}</span>
                </Link>
              </li>
            ))}
          </ul>
        </div>
      </section>

      <section className={`${wrap} grid gap-x-16 gap-y-14 py-16 lg:grid-cols-2`}>
        <div>
          <h2 className="text-2xl">Follow a path</h2>
          <p className="mt-3 max-w-[52ch] text-muted">
            New to this? Start with the first one. Nothing is locked.
          </p>
          <ul className="mt-6">
            {learningPaths.map((p) => (
              <li key={p.slug} className="border-t border-line py-4">
                <Link
                  to={`/learning-paths/${p.slug}`}
                  className="text-lg font-bold hover:underline hover:underline-offset-4"
                >
                  {p.title}
                </Link>
                <p className="max-w-[56ch] text-muted">{p.summary}</p>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h2 className="text-2xl">Browse by subject</h2>
          <p className="mt-3 max-w-[52ch] text-muted">Every topic lists what to know first.</p>
          <ul className="mt-6">
            {present.map((c) => {
              const n = topics.filter((t) => t.category === c).length;
              return (
                <li key={c} className="border-t border-line">
                  <Link
                    to={`/explore?category=${encodeURIComponent(c)}`}
                    className="flex min-h-14 items-center justify-between gap-4 text-lg font-bold hover:underline hover:underline-offset-4"
                  >
                    {c}
                    <span className="text-sm font-normal text-muted">
                      {n} {n === 1 ? 'topic' : 'topics'}
                    </span>
                  </Link>
                </li>
              );
            })}
          </ul>
        </div>
      </section>

      <section className="border-t border-line">
        <div className={`${wrap} py-16`}>
          <h2 className="max-w-[22ch] text-2xl">One operation, four ways to see it</h2>
          <p className="mt-3 max-w-[62ch] text-muted">
            Select part of an equation and the matching step lights up in the picture, the tensor
            and the code.
          </p>
          <dl className="mt-8 grid gap-x-10 gap-y-6 sm:grid-cols-2 lg:grid-cols-4">
            {[
              ['Intuition', 'What the mechanism does, drawn from the numbers it produces.'],
              ['Mathematics', 'The equation, with every symbol explained and its current value.'],
              ['Computation', 'The tensors: their shapes, axes and entries at each step.'],
              ['Code', 'The same steps in NumPy and PyTorch, line by line.'],
            ].map(([t, d]) => (
              <div key={t} className="border-t-2 border-line-strong pt-4">
                <dt className="text-lg font-bold">{t}</dt>
                <dd className="mt-1 text-muted">{d}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>
    </>
  );
}
