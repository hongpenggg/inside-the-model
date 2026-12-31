import { RoleTag, ROLE_LABEL } from '@/components/ui/misc';
import { Prose } from '@/components/ui/Prose';
import type { Role } from '@/content/types';
import { Page, PageHeader, useTitle } from '../page';

const ROLE_MEANING: Record<Role, string> = {
  input: 'Data going in: tokens, features, sequence values.',
  param: 'Anything that is set or learned: weights, learning rates, and most sliders.',
  hidden: 'What a model computes along the way: activations, scores, state.',
  grad: 'The direction and size of change that training asks for.',
  loss: 'How wrong the result is.',
  output: 'What comes out: predictions and results.',
};

export function AboutPage() {
  useTitle('About and method');
  return (
    <Page>
      <PageHeader title="About and method">
        <p>
          A laboratory for understanding machine learning from first principles: change something,
          watch the computation respond, and read the mathematics that explains it.
        </p>
      </PageHeader>
      <div className="space-y-12">
        <section>
          <h2 className="mb-3 text-xl">Colour is meaning</h2>
          <p className="mb-5 max-w-[68ch]">
            The interface is grey. A colour always marks a mathematical quantity, and it is the same
            colour in the picture, the equation, the tensor and the control.
          </p>
          <dl className="grid max-w-3xl gap-y-3 sm:grid-cols-[10rem_1fr]">
            {(Object.keys(ROLE_LABEL) as Role[]).map((r) => (
              <div key={r} className="contents">
                <dt>
                  <RoleTag role={r} />
                </dt>
                <dd>{ROLE_MEANING[r]}</dd>
              </div>
            ))}
          </dl>
        </section>
        <section>
          <h2 className="mb-3 text-xl">Where the numbers come from</h2>
          <Prose>{`
Every value shown is calculated in your browser by a small numerical engine written for this site. A picture never has its own copy of a calculation: it draws what the engine returned.

The engine is tested against values worked out by hand, against independent NumPy calculations, and, for gradients, against finite differences. Randomness always comes from a seed you can see and change, so the same settings give the same result.`}</Prose>
        </section>
        <section>
          <h2 className="mb-3 text-xl">What this site is not</h2>
          <Prose>{`
These are small models built to be inspected. They run in double precision on your processor, with a few tokens or a few dozen neurons, and their speed says nothing about real training or inference.

Where a lab simplifies something, its Details tab says so. Attention weights, attributions and similar pictures are measurements; none of them is an explanation of why a model does what it does.`}</Prose>
        </section>
      </div>
    </Page>
  );
}
