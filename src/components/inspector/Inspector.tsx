import { useState } from 'react';
import type { EquationDefinition } from '@/content/types';
import type { AnyLab } from '@/labs/types';
import { Callout } from '../ui/misc';
import { Prose } from '../ui/Prose';
import { Tabs } from '../ui/Tabs';
import { CodePanel } from './CodePanel';
import { EquationBlock } from './EquationPanel';
import { TensorPanel } from './TensorPanel';

/** Math, tensor, code and detail views of one lab. Must be inside that lab's InspectorContext. */
export function Inspector({ lab, extra = [] }: { lab: AnyLab; extra?: EquationDefinition[] }) {
  const [tab, setTab] = useState('math');
  const equations = [
    ...lab.equations,
    ...extra.filter((e) => !lab.equations.some((l) => l.id === e.id)),
  ];
  return (
    <Tabs
      label={`Inspect ${lab.title}`}
      value={tab}
      onChange={setTab}
      tabs={[
        {
          id: 'math',
          label: 'Math',
          content: (
            <div className="space-y-8">
              {equations.map((e) => (
                <EquationBlock key={e.id} equation={e} />
              ))}
            </div>
          ),
        },
        { id: 'tensors', label: 'Tensors', content: <TensorPanel /> },
        { id: 'code', label: 'Code', content: <CodePanel samples={lab.code} /> },
        {
          id: 'details',
          label: 'Details',
          content: (
            <div className="space-y-4 text-sm">
              <p>{lab.summary}</p>
              {lab.notes && <Prose>{lab.notes}</Prose>}
              {lab.simplifications && (
                <Callout title="What this simplifies">
                  <ul className="list-disc space-y-1 pl-4">
                    {lab.simplifications.map((s) => (
                      <li key={s}>{s}</li>
                    ))}
                  </ul>
                </Callout>
              )}
            </div>
          ),
        },
      ]}
    />
  );
}
