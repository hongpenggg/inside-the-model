import { Minus, Plus, Trash2 } from 'lucide-react';
import { Button, IconButton } from '@/components/ui/Button';
import { NETWORK_LIMITS } from '@/engine/training';

/** Buttons lined up under the columns of the network diagram. */
export function ArchitectureEditor({
  hidden,
  onChange,
}: {
  hidden: readonly number[];
  onChange: (hidden: number[]) => void;
}) {
  const resize = (l: number, by: number) => onChange(hidden.map((n, k) => (k === l ? n + by : n)));
  return (
    <div className="space-y-3">
      <div
        className="grid items-start text-center text-sm"
        style={{ gridTemplateColumns: `repeat(${hidden.length + 2}, minmax(0, 1fr))` }}
      >
        <p className="text-muted">2 inputs</p>
        {hidden.map((n, l) => (
          <div
            key={l}
            role="group"
            aria-label={`Layer ${l + 1}`}
            className="flex flex-col items-center"
          >
            <IconButton
              label={`Add a unit to layer ${l + 1}`}
              disabled={n >= NETWORK_LIMITS.width}
              onClick={() => resize(l, 1)}
            >
              <Plus size={18} aria-hidden />
            </IconButton>
            <span className="font-mono tabular-nums">{n}</span>
            <IconButton
              label={`Remove a unit from layer ${l + 1}`}
              disabled={n <= 1}
              onClick={() => resize(l, -1)}
            >
              <Minus size={18} aria-hidden />
            </IconButton>
            <IconButton
              label={`Remove layer ${l + 1}`}
              onClick={() => onChange(hidden.filter((_, k) => k !== l))}
            >
              <Trash2 size={16} aria-hidden />
            </IconButton>
          </div>
        ))}
        <p className="text-muted">1 output</p>
      </div>
      <Button
        disabled={hidden.length >= NETWORK_LIMITS.layers}
        onClick={() => onChange([...hidden, 4])}
      >
        <Plus size={16} aria-hidden /> Add hidden layer
      </Button>
    </div>
  );
}
