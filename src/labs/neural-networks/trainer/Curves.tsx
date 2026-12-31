import { memo } from 'react';
import { ChartData, Dot, Legend, Line, Plot } from '@/components/plot/Plot';
import { bestValidation, type EpochRecord } from '@/engine/training';
import { fmt } from '@/lib/format';

/** At most about 300 points per line, always keeping the first and the last. */
const thin = (history: readonly EpochRecord[]) => {
  const stride = Math.max(1, Math.ceil(history.length / 300));
  return history.filter((_, i) => i % stride === 0 || i === history.length - 1);
};

/** Loss and accuracy against epoch, training solid and validation dashed. */
export const Curves = memo(function Curves({
  history,
  running,
}: {
  history: readonly EpochRecord[];
  /** The table is left out while training, to keep redrawing cheap. */
  running: boolean;
}) {
  const shown = thin(history);
  const last = history.at(-1)!;
  const best = bestValidation(history);
  const x = [0, Math.max(10, last.epoch)] as const;
  const top = Math.max(0.8, ...shown.flatMap((r) => [r.train.loss, r.validation.loss])) * 1.05;
  return (
    <div className="space-y-2">
      <p className="text-sm font-semibold">Loss by epoch</p>
      <Legend
        items={[
          { label: 'Training', role: 'loss' },
          { label: 'Validation', role: 'loss', style: 'dashed' },
        ]}
      />
      <Plot
        title={`Loss by epoch. At epoch ${last.epoch}: training ${fmt(last.train.loss, 3)}, validation ${fmt(last.validation.loss, 3)}. Validation was lowest at epoch ${best.epoch}.`}
        x={x}
        y={[0, top]}
        height={190}
        xLabel="epoch"
      >
        <Line points={shown.map((r) => [r.epoch, r.train.loss] as const)} role="loss" />
        <Line
          points={shown.map((r) => [r.epoch, r.validation.loss] as const)}
          role="loss"
          style="dashed"
        />
        <Dot at={[best.epoch, best.validation.loss]} role="loss" hollow />
      </Plot>
      <p className="text-sm text-muted">
        The ring marks the lowest validation loss so far, {fmt(best.validation.loss, 3)} at epoch{' '}
        {best.epoch}.
      </p>
      <p className="text-sm font-semibold">Accuracy by epoch</p>
      <Plot
        title={`Accuracy by epoch. At epoch ${last.epoch}: training ${fmt(100 * last.train.accuracy, 0)} percent, validation ${fmt(100 * last.validation.accuracy, 0)} percent.`}
        x={x}
        y={[0, 1.05]}
        height={160}
        xLabel="epoch"
      >
        <Line points={shown.map((r) => [r.epoch, r.train.accuracy] as const)} role="output" />
        <Line
          points={shown.map((r) => [r.epoch, r.validation.accuracy] as const)}
          role="output"
          style="dashed"
        />
      </Plot>
      {!running && (
        <ChartData
          caption="Loss and accuracy at each epoch."
          columns={['Epoch', 'Train loss', 'Validation loss', 'Train acc.', 'Validation acc.']}
          rows={history.map((r) => [
            r.epoch,
            r.train.loss,
            r.validation.loss,
            r.train.accuracy,
            r.validation.accuracy,
          ])}
        />
      )}
    </div>
  );
});
