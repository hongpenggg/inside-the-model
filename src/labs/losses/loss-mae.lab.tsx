import { maeEquations } from '@/content/equations/losses';
import { defineLab, type LabProps } from '../types';
import {
  regressionCode,
  regressionConfig,
  RegressionLab,
  regressionPresets,
  type RegressionConfig,
} from './RegressionLab';

const Mae = (props: LabProps<RegressionConfig>) => <RegressionLab kind="mae" {...props} />;

export const lab = defineLab<RegressionConfig>({
  id: 'loss-mae',
  title: 'Mean absolute error',
  summary: 'The same data as mean squared error, with an outlier weighed by both.',
  config: regressionConfig,
  Component: Mae,
  presets: regressionPresets,
  equations: maeEquations,
  code: regressionCode('mae'),
  simplifications: [
    'The predictions are moved by hand. In training they come from a model, and the gradient continues back into its weights.',
    'Losses are averaged over the examples. Some texts sum them or include a factor of one half, which rescales the gradient.',
  ],
});
