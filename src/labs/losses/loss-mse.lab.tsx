import { mseEquations } from '@/content/equations/losses';
import { defineLab, type LabProps } from '../types';
import {
  regressionCode,
  regressionConfig,
  RegressionLab,
  regressionPresets,
  type RegressionConfig,
} from './RegressionLab';

const Mse = (props: LabProps<RegressionConfig>) => <RegressionLab kind="mse" {...props} />;

export const lab = defineLab<RegressionConfig>({
  id: 'loss-mse',
  title: 'Mean squared error',
  summary: 'Move predictions and watch the squares whose areas make up the loss.',
  config: regressionConfig,
  Component: Mse,
  presets: regressionPresets,
  equations: mseEquations,
  code: regressionCode('mse'),
  simplifications: [
    'The predictions are moved by hand. In training they come from a model, and the gradient continues back into its weights.',
    'Losses are averaged over the examples. Some texts sum them or include a factor of one half, which rescales the gradient.',
  ],
});
