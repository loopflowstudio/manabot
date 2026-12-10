import fixture from '../../../managym/academy/fixtures/choice-navigation-v1.json' with { type: 'json' };
import type { ExperienceFrame } from '../src/lib/types';

type Positions = typeof fixture.positions;
export const navigation = fixture.positions as {
  [Family in keyof Positions]: Omit<Positions[Family], 'frame'> & { frame: ExperienceFrame };
};
