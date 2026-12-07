import { readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';

import type { PaymentPreview } from '$lib/payment-preview';
import type { ExperienceFrame } from '$lib/types';
import { payLabel, paymentPlan, poolSymbols } from './payment';

const fixture = JSON.parse(readFileSync(new URL('../../../../../managym/academy/fixtures/choice-navigation-v1.json', import.meta.url), 'utf8')) as {
  positions: Record<string, { frame: ExperienceFrame }>;
};
const pay = fixture.positions.PAY_OR_NOT.frame;
const lands = (name: string) => pay.projection.agent.battlefield.filter(permanent => permanent.name === name).map(permanent => permanent.id);
const [plains, secondPlains, thirdPlains] = lands('Plains');
const [forest] = lands('Forest');

function preview(state: PaymentPreview['state'], sources: [number, number[]][], pool: number[] = [0, 0, 0, 0, 0, 0]): PaymentPreview {
  return {
    state, explanation: '', cost: '{1}{G}',
    sources: sources.map(([id, amounts]) => ({ source: { kind: 'object', id: { entity: id, incarnation: 2 } }, label: 'Land', output: { amounts, classes: [] } })),
    pool_after_production: { amounts: pool, classes: [] }, pool_after_spending: null,
  };
}

describe('paymentPlan', () => {
  it('marks each land the payer would tap with its order and output', () => {
    const plan = paymentPlan(preview('exact', [[plains, [1, 0, 0, 0, 0, 0]], [forest, [0, 0, 0, 0, 1, 0]]]), pay)!;
    expect([...plan.sources]).toEqual([[plains, { order: 1, output: '{W}' }], [forest, { order: 2, output: '{G}' }]]);
    expect(plan.names).toEqual(['Plains', 'Forest']);
    expect(payLabel('{1}{G}', plan, null)).toBe('Auto pay {1}{G} · Plains, Forest');
  });

  it('counts repeated sources on the button', () => {
    const plan = paymentPlan(preview('exact', [[forest, [0, 0, 0, 0, 1, 0]], ...[plains, secondPlains, thirdPlains].map((id): [number, number[]] => [id, [1, 0, 0, 0, 0, 0]])]), pay)!;
    expect(payLabel('{3}{G}', plan, null)).toBe('Auto pay {3}{G} · Forest, Plains ×3');
  });

  it('marks nothing unless the preview is exact', () => {
    expect(paymentPlan(preview('needs_choice', [[plains, [1, 0, 0, 0, 0, 0]]]), pay)).toBeNull();
    expect(paymentPlan(null, pay)).toBeNull();
    expect(payLabel('{1}{U}', null, null)).toBe('Auto pay {1}{U}');
  });

  it('says floating mana pays when no source is tapped', () => {
    const answer = preview('exact', [], [0, 2, 0, 0, 0, 0]);
    expect(payLabel('{1}{U}', paymentPlan(answer, pay), answer)).toBe('Auto pay {1}{U} · floating mana');
  });

  it('writes pools as symbols in WUBRGC order', () => {
    expect(poolSymbols([1, 0, 0, 2, 0, 1])).toBe('{W}{R}{R}{C}');
    expect(poolSymbols([0, 0, 0, 0, 0, 0])).toBe('');
  });
});
