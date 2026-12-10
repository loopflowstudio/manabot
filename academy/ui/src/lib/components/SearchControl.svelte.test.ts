import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import SearchControl from './SearchControl.svelte';
import { parseSearchConfigs, type SearchConfig } from '$lib/search';

const spec: SearchConfig = { algorithm: 'local_update', belief: 'physical_deal',
  worlds: 16, depth: 12, alpha: 0.02, beta: 0.02, decision_seconds: 30, prior_floor: 0.01 };

describe('search setup and thinking', () => {
  it('shows missing capability without synthesizing a searchable choice', () => {
    const { body } = render(SearchControl, { props: { value: null, supported: false,
      reason: 'This action-only policy has no search evaluator.', onChange: () => {} } });
    expect(body).toContain('None (raw policy)');
    expect(body).toContain('value="quick" disabled');
    expect(body).toContain('value="thorough" disabled');
    expect(body).toContain('value="custom" disabled');
    expect(body).toContain('This action-only policy has no search evaluator.');
  });
  it.each([
    [16, 'Quick (16 rollouts/offer)'],
    [128, 'Thorough (128 rollouts/offer)'],
  ] as const)('recognizes the measured %i-world preset', (worlds, label) => {
    const value = { ...spec, worlds };
    const presetBody = render(SearchControl, { props: { value, supported: true, onChange: () => {} } }).body;
    expect(presetBody).not.toContain('type="number"');
    expect(presetBody).toContain(label);
    expect(presetBody).toContain(`${worlds} rollouts per searched offer at depth 12`);
    expect(presetBody).toContain('Uniform belief (physical deal)');
    expect(presetBody).toContain('α = 0.02 · β = 0.02');
    expect(presetBody).toContain('uses the finished probe or offers a retry');
  });

  it('shows inputs and validates the custom budget bounds', () => {
    const customSpec: SearchConfig = { ...spec, prior_floor: 0.5 };
    const customBody = render(SearchControl, { props: { value: customSpec, supported: true, onChange: () => {} } }).body;
    expect(customBody).toContain('aria-label="Search prior floor"');
    expect(customBody).toContain('value="0.5"');
    expect(customBody).toContain('max="1024"');
    const largest = { ...spec, worlds: 1024 };
    expect(parseSearchConfigs([largest, null])).toEqual([largest, null]);
    expect(() => parseSearchConfigs([{ ...spec, worlds: 1025 }, null])).toThrow('Invalid');
    expect(() => parseSearchConfigs([{ ...spec, worlds: 0 }, null])).toThrow('Invalid');
  });

  it('loads historical settings and custom decision budgets', () => {
    const { prior_floor, ...historical } = spec;
    expect(parseSearchConfigs([historical, null])).toEqual([spec, null]);
    const gpu: SearchConfig = { ...spec, worlds: null, rollouts: 1000,
      depth: 40, alpha: 0.002, beta: 0.02, prior_floor: 0 };
    expect(parseSearchConfigs([gpu, null])[0]).toMatchObject({ rollouts: 1000, prior_floor: 0 });
    const { body } = render(SearchControl, { props: { value: gpu, supported: true, onChange: () => {} } });
    expect(body).toContain('Target 1000 rollouts per decision at depth 40');
    expect(body).toContain('value="0.002"');
    expect(() => parseSearchConfigs([{ ...gpu, worlds: 16 }, null])).toThrow('Invalid');
    expect(() => parseSearchConfigs([{ ...gpu, rollouts: 1.5 }, null])).toThrow('Invalid');
    expect(() => parseSearchConfigs([{ ...gpu, prior_floor: -1 }, null])).toThrow('Invalid');
    expect(() => parseSearchConfigs([{ ...gpu, prior_floor: null }, null])).toThrow('Invalid');
  });
});
