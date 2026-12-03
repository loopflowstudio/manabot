import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';
import SearchControl from './SearchControl.svelte';
import { parseSearchConfigs, type SearchConfig } from '$lib/search';

const spec: SearchConfig = { algorithm: 'local_update', belief: 'physical_deal',
  worlds: 16, depth: 12, alpha: 0.02, beta: 1, decision_seconds: 30 };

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
    [16, 'Quick (16 worlds · depth 12)'],
    [128, 'Thorough (128 worlds · depth 12)'],
  ] as const)('recognizes the measured %i-world preset', (worlds, label) => {
    const value = { ...spec, worlds };
    const presetBody = render(SearchControl, { props: { value, supported: true, onChange: () => {} } }).body;
    expect(presetBody).not.toContain('type="number"');
    expect(presetBody).toContain(label);
    expect(presetBody).toContain(`Total rollouts per decision = ${worlds} worlds × searched legal offers at depth 12`);
    expect(presetBody).toContain('Uniform belief (physical deal)');
    expect(presetBody).toContain('α = 0.02 · β = 1');
    expect(presetBody).toContain('uses the finished probe or offers a retry');
  });

  it('shows inputs and validates the custom budget bounds', () => {
    const customSpec: SearchConfig = { ...spec, worlds: 1, depth: 1 };
    const customBody = render(SearchControl, { props: { value: customSpec, supported: true, onChange: () => {} } }).body;
    expect(customBody).toContain('value="1"');
    expect(customBody).toContain('max="1024"');
    const largest = { ...spec, worlds: 1024 };
    expect(parseSearchConfigs([largest, null])).toEqual([largest, null]);
    expect(() => parseSearchConfigs([{ ...spec, worlds: 1025 }, null])).toThrow('Invalid');
    expect(() => parseSearchConfigs([{ ...spec, worlds: 0 }, null])).toThrow('Invalid');
  });

});
