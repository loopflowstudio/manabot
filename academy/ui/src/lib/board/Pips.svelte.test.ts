import { render } from 'svelte/server';
import { expect, it } from 'vitest';
import Pips from './Pips.svelte';

it('renders each Phyrexian pip with a life glyph and its mana color', () => {
  const { body } = render(Pips, { props: { cost: '{4}{B/P}{P}' } });
  expect(body).toContain('{4}{B/P}{P}');
  expect(body).toMatch(/class="pip b[^"]*"[^>]*data-glyph="Φ"/);
  expect(body).toMatch(/class="pip generic[^"]*"[^>]*data-glyph="Φ"/);
});
