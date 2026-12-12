import { render } from 'svelte/server';
import { expect, it } from 'vitest';
import type { CardState, PermanentState } from '$lib/types';
import BoardCard from './BoardCard.svelte';
import Inspect from './Inspect.svelte';

const card: CardState = {
  id: 1, registry_key: 1, name: 'Forest', zone: 'HAND', owner_id: 0,
  power: 0, toughness: 0, mana_value: 0,
  types: {
    is_land: true, is_creature: false, is_spell: false, is_artifact: false,
    is_enchantment: false, is_planeswalker: false, is_battle: false,
  },
};
const permanent: PermanentState = {
  id: 2, name: card.name, controller_id: 0, tapped: false, summoning_sick: false,
  damage: 0, power: null, toughness: null, plus1_counters: 0,
  base_power: null, base_toughness: null,
};

it.each([
  { context: 'a recorded draw', card: { ...card, drawn_this_turn: true }, permanent: undefined, visible: true },
  { context: 'an omitted field', card, permanent: undefined, visible: false },
  { context: 'a false field', card: { ...card, drawn_this_turn: false }, permanent: undefined, visible: false },
  { context: 'a permanent', card: { ...card, drawn_this_turn: true }, permanent, visible: false },
])('renders draw history in inspection and the accessible name for $context', ({ card, permanent, visible }) => {
  const props = { name: card.name, card, permanent };
  const inspection = render(Inspect, { props: { ...props, text: '' } }).body;
  const board = render(BoardCard, { props: { ...props, width: 64 } }).body;

  expect(inspection.includes('>Drawn this turn</p>')).toBe(visible);
  const accessibleName = board.match(/aria-label="(Forest[^"]*)"/)?.[1];
  expect(accessibleName).toBeDefined();
  expect(accessibleName?.includes('drawn this turn')).toBe(visible);
});

it('reads effective permanent colors in inspection and the accessible name', () => {
  const props = { name: card.name, permanent: { ...permanent, colors: ['Blue', 'Red'] } };
  const inspection = render(Inspect, { props: { ...props, text: '' } }).body;
  const board = render(BoardCard, { props: { ...props, width: 64 } }).body;

  expect(inspection).toContain('Colors: Blue, Red');
  expect(board.match(/aria-label="Forest[^"]*"/)?.[0]).toContain('Colors: Blue, Red');
});

it.each([
  [{ discarded_this_turn: true }, 'Discarded this turn'],
  [{ from_battlefield_this_turn: true }, 'Put into the graveyard from the battlefield this turn'],
  [{}, 'Put into the graveyard this turn'],
] as const)('renders graveyard history for %s in Inspect and the tray accessible name', (origin, term) => {
  const graveyardCard = { ...card, zone: 'GRAVEYARD', put_into_graveyard_this_turn: true, ...origin };
  const inspection = render(Inspect, { props: { name: card.name, card: graveyardCard, text: '' } }).body;
  const tray = render(BoardCard, { props: { name: card.name, offered: graveyardCard, width: 64 } }).body;

  expect(inspection).toContain(`>${term}</p>`);
  expect(tray.match(/aria-label="Forest[^"]*"/)?.[0]).toContain(term.toLowerCase());
});
