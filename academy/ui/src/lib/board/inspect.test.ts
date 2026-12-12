import { describe, expect, it } from 'vitest';
import type { CardState, PermanentState } from '$lib/types';
import type { CardFace } from '$lib/card-faces.svelte';
import { cardTurnTerms, counterTerms, inspected, labelText, offeredCards, permissionTerms, ptProvenance, signed, subjectInspection } from './inspect';

const face: CardFace = { cost: '{G}{W}', colors: ['G', 'W'], type_line: 'Creature — Human Soldier Ally', keywords: ['trample'], power: 1, toughness: 1 };
function permanent(extra: Partial<PermanentState>): PermanentState {
  return {
    id: 1, name: "Earth King's Lieutenant", controller_id: 0, tapped: false, damage: 0, summoning_sick: false,
    power: 1, toughness: 1, base_power: 1, base_toughness: 1, plus1_counters: 0, ...extra,
  };
}

describe('ptProvenance', () => {
  it('sums printed P/T, counters and named effects, and names what they leave unexplained', () => {
    const lieutenant = permanent({
      power: 6, toughness: 4, plus1_counters: 2,
      effects: [{ modification: 'ModifyPt', power: 2, toughness: 0, duration: 'EndOfTurn', source: 'Fire Nation Cadets', timestamp: 4 }],
    });
    expect(ptProvenance(lieutenant, face)?.parts).toEqual([
      { label: 'Printed', power: 1, toughness: 1, base: true },
      { label: '2 +1/+1 counters', power: 2, toughness: 2, base: false },
      { label: 'Fire Nation Cadets, until end of turn', power: 2, toughness: 0, base: false },
      { label: 'Other effects', power: 1, toughness: 1, base: false },
    ]);
  });

  it('starts from the latest base-setting effect instead of the printed card', () => {
    const plains = permanent({
      name: 'Plains', power: 2, toughness: 2, plus1_counters: 2,
      effects: [
        { modification: 'BecomeCreature', duration: 'Indefinite', source: 'Badgermole Cub', timestamp: 98 },
        { modification: 'SetBasePt', power: 0, toughness: 0, duration: 'Indefinite', source: 'Badgermole Cub', timestamp: 98 },
      ],
    });
    expect(ptProvenance(plains, null)?.parts).toEqual([
      { label: 'Set by Badgermole Cub', power: 0, toughness: 0, base: true },
      { label: '2 +1/+1 counters', power: 2, toughness: 2, base: false },
    ]);
  });

  it('does not invent a remainder when the printed values are unknown', () => {
    expect(ptProvenance(permanent({ power: 4, toughness: 4 }), null)?.parts).toEqual([]);
    expect(ptProvenance(permanent({ power: null, toughness: null }), face)).toBeNull();
  });

  it('claims no printed P/T for a token name several definitions share', () => {
    // "Beast Token" is a 3/3, a 4/4 and a 4/4 trample: the face leaves them out.
    const beasts: CardFace = { cost: '', colors: ['G'], type_line: 'Token Creature — Beast', keywords: null, power: null, toughness: null };
    const beast = permanent({ name: 'Beast Token', power: 4, toughness: 4, plus1_counters: 1 });
    expect(ptProvenance(beast, beasts)?.parts).toEqual([
      { label: '1 +1/+1 counter', power: 1, toughness: 1, base: false },
    ]);
  });

  it('gives a noncreature no power and toughness, though the projection reports 0/0', () => {
    const types = { is_creature: false, is_land: true, is_spell: false, is_artifact: false, is_enchantment: false, is_planeswalker: false, is_battle: false };
    expect(ptProvenance(permanent({ name: 'Island', power: 0, toughness: 0, types }), null)).toBeNull();
  });
});

it('signs P/T changes as rules text does', () => {
  expect(signed(2, 0)).toBe('+2/+0');
  expect(signed(-1, -1)).toBe('−1/−1');
});

describe('labelText', () => {
  it('reads a keyword in sentence case', () => {
    expect(labelText('first_strike')).toBe('First strike');
    expect(labelText('flying')).toBe('Flying');
  });
});

it('names who can cast before a source changes control', () => {
  const grant = { player_id: 1, source_permanent_id: 12 };
  const source = (id: number) => id === 12 ? 'Blossom-Blessed Angel' : 'other permanent';
  const player = (id: number) => id === 1 ? 'Alice' : 'Bob';
  expect(permissionTerms({ cast_permissions: [grant, { ...grant, follows_source_controller: true }] }, source, player)).toEqual([
    'Alice may cast this while they control Blossom-Blessed Angel.',
    'The controller of Blossom-Blessed Angel may cast this (currently Alice).',
  ]);
  expect(permissionTerms({ cast_permission: { ...grant, flashback: true, this_turn: true } }, source, player)).toEqual([
    'Alice may cast this while they control Blossom-Blessed Angel.',
    'Alice may cast this with flashback this turn. Exile it when it leaves the stack.',
  ]);
  expect(permissionTerms({ cast_permission: { ...grant, harmonize: true } }, source, player).at(-1)).toContain('with harmonize');
});

it('lists every term of a grant, playing only with a play grant', () => {
  const player = (id: number) => id === 1 ? 'Alice' : 'Bob';
  expect(permissionTerms({
    cast_permissions: [
      { player_id: 1, cost: '{1}{R}', face_down: true, play_lands: true, condition: 'you control a Wizard' },
      { player_id: 1, cost: '{2}{R}', foretold: true, after_turn: 3 },
      { player_id: 1, cost: '{3}', own_turn_only: true, flash: true, any_mana: true, prepared: true },
      { player_id: 1, play_lands: true, source_permanent_id: 12 },
      { player_id: 1 },
    ],
  }, () => 'source', player)).toEqual([
    'Alice may play this for {1}{R}, face down, seen only while it may be played, only if you control a Wizard.',
    'Alice may cast this for {2}{R}, only after turn 3, foretold, face down.',
    'Alice may cast this for {3}, during their own turn only, as though it had flash, spending mana of any type, as a prepared copy kept while linked to its source.',
    'Alice may play this while they control source.',
    'Alice may cast this.',
  ]);
});

describe('counter terms', () => {
  it('names each positive counter kind, singular or plural', () => {
    expect(counterTerms({ stash: 1, double_strike: 2, stun: 0 })).toEqual(['1 stash counter', '2 double strike counters']);
    expect(counterTerms(undefined)).toEqual([]);
  });
});

describe('subjectInspection', () => {
  // Seed 23: a Beast 4/4 trample (83), then a Beast 3/3 (85), both "Beast Token".
  const trample = permanent({ id: 83, name: 'Beast Token', power: 4, toughness: 4, text_box: 'Trample' });
  const plain = permanent({ id: 85, name: 'Beast Token', power: 3, toughness: 3, text_box: '' });
  const cards = new Map<number, CardState>();
  const at = (...present: PermanentState[]): Map<number, PermanentState> => new Map(present.map(item => [item.id, item]));
  const of = (...entities: number[]) => entities.map(entity => ({ entity, incarnation: 0 }));

  it('reads the object the line names, not the first of its name', () => {
    expect(subjectInspection('Beast Token', of(85), at(trample, plain), cards))
      .toEqual({ name: 'Beast Token', text: '', permanent: plain });
    expect(subjectInspection('Beast Token', of(83), at(trample, plain), cards))
      .toEqual({ name: 'Beast Token', text: 'Trample', permanent: trample });
  });

  it('shows only the name once the object has left, or for a name-only line', () => {
    const gone = { name: 'Beast Token', text: null };
    // After 83 leaves, a link to it never borrows 85's text, and vice versa.
    expect(subjectInspection('Beast Token', of(83), at(plain), cards)).toEqual(gone);
    // A restored track whose labels carry no subjects.
    expect(subjectInspection('Beast Token', [], at(trample, plain), cards)).toEqual(gone);
    // A coalesced line of unlike Beasts.
    expect(subjectInspection('Beast Token', of(83, 85), at(trample, plain), cards)).toEqual(gone);
    // A later incarnation is not indexed by the board.
    expect(subjectInspection('Beast Token', [{ entity: 85, incarnation: 1 }], at(plain), cards)).toEqual(gone);
  });

  it('reads a card in a zone the line names', () => {
    const card = { id: 11, name: "Ajani's Pridemate", zone: 'HAND', text_box: 'Whenever you gain life…' } as CardState;
    expect(subjectInspection("Ajani's Pridemate", of(11), at(), new Map([[11, card]])))
      .toEqual({ name: "Ajani's Pridemate", text: 'Whenever you gain life…', card });
  });

  it('keeps a history line’s definition only while all its visible subjects agree', () => {
    const white = permanent({ id: 81, name: 'Monk Token', definition_key: 'token.monk_1_1_w_prowess', text_box: 'Prowess' });
    const second = { ...white, id: 82 };
    const red = { ...second, definition_key: 'token.monk' };
    const read = (...present: PermanentState[]) => subjectInspection('Monk Token', of(81, 82), at(...present), cards);
    const ref = { of: 'key', target: white.definition_key };
    expect(read(white, second)).toEqual({ name: 'Monk Token', text: 'Prowess', faceRef: ref, artRef: ref });
    expect(read(white, red)).toEqual({ name: 'Monk Token', text: 'Prowess' });
    expect(read(white)).toEqual({ name: 'Monk Token', text: null });
    expect(read(white, { ...second, face_down: true }).faceRef).toBeUndefined();
  });

  it('uses the recorded printing when a group member has left, unless a visible subject is face down', () => {
    const name = 'Monk Token';
    const ref = { of: 'key', target: 'token.monk_1_1_w_prowess' } as const;
    const white = permanent({ id: 81, name, definition_key: ref.target });
    const read = (...present: PermanentState[]) => subjectInspection(name, of(81, 82), at(...present), cards, ref);
    expect(read(white)).toEqual({ name, text: null, faceRef: ref, artRef: ref });
    expect(read({ ...white, name: 'Face-down creature', face_down: true }).faceRef).toBeUndefined();
    expect(read(white, { ...white, id: 82, definition_key: 'token.monk' }).faceRef).toBeUndefined();
  });

  it('keeps the name art for a history line about multiple named copies', () => {
    const name = 'Superior Spider-Man';
    const key = 'token.monk_1_1_w_prowess';
    const first = permanent({ id: 81, name, definition_key: key, copy_of: { name: 'Monk Token' } });
    expect(subjectInspection(name, of(81, 82), at(first, { ...first, id: 82 }), cards)).toEqual({
      name, text: null, faceRef: { of: 'key', target: key }, artRef: { of: 'object', target: name },
    });
  });
});

it('inspects an offered card by its catalog key when the board has no card row', () => {
  const name = "Ajani's Pridemate";
  const key = 'm11.ajanis_pridemate';
  const offered = offeredCards([], [{ item: { entity: 71, incarnation: 0 }, label: name, definition_key: key }]);
  const ref = { of: 'key', target: key };
  expect(inspected({ kind: 'offered', id: 71, scope: 'game' }, {
    scope: 'game', historyScope: 'game', stack: [], permanents: new Map(), cards: new Map(), history: [], offered,
  })).toEqual({ name, text: null, artRef: ref, faceRef: ref });
});

it.each([
  [false, false, false, []],
  [true,  false, false, ['Put into the graveyard this turn']],
  [false, true,  false, ['Put into the graveyard from the battlefield this turn']],
  [true,  true,  false, ['Put into the graveyard from the battlefield this turn']],
  [false, false, true,  ['Discarded this turn']],
  [true,  false, true,  ['Discarded this turn']],
  [false, true,  true,  ['Discarded this turn']],
  [true,  true,  true,  ['Discarded this turn']],
] as const)('reads one or zero arrival terms for arrival=%s, battlefield=%s, discarded=%s', (arrival, battlefield, discarded, expected) => {
  expect(cardTurnTerms({
    put_into_graveyard_this_turn: arrival,
    from_battlefield_this_turn: battlefield,
    discarded_this_turn: discarded,
  })).toEqual(expected);
});
