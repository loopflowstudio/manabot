import { describe, expect, it } from 'vitest';
import type { PermanentState } from '$lib/types';
import { badgeReading, badgesOf, chipWidth, fitBadges, type Badge } from './badges';

function creature(fields: Partial<PermanentState> = {}): PermanentState {
  return { id: 1, name: 'Soldier', controller_id: 0, tapped: false, damage: 0, summoning_sick: false,
    power: 1, toughness: 1, base_power: 1, base_toughness: 1, plus1_counters: 0, ...fields };
}
const board = (p: PermanentState) => badgesOf(p).filter(b => !b.inspectOnly);
const face = { cost: '', type_line: 'Creature', power: 1, toughness: 1, colors: [], keywords: ['flash', 'defender'] };

describe('effective battlefield state', () => {
  it('uses public frame details even with no face, or a same-name face with other abilities', () => {
    const p = creature({ keywords: ['menace', 'flash'], keyword_grants: { menace: { source: 'Sokka' } },
      keyword_abilities: [{ label: 'Prowess', granted: true, source: 'Sokka' }] });
    expect(badgesOf(p, face)).toEqual(badgesOf(p, null));
    expect(board(p).map(b => [b.label, b.granted])).toEqual([['Menace', true], ['Prowess', true]]);
    expect(board(p).map(badgeReading)).toEqual(['Menace · Sokka', 'Prowess · Sokka']);
    expect(badgesOf(p).map(badgeReading)).toContain('Flash');
    expect(board(creature())).toEqual([]);
    expect(board(creature({ keyword_abilities: [{ label: 'Firebending 1' }] })).map(b => b.label)).toEqual(['Firebending 1']);
  });

  it('explains overridden Defender, and never restores a lost or hidden printed ability', () => {
    const bear = creature({ keywords: ['defender'], keyword_grants: {} });
    expect(board(bear).map(badgeReading)).toEqual(['Defender']);
    expect(board({ ...bear, attacks_despite_defender: true }).map(badgeReading)).toEqual(['Defender · can attack anyway']);
    expect(badgesOf(creature({ abilities_lost: true, face_down: true }), face).map(badgeReading)).toEqual(['No abilities', 'Untapped']);
    const grant = creature({ abilities_lost: true, keywords: ['flying'], keyword_grants: { flying: { effect_timestamp: 4 } },
      effects: [{ modification: 'LoseAllAbilities', duration: 'EndOfTurn', source: 'Frogify', timestamp: 1 },
        { modification: 'AddKeywords', keywords: ['flying'], duration: 'EndOfTurn', source: 'Yip Yip!', timestamp: 4 }] });
    expect(board(grant).map(badgeReading)).toEqual(['Lost base abilities · Frogify, until end of turn', 'Flying · Yip Yip!, until end of turn']);
  });

  it('lists the activated abilities that outlive ability loss, with their grantor', () => {
    const land = creature({ name: 'Dark Depths', abilities_lost: true,
      remaining_activated_abilities: [{ label: '{T}: Add {R}', granted: true, source: 'Magus of the Moon' }] });
    expect(board(land).map(badgeReading)).toEqual(['Lost base abilities', '{T}: Add {R} · Magus of the Moon']);
    expect(board({ ...land, remaining_activated_abilities: [] }).map(badgeReading)).toEqual(['No abilities']);
  });

  it('preserves distinct Ward costs, source and duration, and repeated Prowess', () => {
    const p = creature({ keyword_abilities: [
      { label: 'Prowess' }, { label: 'Prowess' }, { label: 'Prowess', granted: true },
      { label: 'Ward {2}' }, { label: 'Ward—Pay 7 life' }, { label: 'Ward—Discard a card', granted: true, effect_timestamp: 6 },
    ], effects: [{ modification: 'GrantStatic', duration: 'UntilYourNextTurn', source: 'Shield', timestamp: 6 }] });
    expect(board(p).map(badgeReading)).toEqual(['Prowess ×2', 'Prowess · Another ability', 'Ward {2}', 'Ward—Pay 7 life',
      'Ward—Discard a card · Shield, until your next turn']);
  });

  it('shows the historical frame’s effective keywords, recorded restrictions and Firebending grant', () => {
    const p = creature({ granted_firebending: 3, keywords: ['flying'], effects: [
      { modification: 'Saddled', duration: 'EndOfTurn', source: 'Guidelight Pathmaker', timestamp: 1 },
      { modification: 'Firebending', amount: 3, duration: 'EndOfTurn', source: 'Fire Lord', timestamp: 2 },
    ] });
    expect(board(p).map(badgeReading)).toEqual(['Saddled · Guidelight Pathmaker, until end of turn', 'Flying',
      'Firebending 3 · Fire Lord, until end of turn']);
  });

  it('shows a Class’s level from its ClassLevel record', () => {
    const p = creature({ effects: [{ modification: 'ClassLevel', amount: 2, duration: 'Indefinite',
      source: 'Mutagen Class', timestamp: 1 }] });
    expect(board(p).map(badgeReading)).toContain('Level 2 · Mutagen Class');
  });

  it('shows status and designations projected from the permanent', () => {
    const p = creature({ phased_out: true, class_level: 2, designations: ['harnessed', 'prepared'] });
    expect(board(p).map(b => b.label)).toEqual(['Phased out', 'Level 2', 'Harnessed', 'Prepared']);
  });

  it('packs effective colors before counters and keeps the full reading', () => {
    expect(board(creature({ colors: null }))).toEqual([]);
    expect(board(creature({ colors: [] })).map(badgeReading)).toEqual(['Colorless']);
    expect(board(creature({ colors: ['Blue'] })).map(b => b.label)).toEqual(['Blue']);

    const [badge, counter] = board(creature({ colors: ['Blue', 'Red'], plus1_counters: 1, effects: [
      { modification: 'SetColors', duration: 'EndOfTurn', source: 'Color spell', timestamp: 1 },
      { modification: 'AddChosenColor', duration: 'EndOfTurn', source: 'Color spell', timestamp: 2 },
      { modification: 'AddKeywords', duration: 'EndOfTurn', source: 'Other spell', timestamp: 3 },
    ] }));
    expect(counter.kind).toBe('counter');
    expect(badge.label).toBe('Blue/Red');
    expect(badgeReading(badge)).toBe('Colors: Blue, Red · Color spell, until end of turn');
    expect(fitBadges([badge], [3], text => text.length).rows[0][0].label).toBe('U/R');
  });

  it('shows how long Old Fat Spider prevents damage', () => {
    const p = creature({ effects: [{ modification: 'PreventDamageDealtBy',
      duration: 'WhileSourceOnBattlefield', source: "Old Fat Spider Can't See Me", timestamp: 1 }] });
    expect(board(p).map(badgeReading)).toEqual([
      "Prevent damage dealt by this · Old Fat Spider Can't See Me, while its source remains on the battlefield",
    ]);
  });

  it('shows Harnessed provenance and the number of power-up activations', () => {
    expect(board(creature({ power_up_activations: 0 }))).toEqual([]);
    const p = creature({ power_up_activations: 1, effects: [
      { modification: 'Harnessed', duration: 'Indefinite', source: 'The Mind Stone', timestamp: 1 },
    ] });
    expect(board(p).map(badgeReading)).toEqual(['Harnessed · The Mind Stone', 'Powered up']);
    expect(board({ ...p, power_up_activations: 2 }).map(b => b.label)).toEqual(['Harnessed', 'Powered up ×2']);
  });

  it('shows a Suspected creature', () => {
    const p = creature({ effects: [{ modification: 'Suspected', duration: 'Indefinite', source: 'J. Jonah Jameson', timestamp: 1 }] });
    expect(board(p).map(b => b.label)).toEqual(['Suspected']);
  });

  it('shows one blocker chip per threshold, with source and duration in Inspect', () => {
    const p = creature({ restrictions: [
      { kind: 'min_blockers', amount: 3 },
      { kind: 'min_blockers', amount: 3, source: 'Granting permanent' },
      { kind: 'min_blockers', amount: 4 },
    ], effects: [
      { modification: 'MinBlockers', amount: 3, duration: 'EndOfTurn', source: 'Granting permanent', timestamp: 1 },
      { modification: 'MinBlockers', amount: 4, duration: 'EndOfTurn', timestamp: 2 },
    ] });
    const badges = board(p);
    expect(badges.map(b => b.shortLabel)).toEqual(['3+ blockers', '4+ blockers']);
    expect(badges.map(badgeReading)).toEqual([
      "Can't be blocked except by 3 or more creatures · Granting permanent · Granting permanent, until end of turn",
      "Can't be blocked except by 4 or more creatures · An effect, until end of turn",
    ]);
  });

  it('shows each replacement with its rule text and provenance', () => {
    const p = creature({ effects: [
      { modification: 'ModifyDamage', description: 'Prevent all combat damage that would be dealt to this',
        duration: 'EndOfTurn', source: 'Fleeting Flight', timestamp: 1 },
      { modification: 'ModifyDamage', description: 'Prevent all damage that would be dealt by this',
        duration: 'WhileSourceOnBattlefield', source: "Old Fat Spider Can't See Me", timestamp: 2 },
      { modification: 'GraveyardInstead', description: 'If this would die, exile it instead',
        duration: 'EndOfTurn', source: 'Torch the Tower', timestamp: 3 },
    ] });
    expect(board(p).map(badgeReading)).toEqual([
      'Prevent all combat damage that would be dealt to this · Fleeting Flight, until end of turn',
      "Prevent all damage that would be dealt by this · Old Fat Spider Can't See Me, while its source remains on the battlefield",
      'If this would die, exile it instead · Torch the Tower, until end of turn',
    ]);
  });

  it('keeps restrictions once, in priority order, and combat roles in Inspect and speech', () => {
    const p = creature({ damage: 2, summoning_sick: true, first_strike_participant: true, plus1_counters: 2,
      blocking: 0, attacking: true, entered_this_turn: true, attacked_this_turn: true, counters: { charge: 1 },
      restrictions: [{ kind: 'cant_be_blocked' }, { kind: 'cant_block' }, { kind: 'cant_attack_or_block' },
        { kind: 'doesnt_untap', source: 'Watery Grasp' }, { kind: 'must_attack' }, { kind: 'cant_attack_alone' }],
      effects: [{ modification: 'DoesntUntap', duration: 'Indefinite', source: 'Frost', timestamp: 1 }],
      keywords: ['first_strike', 'flash', 'future_keyword'] });
    expect(board(p).map(b => b.label)).toEqual(['2 damage', 'Summoning sick', "Can't be blocked", "Can't block",
      "Can't attack or block", "Doesn't untap", 'Must attack', "Can't attack alone", 'Struck first', '+2/+2', 'Charge ×1', 'First strike', 'Future keyword']);
    expect(badgesOf(p, null, 'Badgermole').map(badgeReading)).toEqual(expect.arrayContaining([
      "Doesn't untap · Watery Grasp · Frost", "Must attack", 'first-strike participant', 'blocking Badgermole', 'attacking', 'Flash', 'entered this turn', 'attacked this turn',
    ]));
  });

  it('claims Printed only when it knows: a shared Beast face leaves trample unsourced', () => {
    // Three Beast Token definitions disagree on keywords, so the shared face has none.
    const shared = { ...face, keywords: null };
    const sparse = creature({ name: 'Beast Token', keywords: ['trample'] });
    const [unknown] = board(sparse);
    expect(badgesOf(sparse, shared).find(b => b.label === 'Trample')).toEqual(unknown);
    expect([badgeReading(unknown), unknown.granted, unknown.printed]).toEqual(['Trample', false, false]);
    const detailed = creature({ name: 'Beast Token', keywords: ['trample'], keyword_grants: { trample: { source: "Garruk's Uprising" } } });
    expect(board(detailed).map(b => [badgeReading(b), b.printed])).toEqual([["Trample · Garruk's Uprising", false]]);
    const intrinsic = badgesOf(sparse, { ...face, keywords: ['trample'] }).find(b => b.label === 'Trample');
    expect([badgeReading(intrinsic!), intrinsic!.printed]).toEqual(['Trample', true]);
    expect(board({ ...sparse, keyword_grants: {} })[0].printed).toBe(true);
  });

  it('names the permanent imposing a blocker restriction', () => {
    const bear = creature({ name: 'Runeclaw Bear',
      restrictions: [{ kind: 'cant_block', source: 'Void Winnower' }] });
    expect(board(bear).map(badgeReading)).toEqual(["Can't block · Void Winnower"]);
  });

  it('names a keyword counter as the source of its keyword, on one chip', () => {
    const mai = creature({ counters: { double_strike: 1 }, keywords: ['double_strike'], keyword_grants: { double_strike: { counter: true } },
      keyword_abilities: [{ label: 'Prowess' }] });
    expect(board(mai).map(b => [badgeReading(b), b.granted])).toEqual([['Double strike · 1 double strike counter', true], ['Prowess', undefined]]);
    expect(badgesOf(mai).map(badgeReading)).toContain('1 double strike counter');
    const printed = board({ ...mai, keyword_grants: {} })[0];
    expect(badgeReading(printed)).toBe('Double strike');
    expect(printed.granted).toBe(false);
    const shocked = creature({ counters: { stun: 1 } });
    expect(board(shocked).map(b => b.label)).toEqual(['Stun ×1']);
  });
});

describe('whole-chip fitting', () => {
  const labels = (...values: string[]): Badge[] => values.map(label => ({ label, kind: 'ability' }));
  const measure = (s: string) => s.length * 8 + 10;
  it('measures braced symbols as the pips they draw, not as their characters', () => {
    expect(chipWidth('{T}: Add {R}', '12px sans-serif')).toBeLessThan(chipWidth('(T): Add (R)', '12px sans-serif'));
  });
  it('keeps a shorter ability beside overflow when a longer ability would displace it', () => {
    const badges = labels('First strike', 'Prowess', 'Ward {2}');
    const result = fitBadges(badges, [108], measure);
    expect(result.rows.map(row => row.map(chip => chip.label))).toEqual([['Prowess', '+2']]);
    expect(result.hidden.map(b => b.label)).toEqual(['First strike', 'Ward {2}']);
  });
  it('reserves space for the actual number of hidden chips', () => {
    const badges = labels('AA', 'BB', ...Array(9).fill('Exceeds width'));
    const result = fitBadges(badges, [60], measure);
    expect(result.rows[0].map(chip => chip.label)).toEqual(['+11']);
    expect(result.hidden).toEqual(badges);
  });
  it('places two full labels on a turned card and compacts only at narrow full widths', () => {
    const tyLee = board(creature({ restrictions: [{ kind: 'doesnt_untap' }], keyword_abilities: [{ label: 'Prowess' }] }));
    const textWidth = (s: string) => 6 * s.length + 10;
    expect(fitBadges(tyLee, [106, 70], textWidth).rows.map(row => row.map(c => c.label)))
      .toEqual([["Doesn't untap"], ['Prowess']]);
    const cadets = board(creature({ keyword_abilities: [{ label: 'Firebending 2' }] }));
    expect(fitBadges(cadets, [74, 42], textWidth).rows[0][0].label).toBe('Firebend 2');
    expect(fitBadges(cadets, [74], textWidth).rows[0][0].label).toBe('Firebend 2');
    expect(fitBadges(cadets, [106], textWidth).rows[0][0].label).toBe('Firebending 2');
  });
  it('fits the spiral at 16px; the name takes overflow when the plate fills the last row', () => {
    const sick: Badge = { kind: 'sick', label: 'Summoning sick' };
    const badges = [sick, ...labels('Ward {2}'), { kind: 'ability', label: 'Flash', inspectOnly: true } satisfies Badge];
    expect(fitBadges(badges, [74, 74], measure).rows.map(row => row.map(c => c.badge))).toEqual([[sick], [badges[1]]]);
    for (const widths of [[], [10]]) {
      expect(fitBadges(badges, widths, measure)).toEqual({ rows: [], hidden: badges.slice(0, 2) });
    }
  });
});
