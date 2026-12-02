import { describe, expect, it } from 'vitest';

import {
  CURATED_PACK,
  fnv1a32,
  resolveTreatment,
  treatmentBackground,
  validateCuratedPack,
} from './curated-pack';

describe('curated matchup pack', () => {
  it('freezes the current decks and every reachable identity', () => {
    expect(CURATED_PACK.pack).toEqual({
      id: 'tla-ur-lessons-vs-gw-allies',
      version: '2.0.0',
      title: 'UR Lessons vs GW Allies',
    });
    expect(CURATED_PACK.matchup.hero.card_count).toBe(41);
    expect(CURATED_PACK.matchup.villain.card_count).toBe(40);
    expect(CURATED_PACK.matchup.hero.sideboard).toEqual({
      'Accumulate Wisdom': 1,
      'Firebending Lesson': 1,
      "It'll Quench Ya!": 1,
    });
    expect(CURATED_PACK.matchup.villain.sideboard).toEqual({
      'Fancy Footwork': 1,
      'Yip Yip!': 1,
    });
    expect(Object.keys(CURATED_PACK.identities)).toHaveLength(31);
    expect(CURATED_PACK.matchup.reachable_tokens).toEqual(['Ally', 'Clue']);

    for (const name of Object.keys(CURATED_PACK.identities)) {
      const treatment = resolveTreatment(name);
      expect(treatment.source, name).toBe('pack');
      expect(treatment.palette, name).toHaveLength(3);
      expect(treatmentBackground(treatment), name).not.toContain('url(');
    }
  });

  it('finds a frozen token identity by its CR 111.4 name', () => {
    expect(resolveTreatment('Ally Token')).toEqual(resolveTreatment('Ally'));
    expect(resolveTreatment('Clue Token')).toEqual(resolveTreatment('Clue'));
    expect(resolveTreatment('Clue Token').identityKind).toBe('token');
  });

  it('never resolves a token name to the card it ends like', () => {
    expect(resolveTreatment('Island').identityKind).toBe('card');
    expect(resolveTreatment('Island Token').source).toBe('fallback');
  });

  it('uses a stable UTF-8 fallback without remote assets', () => {
    const first = resolveTreatment('Unknown Snow-Covered Æther Card');
    const second = resolveTreatment('Unknown Snow-Covered Æther Card');

    expect(fnv1a32('Unknown Snow-Covered Æther Card')).toBe(1239946727);
    expect(first).toEqual(second);
    expect(first).toMatchObject({
      source: 'fallback',
      identityKind: 'unknown',
      rights_ref: 'authored-treatment-v1',
    });
    expect(treatmentBackground(first)).not.toContain('url(');
  });

  it('rejects a remote treatment even when provenance may be remote', () => {
    const invalid = structuredClone(CURATED_PACK) as unknown as Record<string, any>;
    invalid.identities.Island.treatment.image = 'https://example.test/island.png';

    expect(() => validateCuratedPack(invalid)).toThrow(/treatment must be local/);
  });

  it('requires an explicit sideboard with positive counts', () => {
    const invalid = structuredClone(CURATED_PACK) as unknown as Record<string, any>;
    delete invalid.matchup.hero.sideboard;
    expect(() => validateCuratedPack(invalid)).toThrow(/sideboard must be an object/);
    invalid.matchup.hero.sideboard = { Island: 0 };
    expect(() => validateCuratedPack(invalid)).toThrow(/must be a positive integer/);
  });
});

describe('Elemental roster', () => {
  it('contains all ten 40-card choices with complete local identities', async () => {
    const { ELEMENTAL_WORLD_PACK } = await import('./curated-pack');
    const { DECK_CHOICES, sanitizeDeckSelection } = await import('./decks');
    expect(ELEMENTAL_WORLD_PACK.roster).toHaveLength(10);
    expect(Object.keys(ELEMENTAL_WORLD_PACK.identities)).toHaveLength(100);
    for (const deck of ELEMENTAL_WORLD_PACK.roster ?? []) {
      expect(Object.values(deck.cards).reduce((a, b) => a + b, 0)).toBe(40);
      expect(DECK_CHOICES.some((row) => row.key === deck.deck_id)).toBe(true);
      expect(sanitizeDeckSelection({ hero: deck.deck_id, villain: deck.deck_id })).not.toBeNull();
      for (const name of [...Object.keys(deck.cards), ...Object.keys(deck.sideboard)]) {
        expect(ELEMENTAL_WORLD_PACK.identities[name]).toBeDefined();
        expect(resolveTreatment(name).source).toBe('pack');
      }
    }
    const invalid = structuredClone(ELEMENTAL_WORLD_PACK);
    invalid.roster!.push(invalid.roster![0]);
    expect(() => validateCuratedPack(invalid)).toThrow('duplicate roster');
  });
});
