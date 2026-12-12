import { afterEach, describe, expect, it, vi } from 'vitest';
import { artCredits, artUrl, cardRef, loadArt, type CardRef } from './card-art';
import { cardFace, frameColors, type CardFace } from './card-faces.svelte';
import type { CardState, PermanentState } from './types';

const face = (fields: Partial<CardFace>): CardFace => ({
  cost: null, colors: null, type_line: null, keywords: null, power: null, toughness: null, ...fields,
});
const whiteMonk: CardRef = { of: 'key', target: 'token.monk_1_1_w_prowess' };
const redMonk: CardRef = { of: 'key', target: 'token.monk' };

describe('frameColors', () => {
  it('draws colours a shared label agrees on even when its type lines differ', () => {
    // Ajani's Pridemate the card and the token; Disa's Tarmogoyf.
    expect(frameColors(face({ colors: ['W'], type_line: null }))).toEqual(['W']);
    expect(frameColors(face({ colors: ['G'], type_line: null }))).toEqual(['G']);
    expect(frameColors(face({ colors: [], type_line: 'Basic Land — Forest' }))).toEqual(['G']);
    expect(frameColors(face({ colors: [], type_line: null }))).toEqual([]);
    expect(frameColors(face({ colors: null, type_line: 'Basic Land — Forest' }))).toEqual([]);
  });
});

describe('card references', () => {
  const card = { id: 10, name: "Ajani's Pridemate", zone: 'HAND' } as CardState;
  const monk = { id: 83, name: 'Monk Token', tapped: false, definition_key: whiteMonk.target } as PermanentState;

  it('uses a known definition in any visible zone and keeps name lookup for older frames', () => {
    const byName = { of: 'object', target: card.name };
    expect(cardRef(card.name, card)).toEqual({ ...byName, of: 'card' });
    expect(cardRef(card.name, { ...card, zone: 'STACK' })).toEqual(byName);
    expect(cardRef(card.name)).toEqual(byName);
    for (const zone of ['HAND', 'STACK', 'GRAVEYARD', 'EXILE']) {
      expect(cardRef(card.name, { ...card, zone, definition_key: 'card.ajani_s_pridemate' }))
        .toEqual({ of: 'key', target: 'card.ajani_s_pridemate' });
    }
    expect(cardRef(monk.name, monk)).toEqual(whiteMonk);
    const faceDown = { ...monk, face_down: true };
    expect(cardRef(monk.name, faceDown)).toBeNull();
    expect(cardRef(monk.name, faceDown, 'face')).toBeNull();
  });

  it('uses the copied definition for the face and preserves a named copy’s own art', () => {
    const copy = { ...monk, copy_of: { name: 'Monk Token' } };
    expect(cardRef(copy.name, copy)).toEqual(whiteMonk);
    const namedCopy = { ...copy, name: 'Superior Spider-Man' };
    expect(cardRef(namedCopy.name, namedCopy)).toEqual({ of: 'object', target: namedCopy.name });
    expect(cardRef(namedCopy.name, namedCopy, 'face')).toEqual(whiteMonk);
    expect(cardRef(namedCopy.name, { ...namedCopy, definition_key: undefined }, 'face'))
      .toEqual({ of: 'object', target: 'Monk Token' });
  });

  it('partitions art URLs by request kind and preserves dotted keys', () => {
    expect(artUrl(cardRef(card.name)!)).toBe('/api/card-art/art/ajani-s-pridemate.jpg?of=object');
    expect(artUrl(cardRef(card.name, card)!)).toBe('/api/card-art/art/ajani-s-pridemate.jpg?of=card');
    expect(artUrl(whiteMonk)).toBe('/api/card-art/art/token.monk_1_1_w_prowess.jpg?of=key');
    expect(artUrl(redMonk)).toBe('/api/card-art/art/token.monk.jpg?of=key');
  });
});

describe('cardFace', () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it('batches each request kind and keeps equal names backed by different definitions apart', async () => {
    const pridemate = face({ cost: '{1}{W}', colors: ['W'], type_line: 'Creature — Cat Soldier', keywords: [], power: 2, toughness: 2 });
    const shared = face({ cost: null, colors: ['W'], type_line: null, keywords: [], power: 2, toughness: 2 });
    const urls: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: string) => {
      urls.push(input);
      const of = new URL(input, 'http://academy').searchParams.get('of');
      const names = new URL(input, 'http://academy').searchParams.getAll('names');
      const body = Object.fromEntries(names.map(name => {
        if (of === 'key') return [name, face({ colors: [name === whiteMonk.target ? 'W' : 'R'] })];
        return [name, of === 'card' ? pridemate : shared];
      }));
      return new Response(JSON.stringify(body));
    }));
    const permanentFirst = ["Ajani's Pridemate", 'Tarmogoyf'];
    for (const target of permanentFirst) cardFace({ target, of: 'object' });
    for (const target of permanentFirst) cardFace({ target, of: 'card' });
    cardFace({ target: 'Plains', of: 'card' });
    cardFace(whiteMonk);
    cardFace(redMonk);
    await vi.waitFor(() => expect(frameColors(cardFace(redMonk))).toEqual(['R']));
    expect(frameColors(cardFace(whiteMonk))).toEqual(['W']);
    expect(cardFace({ target: "Ajani's Pridemate", of: 'card' })).toEqual(pridemate);
    expect(cardFace({ target: "Ajani's Pridemate", of: 'object' })).toEqual(shared);
    expect(cardFace({ target: 'Tarmogoyf', of: 'card' })).toEqual(pridemate);
    expect(urls).toHaveLength(3);
    expect(urls.some(url => url.includes('of=card') && url.includes('Plains'))).toBe(true);
    const keyQuery = new URL(urls.find(url => url.includes('of=key'))!, 'http://academy');
    expect(keyQuery.searchParams.getAll('names')).toEqual([whiteMonk.target, redMonk.target]);
  });
});

describe('art credits', () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it('keeps a named row for each successfully loaded printing of the Monk Token', async () => {
    vi.stubGlobal('window', new EventTarget());
    vi.stubGlobal('Image', class {
      onload = () => {};
      set src(_url: string) { queueMicrotask(() => this.onload()); }
    });
    const credit = (artist: string) => ({ artist, source: 'Scryfall', copyright: 'Wizards' });
    const fetchCredits = vi.fn(async (_url: string) => Response.json({
      [whiteMonk.target]: credit('White Monk artist'),
      [redMonk.target]: credit('Red Monk artist'),
    }));
    vi.stubGlobal('fetch', fetchCredits);
    for (const ref of [whiteMonk, redMonk]) {
      expect(await loadArt(artUrl(ref), ref, 'Monk Token')).toBe(true);
    }
    expect(await artCredits()).toEqual([
      { id: 'key:token.monk', name: 'Monk Token', credit: credit('Red Monk artist') },
      { id: 'key:token.monk_1_1_w_prowess', name: 'Monk Token', credit: credit('White Monk artist') },
    ]);
    const query = new URL(fetchCredits.mock.calls[0][0], 'http://academy').searchParams;
    expect(query.getAll('keys')).toEqual([whiteMonk.target, redMonk.target]);
    expect(query.has('names')).toBe(false);
  });
});
