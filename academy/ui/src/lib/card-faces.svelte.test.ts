import { afterEach, describe, expect, it, vi } from 'vitest';
import { artUrl } from './card-art';
import { cardFace, frameColors, nameRequest, type CardFace } from './card-faces.svelte';
import type { CardState, PermanentState } from './types';

const face = (fields: Partial<CardFace>): CardFace => ({
  cost: null, colors: null, type_line: null, keywords: null, power: null, toughness: null, ...fields,
});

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

describe('name requests', () => {
  const card = { id: 10, name: "Ajani's Pridemate", zone: 'HAND' } as CardState;

  it('asks for a known card in hand as its deck entry and anything else as an object', () => {
    expect(nameRequest(card, null)).toBe('card');
    expect(nameRequest({ ...card, zone: 'STACK' }, null)).toBe('object');
    expect(nameRequest(null, { id: 83, name: "Ajani's Pridemate" } as PermanentState)).toBe('object');
    expect(nameRequest(null, null)).toBe('object');
  });

  it('puts the request kind in every art URL, so a cached image never serves the other kind', () => {
    // Before `of` existed, `/api/card-art/art/ajani-s-pridemate.jpg` was cached immutable.
    expect(artUrl("Ajani's Pridemate")).toBe('/api/card-art/art/ajani-s-pridemate.jpg?of=object');
    expect(artUrl("Ajani's Pridemate", 'art', 'card')).toBe('/api/card-art/art/ajani-s-pridemate.jpg?of=card');
  });
});

describe('cardFace', () => {
  afterEach(() => { vi.unstubAllGlobals(); });

  it('keeps a hand card and a permanent of the same name apart in either lookup order', async () => {
    const pridemate = face({ cost: '{1}{W}', colors: ['W'], type_line: 'Creature — Cat Soldier', keywords: [], power: 2, toughness: 2 });
    const shared = face({ cost: null, colors: ['W'], type_line: null, keywords: [], power: 2, toughness: 2 });
    const urls: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (input: string) => {
      urls.push(input);
      const of = new URL(input, 'http://academy').searchParams.get('of');
      const names = new URL(input, 'http://academy').searchParams.getAll('names');
      const body = Object.fromEntries(names.map(name => [name, of === 'card' ? pridemate : shared]));
      return new Response(JSON.stringify(body));
    }));
    const permanentFirst = ["Ajani's Pridemate", 'Tarmogoyf'];
    for (const name of permanentFirst) cardFace(name, 'object');
    for (const name of permanentFirst) cardFace(name, 'card');
    cardFace('Plains', 'card');
    await vi.waitFor(() => expect(cardFace("Ajani's Pridemate", 'card')).toEqual(pridemate));
    expect(cardFace("Ajani's Pridemate", 'object')).toEqual(shared);
    expect(cardFace('Tarmogoyf', 'card')).toEqual(pridemate);
    expect(urls).toHaveLength(2);
    expect(urls.some(url => url.includes('of=card') && url.includes('Plains'))).toBe(true);
  });
});
