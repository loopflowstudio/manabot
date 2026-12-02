/**
 * Printed card faces by name: mana cost, colours, type line, printed keywords and
 * printed power/toughness, from `/api/card-faces`.
 *
 * `cardFace(name, of)` is reactive: it returns the face once loaded and null
 * until then (or when the engine defines no card of that name). Names asked
 * for in the same tick are fetched in one request per kind of request, and
 * only names a viewer already sees are ever asked for, as with card art. A
 * known card in hand is asked for as a deck entry (`of=card`); anything else
 * as an object on the table, which a token or copy may share a name with. A face is printed information;
 * the frame's projection stays the authority for what a permanent is now.
 */
import { SvelteMap } from 'svelte/reactivity';
import type { NameRequest } from '$lib/card-art';
import type { CardState, PermanentState } from '$lib/types';

/**
 * A label several token definitions share ("Beast Token") answers only what
 * they all print: a field they disagree on is null, never one of them.
 */
export interface CardFace {
  /** Mana symbols as printed, `{2}{U/B}{R}`; empty for lands and tokens. */
  cost: string | null;
  /** Printed colours as letters in printed order, `['G', 'W']`; empty when colourless. */
  colors: string[] | null;
  type_line: string | null;
  keywords: string[] | null;
  power: number | null;
  toughness: number | null;
}

const faces = new SvelteMap<string, CardFace | null>();
const requested = new Set<string>();
const batches: Record<NameRequest, string[]> = { card: [], object: [] };
const key = (of: NameRequest, name: string): string => `${of}:${name}`;

export async function fetchCardFaces(names: readonly string[], of: NameRequest): Promise<Record<string, CardFace>> {
  const params = new URLSearchParams({ of });
  names.forEach(name => params.append('names', name));
  try {
    const response = await fetch(`/api/card-faces?${params}`);
    if (response.ok) return await response.json() as Record<string, CardFace>;
  } catch {
    // A face is decoration beside the projection; without one the card shows its name.
  }
  return {};
}

async function load(names: string[], of: NameRequest): Promise<void> {
  const found = await fetchCardFaces(names, of);
  for (const name of names) faces.set(key(of, name), found[name] ?? null);
}

export function cardFace(name: string | null | undefined, of: NameRequest = 'object'): CardFace | null {
  if (!name) return null;
  const id = key(of, name);
  if (!requested.has(id) && typeof fetch !== 'undefined') {
    requested.add(id);
    const batch = batches[of];
    batch.push(name);
    if (batch.length === 1) queueMicrotask(() => { const names = [...batch]; batch.length = 0; void load(names, of); });
  }
  return faces.get(id) ?? null;
}

/**
 * How a card on the board is looked up: a card in hand the viewer knows is a
 * deck entry, the one card of its name. A permanent, a spell (possibly a
 * copy) or a bare label may be a token or copy that shares the name.
 */
export function nameRequest(card: CardState | null | undefined, permanent: PermanentState | null | undefined): NameRequest {
  return card && !permanent && card.zone === 'HAND' && !card.face_down ? 'card' : 'object';
}

/** Mana symbols of a printed cost, `{2}{U/B}` → `['2', 'U/B']`. */
export function costSymbols(cost: string): string[] {
  return [...cost.matchAll(/\{([^}]+)\}/g)].map(match => match[1]);
}

const BASIC_COLORS: Record<string, string> = { Plains: 'W', Island: 'U', Swamp: 'B', Mountain: 'R', Forest: 'G' };

/**
 * The colours a card's frame is drawn in, in printed order: its printed
 * colours, or for a land without colour the colours of its basic land types
 * (a Forest's frame is green, as printed). Colours its definitions share
 * still draw when their type lines differ (Ajani's Pridemate the card and the
 * token). Empty draws the colourless frame.
 */
export function frameColors(face: CardFace | null): string[] {
  if (!face?.colors) return [];
  if (face.colors.length) return face.colors;
  if (!face.type_line || !/\bLand\b/.test(face.type_line)) return [];
  const subtypes = face.type_line.split('—')[1]?.trim().split(/\s+/) ?? [];
  return [...new Set(subtypes.map(subtype => BASIC_COLORS[subtype]).filter((color): color is string => color !== undefined))];
}
