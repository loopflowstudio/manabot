/**
 * Printed faces from `/api/card-faces`. References asked for in the same tick
 * batch by request kind. `cardFace` reacts when its face loads. The frame's
 * projection stays the authority for a permanent's current state.
 */
import { SvelteMap } from 'svelte/reactivity';
import type { CardRef, CardRequest } from '$lib/card-art';

/**
 * A name shared by several definitions ("Beast Token") answers only what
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
const batches: Record<CardRequest, string[]> = { card: [], object: [], key: [] };
const faceId = (of: CardRequest, target: string): string => `${of}:${target}`;

export async function fetchCardFaces(targets: readonly string[], of: CardRequest): Promise<Record<string, CardFace>> {
  const params = new URLSearchParams({ of });
  targets.forEach(target => params.append('names', target));
  try {
    const response = await fetch(`/api/card-faces?${params}`);
    if (response.ok) return await response.json() as Record<string, CardFace>;
  } catch {
    // A face is decoration beside the projection; without one the card shows its name.
  }
  return {};
}

async function load(targets: string[], of: CardRequest): Promise<void> {
  const found = await fetchCardFaces(targets, of);
  for (const target of targets) faces.set(faceId(of, target), found[target] ?? null);
}

export function cardFace(ref: CardRef | null): CardFace | null {
  if (!ref) return null;
  const { of, target } = ref;
  const id = faceId(of, target);
  if (!requested.has(id) && typeof fetch !== 'undefined') {
    requested.add(id);
    const batch = batches[of];
    batch.push(target);
    if (batch.length === 1) queueMicrotask(() => { const targets = batch.splice(0); void load(targets, of); });
  }
  return faces.get(id) ?? null;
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
