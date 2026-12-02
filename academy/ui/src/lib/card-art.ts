/** Same-origin art requests are driven only by names already visible to a viewer. */
export type ArtCredit = { artist: string; source: string; copyright: string };
/**
 * What a name is asked for: a deck entry (`card`) is the card of that name; a
 * thing on the table (`object`) may be a card, a token or a copy of either, so
 * a name several definitions share shows no art. The server decides which.
 */
export type NameRequest = 'card' | 'object';
const requests = new Map<string, { promise: Promise<boolean>; expires: number }>();
const shown: Record<NameRequest, Set<string>> = { card: new Set(), object: new Set() };

export const CARD_BACK_URL = '/api/card-art/back.jpg';

export function artUrl(name: string, kind: 'art' | 'full' = 'art', of: NameRequest = 'object'): string {
  const slug = name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  // The request kind is part of the URL, so an image cached for one kind is
  // never reused for the other (or for a URL from before `of` existed).
  return `/api/card-art/${kind}/${slug}.jpg?of=${of}`;
}

export function loadArt(url: string, name?: string, of: NameRequest = 'object'): Promise<boolean> {
  const existing = requests.get(url);
  if (existing && existing.expires > Date.now()) return existing.promise;
  const entry = { expires: Infinity, promise: Promise.resolve(false) };
  entry.promise = new Promise<boolean>(resolve => {
    const image = new Image();
    image.onload = () => {
      if (name && !shown[of].has(name)) {
        shown[of].add(name);
        window.dispatchEvent(new Event('academy-art-loaded'));
      }
      resolve(true);
    };
    image.onerror = () => { entry.expires = Date.now() + 600_000; resolve(false); };
    image.src = url;
  });
  requests.set(url, entry);
  return entry.promise;
}

export async function artCredits(): Promise<[string, ArtCredit][]> {
  if (!shown.card.size && !shown.object.size) return [];
  const params = new URLSearchParams();
  for (const name of shown.object) params.append('names', name);
  for (const name of shown.card) params.append('cards', name);
  const response = await fetch(`/api/card-art/credits?${params}`);
  if (!response.ok) return [];
  return Object.entries(await response.json() as Record<string, ArtCredit>)
    .sort(([left], [right]) => left.localeCompare(right));
}
