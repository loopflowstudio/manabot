export type SearchConfig = {
  algorithm: 'local_update';
  belief: 'physical_deal';
  depth: number;
  decision_seconds: number;
  alpha: number;
  beta: number;
  prior_floor: number;
} & ({ worlds: number; rollouts?: null } | { rollouts: number; worlds?: null });

export const DEFAULT_PRIOR_FLOOR = 0.01;
export const MAX_SEARCH_WORLDS = 1024;

export interface PendingSearch {
  code: string;
  message: string;
  match_id: string;
  expected_revision: number;
}

export function parseSearchConfig(value: unknown): SearchConfig | null {
  if (value === null) return null;
  if (typeof value !== 'object') throw new Error('Invalid Search settings.');
  const { algorithm, belief, worlds, rollouts, depth, decision_seconds, alpha, beta,
    prior_floor = DEFAULT_PRIOR_FLOOR } = value as Record<string, unknown>;
  if (algorithm !== 'local_update' || belief !== 'physical_deal'
    || typeof depth !== 'number' || !Number.isInteger(depth) || depth < 1 || depth > 40
    || typeof decision_seconds !== 'number' || !(decision_seconds > 0 && decision_seconds <= 30)
    || typeof alpha !== 'number' || !Number.isFinite(alpha) || alpha < 0
    || typeof beta !== 'number' || !Number.isFinite(beta) || beta <= 0
    || typeof prior_floor !== 'number' || !(prior_floor >= 0 && prior_floor <= 1)) {
    throw new Error('Invalid Search settings.');
  }
  const settings = { algorithm, belief, depth, decision_seconds, alpha, beta, prior_floor } as const;
  if (rollouts == null && typeof worlds === 'number'
    && Number.isInteger(worlds) && worlds >= 1 && worlds <= MAX_SEARCH_WORLDS) {
    return { ...settings, worlds };
  }
  if (worlds == null && typeof rollouts === 'number' && Number.isSafeInteger(rollouts) && rollouts >= 1) {
    return { ...settings, rollouts };
  }
  throw new Error('Invalid Search budget.');
}

export function parseSearchConfigs(value: unknown): [SearchConfig | null, SearchConfig | null] {
  if (!Array.isArray(value) || value.length !== 2) {
    throw new Error('Invalid two-seat Search settings.');
  }
  return [parseSearchConfig(value[0]), parseSearchConfig(value[1])];
}
