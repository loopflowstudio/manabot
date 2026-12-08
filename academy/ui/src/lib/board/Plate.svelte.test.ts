import { render } from 'svelte/server';
import { expect, it } from 'vitest';
import type { PlayerState } from '$lib/types';
import Plate from './Plate.svelte';

it('reads each active player effect visibly and in the target name', () => {
  const player: PlayerState = {
    id: 0, player_index: 0, is_active: true, is_agent: true, life: 20,
    hand: [], library_count: 30, zone_counts: {}, graveyard: [], exile: [], stack: [], battlefield: [],
    effects: [
      { modification: 'CantActivatePowerUp', duration: 'EndOfTurn', timestamp: 1 },
      { modification: 'NextCreatureCastFlash', duration: 'EndOfTurn', timestamp: 2 },
      { modification: 'NextCreatureCastFlash', duration: 'EndOfTurn', timestamp: 3 },
    ],
  };
  const props = {
    player, name: 'You', caption: null, offers: [], live: true, side: 'you' as const,
    onactivate: () => {}, onzone: () => {},
  };
  const { body } = render(Plate, { props });
  expect(body).toContain('aria-label="You, 20 life, Can\'t power up, Next creature has flash"');
  expect(body).toContain(">Can't power up</span>");
  expect(body.match(/>Next creature has flash<\/span>/g)).toHaveLength(1);
  expect(render(Plate, { props: { ...props, player: { ...player, effects: [] } } }).body)
    .toContain('aria-label="You, 20 life"');
});
