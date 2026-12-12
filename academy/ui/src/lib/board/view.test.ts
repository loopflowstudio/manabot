import { readdirSync, readFileSync } from 'node:fs';

import { describe, expect, it } from 'vitest';
import { navigation } from '../../../tests/navigation';

import type { CardState, ExperienceFrame, PermanentState } from '$lib/types';
import { NO_RIBBON_OVERRIDES, fitRow, inspectableCards, footprint, handFan, handStrip, pileWidth, offerPlacements, possessive, ribbonIsOut, splitHalf, toggleRibbon, stackProvenance, stackAccessibleName, stackName, stackSubjectName, boardView, fieldItems, NO_VISIBLE_ZONE_CARDS, openZoneCards, unpilePlanned, type ZoneSelection, type PermanentItem, type PileShape, type BoardView } from './view';
import { decidesBy, shortName } from '$lib/opponent-name';
import { counterTerms, inspected, offeredCards, permissionTerms, stackInspection, type InspectBoard, type InspectSelection } from './inspect';
import { subjectNamer } from './recent';
import type { HistoryLine, HistoryTurn } from './history';
import type { Segment } from './tell';

const PLAYERS = { you: 'You', opponent: 'Heuristic' };

const FIXTURES = new URL('../../../../../managym/academy/fixtures/', import.meta.url);
const PROTOCOL = new URL('../../../../../protocol/fixtures/', import.meta.url);

/** Every retained protocol-v1 frame: anything with a projection and offers. */
function framesIn(value: unknown, found: ExperienceFrame[] = []): ExperienceFrame[] {
  if (Array.isArray(value)) value.forEach(item => framesIn(item, found));
  else if (value && typeof value === 'object') {
    const record = value as Record<string, unknown>;
    if (Array.isArray(record.offers) && record.projection && 'revision' in record) found.push(record as unknown as ExperienceFrame);
    Object.values(record).forEach(item => framesIn(item, found));
  }
  return found;
}

function load(url: URL): unknown {
  return JSON.parse(readFileSync(url, 'utf8'));
}

const retained = [FIXTURES, PROTOCOL].flatMap(dir => readdirSync(dir).filter(name => name.endsWith('.json'))
  .flatMap(name => framesIn(load(new URL(name, dir))).map(frame => ({ name, frame }))));

function permanents(view: BoardView): PermanentItem[] {
  return [view.you, view.opponent].flatMap(side => [...side.creatures, ...side.support])
    .flatMap(pile => pile.items).flatMap(item => [item, ...item.attached]);
}

describe('boardView over every retained frame', () => {
  it('covers each retained navigation family', () => {
    expect(retained.map(({ frame }) => frame.action_space)).toEqual(expect.arrayContaining(
      ['CHOOSE_TARGET', 'LEARN', 'DISCARD', 'DECLARE_BLOCKER', 'PAY_OR_NOT'],
    ));
  });

  it.each(retained.map(({ name, frame }) => [`${name} r${frame.revision} ${frame.action_space}`, frame] as const))(
    '%s: every offer is listed once and drawn at least once',
    (_, frame) => {
      const view = boardView(frame, PLAYERS);
      expect(view.list.map(placed => placed.offer.id)).toEqual(frame.offers.map(offer => offer.id));
      expect(view.list.map(placed => placed.number)).toEqual(frame.offers.map((_, index) => index + 1));
      const placements = offerPlacements(view);
      for (const offer of frame.offers) expect(placements.get(offer.id) ?? 0, offer.label).toBeGreaterThanOrEqual(1);
    },
  );

  it.each(retained.map(({ name, frame }) => [`${name} r${frame.revision}`, frame] as const))(
    '%s: every permanent is drawn exactly once',
    (_, frame) => {
      const drawn = permanents(boardView(frame, PLAYERS)).map(item => item.permanent.id).sort((a, b) => a - b);
      const expected = [...frame.projection.agent.battlefield, ...frame.projection.opponent.battlefield]
        .map(permanent => permanent.id).sort((a, b) => a - b);
      expect(drawn).toEqual(expected);
    },
  );
});

describe('what is committed to the pending cost', () => {
  const pay = retained.map(({ frame }) => frame)
    .find(frame => frame.projection.decision_context && frame.projection.agent.battlefield.length >= 2)!;
  const [ogre, other] = pay.projection.agent.battlefield;
  const paying: ExperienceFrame = { ...pay, projection: { ...pay.projection, decision_context: { ...pay.projection.decision_context!, paid: [
    { phrase: `sacrificed ${ogre.name}`, object: { entity_id: 0, subject: { kind: 'object', id: { entity: ogre.id, incarnation: 0 } }, display_id: ogre.id, label: ogre.name ?? '' } },
    { phrase: 'exiled Opt to delve' },
  ] } } };

  it('marks the permanent that paid with the engine\'s phrase, alone in its pile', () => {
    const view = boardView(paying, PLAYERS);
    const marked = permanents(view).filter(item => item.paid !== null);
    expect(marked.map(item => [item.permanent.id, item.paid])).toEqual([[ogre.id, `sacrificed ${ogre.name}`]]);
    const pile = [...view.you.creatures, ...view.you.support].find(candidate => candidate.items.some(item => item.permanent.id === ogre.id))!;
    expect(pile.items.map(item => item.permanent.id)).toEqual([ogre.id]);
    expect(permanents(view).find(item => item.permanent.id === other.id)?.paid).toBeNull();
  });

  it('marks nothing when nothing has paid', () => {
    expect(permanents(boardView(pay, PLAYERS)).every(item => item.paid === null)).toBe(true);
  });
});

describe('where decisions land', () => {
  it('names players in target choices as the board names them', () => {
    const bolt = (load(new URL('bolt-target.json', PROTOCOL)) as { recovery: { frame: ExperienceFrame } }).recovery.frame;
    const view = boardView(bolt, PLAYERS);
    expect(view.list.map(placed => placed.offer.label)).toEqual(['Target yourself', 'Target Heuristic']);
    expect(view.you.offers.map(placed => placed.offer.label)).toEqual(['Target yourself']);
    expect(view.opponent.offers.map(placed => placed.offer.label)).toEqual(['Target Heuristic']);
    // Watching a bot's seat names it, not "yourself"; seats in trigger labels are named too.
    const watched = boardView({ ...bolt, offers: [...bolt.offers, { ...bolt.offers[0], id: 2, label: 'Put on stack next — X — event: Seat 2' }] },
      { you: 'Search 64', opponent: 'Heuristic' });
    expect(watched.list.map(placed => placed.offer.label)).toEqual(['Target Search 64', 'Target Heuristic', 'Put on stack next — X — event: Heuristic']);
  });

  it('puts targets on the permanents they target', () => {
    const view = boardView(navigation.CHOOSE_TARGET.frame, PLAYERS);
    const targeted = permanents(view).filter(item => item.offers.length);
    expect(targeted.map(item => item.permanent.id).sort()).toEqual(
      navigation.CHOOSE_TARGET.frame.offers.map(offer => offer.focus[0]).sort());
    expect(view.tray).toEqual([]);
  });

  it('puts payment taps on lands and the payment on the primary button', () => {
    const view = boardView(navigation.PAY_OR_NOT.frame, PLAYERS);
    const lands = view.you.support.flatMap(pile => pile.items).filter(item => item.offers.length);
    expect(lands.flatMap(item => item.offers.map(placed => placed.offer.label)))
      .toEqual(expect.arrayContaining(['Tap Forest for {G}', 'Tap Plains for {W}']));
    expect(view.primary?.offer.label).toBe('Pay the cost');
  });

  it('draws Learn: discards on hand cards, Lessons in the tray by name, declining as a button', () => {
    const view = boardView(navigation.LEARN.frame, PLAYERS);
    expect(view.you.hand.filter(item => item.offers.length)).toHaveLength(5);
    expect(view.tray.map(item => item.name)).toEqual(['Accumulate Wisdom', 'Firebending Lesson', "It'll Quench Ya!"]);
    expect(view.buttons.map(placed => placed.offer.label)).toEqual(['Decline Learn']);
    // A click on the Learn spell on the stack never declines.
    expect(view.stack.flatMap(item => item.offers)).toEqual([]);
  });

  it('draws a top-seat chooser\'s offers on its own hand, and unseen hand cards as backs', () => {
    const { frame } = navigation.LEARN;
    const { agent, opponent } = frame.projection;
    // The same decision seen from the other seat's side of the table, hands face-up.
    const view = boardView({ ...frame, projection: { ...frame.projection, agent: opponent, opponent: agent } }, PLAYERS);
    expect(view.opponent.hand.filter(item => item.offers.length)).toHaveLength(5);
    expect(view.opponent.hiddenHand).toBe(0);
    expect(view.tray.map(item => item.name)).toEqual(['Accumulate Wisdom', 'Firebending Lesson', "It'll Quench Ya!"]);
    const discards = frame.offers.filter(offer => offer.action_type === 'LEARN_DISCARD');
    expect([...new Set(view.opponent.hand.flatMap(item => item.offers.map(placed => placed.offer.id)))].sort())
      .toEqual(discards.map(offer => offer.id).sort());
    // Closed: the count stays, the cards are backs, and their offers fall back to the tray.
    const closed = boardView({ ...frame, projection: { ...frame.projection, agent: opponent,
      opponent: { ...agent, hand: [], hand_hidden_count: agent.hand.length, zone_counts: { ...agent.zone_counts, HAND: agent.hand.length } } } }, PLAYERS);
    expect(closed.opponent.hand).toEqual([]);
    expect(closed.opponent.hiddenHand).toBe(agent.hand.length);
    expect(closed.tray.length).toBe(view.tray.length + 4);
  });

  it('shows inspected hand cards on the hand ribbon and keeps exile offers in the tray', () => {
    const frame = structuredClone(navigation.PAY_OR_NOT.frame);
    const { agent, opponent } = frame.projection;
    const base = { registry_key: 0, power: 0, toughness: 0, mana_value: 1, types: agent.hand[0]?.types ?? ({} as never) };
    const stashed = { ...base, id: 9001, name: 'Lightning Bolt', zone: 'EXILE', owner_id: opponent.id, text_box: 'Deal 3.',
      counters: { stash: 1 }, cast_permission: { player_id: agent.id, cost: '{R}', own_turn_only: true, any_mana: true } };
    const flameshaped = { ...base, id: 9002, name: 'Mountain', zone: 'EXILE', owner_id: agent.id, face_down: true,
      cast_permission: { player_id: agent.id, face_down: true, condition: 'you control a Wizard' } };
    const controlled = { ...base, id: 9003, name: 'Island', zone: 'HAND', owner_id: opponent.id };
    opponent.exile = [...opponent.exile, stashed];
    agent.exile = [...agent.exile, flameshaped];
    agent.inspected = [controlled];
    opponent.hand = [];
    opponent.zone_counts.HAND = 3;
    const offer = frame.offers.find(candidate => !['pass_priority', 'pay'].includes(candidate.verb))!;
    frame.offers = [9001, 9002, 9003].map((id, index) => ({ ...offer, id: index + 1, subjects: [], focus: [id], label: `Play ${id}` }));
    const view = boardView(frame, PLAYERS);
    expect(view.tray.map(item => [item.name, item.card?.id])).toEqual([
      ['Lightning Bolt', 9001], ['Mountain', 9002]]);
    const player = (id: number) => id === agent.id ? 'You' : 'Heuristic';
    expect(counterTerms(view.tray[0].card?.counters)).toEqual(['1 stash counter']);
    expect(permissionTerms(view.tray[0].card, () => 'source', player)[0]).toContain('spending mana of any type');
    expect(permissionTerms(view.tray[1].card, () => 'source', player)[0]).toContain('only if you control a Wizard');
    expect(view.opponent.hiddenHand).toBe(2);
    expect(view.opponent.hand.map(item => [item.card.id, item.offers.length])).toEqual([[9003, 1]]);
    expect(boardView({ ...frame, offers: [] }, PLAYERS).opponent.hand[0].card.id).toBe(9003);
  });

  it('asks about one blocker: blocks on attackers, not blocking as a button', () => {
    const view = boardView(navigation.DECLARE_BLOCKER.frame, PLAYERS);
    const blocker = navigation.DECLARE_BLOCKER.frame.offers[0].focus[0];
    expect(view.asked).toEqual(new Set([blocker]));
    expect(view.buttons.map(placed => placed.offer.label)).toEqual(['Callous Inspector: do not block']);
    const attackers = view.opponent.creatures.flatMap(pile => pile.items).filter(item => item.offers.length);
    expect(attackers.length).toBe(1);
    expect(view.primary).toBeNull();
  });

  it('attacks by clicking the creature asked about; declining stays a button', () => {
    const frame = structuredClone(navigation.DECLARE_BLOCKER.frame);
    const creature = frame.offers[0].subjects![0].object;
    frame.action_space = 'DECLARE_ATTACKER';
    frame.projection.decision_context = undefined;
    frame.offers = [
      { ...frame.offers[0], id: 0, verb: 'declare_attackers', action_type: 'DECLARE_ATTACKER',
        label: `Attack with ${creature.label}`, focus: [creature.display_id], subjects: [{ role: 'source', object: creature }] },
      { ...frame.offers[0], id: 1, verb: 'declare_attackers', action_type: 'DECLARE_ATTACKER',
        label: `Do not attack with ${creature.label}`, focus: [creature.display_id], subjects: [{ role: 'choice', object: creature }] },
    ];
    const view = boardView(frame, PLAYERS);
    const attacker = permanents(view).find(item => item.permanent.id === creature.display_id)!;
    expect(attacker.offers.map(placed => placed.offer.label)).toEqual([frame.offers[0].label]);
    expect(view.buttons.map(placed => placed.offer.label)).toEqual([frame.offers[1].label]);
    expect(view.asked.has(creature.display_id)).toBe(true);
  });

  it('keeps combat damage amounts as buttons and asks about the attacker and blocker', () => {
    const frame = structuredClone(navigation.DECLARE_BLOCKER.frame);
    const [blocker, attacker] = frame.offers[0].subjects!.map(subject => subject.object);
    frame.action_space = 'MODAL';
    frame.projection.decision_context = { ...frame.projection.decision_context!, stage: 'assign_combat_damage', source: null };
    frame.offers = [1, 2].map((amount, id) => ({ ...frame.offers[0], id, verb: 'choose', action_type: 'MODAL_CHOOSE_MODE',
      label: `Attacker assigns ${amount} to Blocker`, focus: [attacker.display_id, blocker.display_id],
      subjects: [attacker, blocker].map(object => ({ role: 'choice', object })) }));
    const view = boardView(frame, PLAYERS);
    expect(view.buttons.map(placed => placed.offer.label)).toEqual(['Attacker assigns 1 to Blocker', 'Attacker assigns 2 to Blocker']);
    expect(permanents(view).flatMap(item => item.offers)).toEqual([]);
    expect(view.asked).toEqual(new Set([attacker.display_id, blocker.display_id]));
  });

  it('takes each land the payer would tap out of its pile', () => {
    const view = boardView(navigation.CHOOSE_TARGET.frame, PLAYERS);
    const pile = [...view.you.support].find(candidate => candidate.items.length > 2)!;
    const planned = new Map([[pile.items[0].permanent.id, 1]]);
    const split = unpilePlanned([pile], planned);
    expect(split.map(candidate => candidate.items.length)).toEqual([1, pile.items.length - 1]);
    expect(split[0].items[0].permanent.id).toBe(pile.items[0].permanent.id);
    expect(unpilePlanned([pile], new Map())).toEqual([pile]);
  });

  it('keeps permanents with different loyalty activation histories separately inspectable', () => {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    const agent = frame.projection.agent;
    const token = { ...agent.battlefield[0], id: 9001, name: 'Jace', printed_loyalty: 0, counters: { loyalty: 2 } };
    agent.battlefield = [token, { ...token, id: 9002, loyalty_activated_this_turn: true }];
    frame.offers = [];
    const side = boardView(frame, PLAYERS).you;
    expect([...side.support, ...side.creatures].map(pile => pile.items.length)).toEqual([1, 1]);
  });

  it('separates lands with different entry choices', () => {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    const lands = boardView(frame, PLAYERS).you.support.find(pile => pile.items.length > 2)!.items;
    for (const [i, { permanent }] of lands.entries()) {
      permanent.name = 'Uncharted Haven';
      permanent.chosen = i === 0 ? 'color Red' : 'color Blue';
    }
    const piles = boardView(frame, PLAYERS).you.support.filter(pile => pile.items[0].permanent.name === 'Uncharted Haven');
    expect(piles.map(pile => pile.items.length).sort((a, b) => a - b)).toEqual([1, lands.length - 1]);
  });

  it('piles only copies with the same effective abilities and state', () => {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    const copies: Partial<PermanentState>[] = [
      {}, {}, { keywords: ['defender'] }, { keywords: ['defender'], attacks_despite_defender: true },
      { keywords: ['defender'], keyword_grants: { defender: { source: 'Shield' } } },
      { keyword_abilities: [{ label: 'Firebending 1' }] }, { granted_firebending: 1 },
      { keyword_abilities: [{ label: 'Prowess' }] }, { keyword_abilities: [{ label: 'Prowess', granted: true }] },
      { restrictions: [{ kind: 'cant_block' }] }, { abilities_lost: true },
    ];
    frame.offers = [];
    frame.projection.agent.battlefield = copies.map((extra, index) => ({
      id: 1000 + index, name: 'Soldier', controller_id: 0, tapped: false, damage: 0, summoning_sick: false,
      power: 1, toughness: 1, base_power: 1, base_toughness: 1, plus1_counters: 0, is_token: true, ...extra,
    }));
    const piles = boardView(frame, PLAYERS).you.creatures;
    expect(piles.map(pile => pile.items.map(item => item.permanent.id))).toEqual([
      [1000, 1001], ...copies.slice(2).map((_, i) => [1002 + i]),
    ]);
  });

  it('separates same-name Monk Tokens by definition and still piles copies of one definition', () => {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    const monk: PermanentState = {
      id: 1000, name: 'Monk Token', definition_key: 'token.monk_1_1_w_prowess', controller_id: 0,
      tapped: false, damage: 0, summoning_sick: false, power: 1, toughness: 1,
      base_power: 1, base_toughness: 1, plus1_counters: 0, is_token: true, keyword_abilities: [{ label: 'Prowess' }],
    };
    frame.offers = [];
    frame.projection.agent.battlefield = [
      monk, { ...monk, id: 1001, definition_key: 'token.monk' }, { ...monk, id: 1002 },
    ];
    const piles = boardView(frame, PLAYERS).you.creatures;
    expect(piles.map(pile => pile.items.map(item => item.permanent.id))).toEqual([[1000, 1002], [1001]]);
  });

  it('draws an opponent\'s Aura with the creature of yours it enchants', () => {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    const host = frame.projection.agent.battlefield[0];
    const aura = { ...host, id: 9001, name: 'Watery Grasp', attached_to: host.id };
    frame.projection.opponent.battlefield.push(aura);
    const view = boardView(frame, PLAYERS);
    const held = permanents(view).find(item => item.permanent.id === host.id)!;
    expect(held.attached.map(item => item.permanent.id)).toEqual([9001]);
    const theirs = [...view.opponent.support, ...view.opponent.creatures].flatMap(pile => pile.items);
    expect(theirs.some(item => item.permanent.id === 9001)).toBe(false);
  });

  it('draws an Aura enchanting a player first in that player\'s support row, naming whom it enchants', () => {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    const { agent, opponent } = frame.projection;
    const base = agent.battlefield[0];
    const curse = { ...base, id: 9002, name: "Sinner's Judgment", controller_id: agent.id, attached_to: opponent.id,
      power: null, toughness: null, base_power: null, base_toughness: null,
      types: { is_creature: false, is_land: false, is_spell: false, is_artifact: false, is_enchantment: true, is_planeswalker: false, is_battle: false } };
    agent.battlefield.push(curse);
    const view = boardView(frame, PLAYERS);
    const lead = view.opponent.support[0].items;
    expect(lead.map(item => item.permanent.id)).toEqual([9002]);
    expect(lead[0].enchanting).toBe(PLAYERS.opponent);
    const yours = [...view.you.support, ...view.you.creatures].flatMap(pile => pile.items);
    expect(yours.some(item => item.permanent.id === 9002)).toBe(false);
    expect(fieldItems(view.opponent).filter(item => item.permanent.id === 9002)).toHaveLength(1);
  });

  it('fans identical lands into one pile, keeping each copy', () => {
    const view = boardView(navigation.CHOOSE_TARGET.frame, PLAYERS);
    const piles = [...view.you.support, ...view.you.creatures];
    expect(piles.some(pile => pile.items.length > 1)).toBe(true);
    expect(piles.flatMap(pile => pile.items).length).toBe(navigation.CHOOSE_TARGET.frame.projection.agent.battlefield.length);
  });

  it('keeps a land that entered under a different player’s control distinguishable', () => {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    const lands = boardView(frame, PLAYERS).you.support.find(pile => pile.items.length > 1)!;
    const land = lands.items[0].permanent;
    land.entry_controller_id = frame.projection.opponent.id;
    const after = boardView(frame, PLAYERS).you.support.find(pile => pile.items.some(item => item.permanent.id === land.id))!;
    expect(after.items.map(item => item.permanent.id)).toEqual([land.id]);
  });

  it('places folded offer aliases on drawn copies on the board and in hand, keeping piles whole and trays deduplicated', () => {
    const frame = structuredClone(navigation.PAY_OR_NOT.frame);
    const { agent, opponent } = frame.projection;
    const basePerm = agent.battlefield[0];
    const plains = [501, 502, 503].map(id => ({
      ...basePerm,
      id,
      name: 'Plains',
      controller_id: agent.id,
      tapped: false,
      damage: 0,
      summoning_sick: false,
      power: null,
      toughness: null,
      base_power: null,
      base_toughness: null,
      plus1_counters: 0,
      attached_to: undefined,
      effects: undefined,
      copy_of: undefined,
      types: { is_creature: false, is_land: true, is_spell: false, is_artifact: false, is_enchantment: false, is_planeswalker: false, is_battle: false },
    }));
    const handBase = agent.hand[0] ?? {
      id: 0, registry_key: 1, name: 'Youthful Knight', zone: 'HAND', owner_id: agent.id,
      power: 2, toughness: 1, mana_value: 2,
      types: { is_creature: true, is_land: false, is_spell: true, is_artifact: false, is_enchantment: false, is_planeswalker: false, is_battle: false },
    };
    const knights = [601, 602].map(id => ({ ...handBase, id, name: 'Youthful Knight', zone: 'HAND' }));
    const graveCards = [701, 702].map(id => ({ ...handBase, id, name: 'Mountain', zone: 'GRAVEYARD' }));
    agent.battlefield = plains;
    opponent.battlefield = [];
    agent.hand = knights;
    agent.graveyard = graveCards;
    frame.projection.decision_context = undefined;
    const ref = (id: number) => ({
      kind: 'object' as const,
      id: { entity: id, incarnation: 0 },
    });
    const obj = (id: number, label: string) => ({
      entity_id: id,
      subject: ref(id),
      display_id: id,
      label,
    });
    const baseOffer = frame.offers[0];
    frame.offers = [
      {
        ...baseOffer,
        id: 0,
        verb: 'activate',
        action_type: 'TAP_FOR_COST',
        label: 'Tap Plains for {W}',
        confirm_label: 'Tap Plains for {W}',
        source: null,
        subjects: [{ role: 'choice', object: obj(501, 'Plains') }],
        aliases: [ref(502), ref(503)],
        focus: [501],
      },
      {
        ...baseOffer,
        id: 1,
        verb: 'cast',
        action_type: 'PRIORITY_CAST_SPELL',
        label: 'Cast Youthful Knight',
        confirm_label: 'Cast Youthful Knight',
        source: ref(601),
        subjects: [{ role: 'source', object: obj(601, 'Youthful Knight') }],
        aliases: [ref(602)],
        focus: [601],
      },
      {
        ...baseOffer,
        id: 2,
        verb: 'choose',
        action_type: 'SELECT_CARD',
        label: 'Select Mountain',
        confirm_label: 'Select Mountain',
        source: null,
        subjects: [{ role: 'choice', object: obj(701, 'Mountain') }],
        aliases: [ref(702)],
        focus: [701],
      },
    ];

    const view = boardView(frame, PLAYERS);
    // Rail lists each canonical offer once.
    expect(view.list.map(placed => placed.offer.id)).toEqual([0, 1, 2]);
    // All three Plains share one pile and every copy carries the canonical offer.
    expect(view.you.support).toHaveLength(1);
    expect(view.you.support[0].items.map(item => item.permanent.id)).toEqual([501, 502, 503]);
    for (const item of view.you.support[0].items) {
      expect(item.offers.map(placed => placed.offer.id)).toEqual([0]);
    }
    // Both copies in hand carry the canonical cast offer.
    expect(view.you.hand.map(item => [item.card.id, item.offers.map(placed => placed.offer.id)])).toEqual([
      [601, [1]],
      [602, [1]],
    ]);
    // Graveyard aliases never duplicate tray cards.
    expect(view.tray).toHaveLength(1);
    expect(view.tray[0].placed.offer.id).toBe(2);
    expect(view.tray[0].card?.id).toBe(701);
  });
});

describe('fitRow', () => {
  const limits = { gap: 8, minCard: 44, maxCard: 140, maxLines: 3 };
  const pile = (n: number, tapped = false): PileShape => Array(n).fill(tapped);
  const upright = (n: number): PileShape[] => Array.from({ length: n }, () => pile(1));

  it('uses the full height for a small board, at a printed card\'s proportions', () => {
    const fit = fitRow(upright(3), 800, 150, limits);
    expect(fit.lines).toBe(1);
    expect(fit.card).toBe(Math.floor(150 * 63 / 88));
  });

  it('reserves a tapped card\'s sideways width, so tapping can shrink a full row', () => {
    const width = 3 * 100 + 2 * 8;
    expect(fitRow(upright(3), width, 140, limits).card).toBe(100);
    const tapped = fitRow([pile(1, true), pile(1), pile(1)], width, 140, limits);
    expect(tapped.card).toBeLessThan(100);
    expect(footprint(tapped.card, true) + 2 * tapped.card + 2 * 8).toBeLessThanOrEqual(width);
  });

  it('measures a pile by its widest reach', () => {
    expect(pileWidth(pile(3), 100, 22)).toBe(144);
    expect(pileWidth(pile(3, true), 100, 22)).toBe(44 + footprint(100, true));
    // An untapped Aura on a tapped creature: the creature lies wider than the Aura's offset.
    expect(pileWidth([true, false], 100, 22)).toBe(footprint(100, true));
  });

  it('keeps twenty-four distinct creatures readable by wrapping', () => {
    const fit = fitRow(upright(24), 820, 300, limits);
    expect(fit.overflow).toBe(false);
    expect(fit.card).toBeGreaterThanOrEqual(55);
    expect(fit.lines).toBeGreaterThan(1);
  });

  it('fits a pile of twelve lands in less width than twelve cards', () => {
    const piled = fitRow([pile(12)], 400, 120, limits);
    const spread = fitRow(upright(12), 400, 120, limits);
    expect(piled.card).toBeGreaterThan(spread.card);
  });

  it('reports overflow only past the smallest size', () => {
    expect(fitRow(upright(80), 600, 100, limits).overflow).toBe(true);
  });

  it('finds the same largest card as trying every size', () => {
    // Every card size from the largest down, as a person would by eye: the first that fits wins.
    const walk = (piles: PileShape[], width: number, height: number) => {
      let best: { card: number; lines: number } | null = null;
      for (let lines = 1; lines <= limits.maxLines; lines += 1) {
        const lineHeight = (height - limits.gap * (lines - 1)) / lines;
        for (let card = Math.min(limits.maxCard, Math.floor(lineHeight * 63 / 88)); card >= limits.minCard; card -= 1) {
          const fan = Math.max(8, Math.round(card * 0.22));
          let used = 0, needed = 1;
          for (const shape of piles) {
            const w = Math.max(...shape.map((turned, index) => index * fan + (turned ? Math.round(card * 88 / 63) : card)));
            if (used > 0 && used + limits.gap + w > width) { needed += 1; used = w; } else used += (used > 0 ? limits.gap : 0) + w;
          }
          if (needed <= lines) { if (!best || card > best.card) best = { card, lines }; break; }
        }
      }
      return best;
    };
    let seed = 7;
    const random = (n: number) => { seed = (seed * 1103515245 + 12345) % 2 ** 31; return seed % n; };
    for (let trial = 0; trial < 400; trial += 1) {
      const piles = Array.from({ length: 1 + random(30) }, () => pile(1 + (random(4) === 0 ? random(9) : 0), random(3) === 0));
      const width = 200 + random(1000), height = 40 + random(400);
      const fit = fitRow(piles, width, height, limits);
      const expected = walk(piles, width, height);
      expect(fit.overflow ? null : { card: fit.card, lines: fit.lines }).toEqual(expected);
    }
  });
});

describe('splitHalf', () => {
  const limits = { gap: 6, creatures: { gap: 8, minCard: 40, maxCard: 132, maxLines: 3 }, support: { gap: 8, minCard: 36, maxCard: 104, maxLines: 2 } };
  const upright = (n: number): PileShape[] => Array.from({ length: n }, () => [false]);

  it('gives a crowded creature row the height a few land piles do not need', () => {
    const split = splitHalf(upright(18), [Array(5).fill(false), Array(5).fill(false)], 840, 280, limits);
    expect(split.creatures).toBeGreaterThan(280 * 0.58);
    expect(split.creatureFit.card).toBeGreaterThanOrEqual(60);
    expect(split.creatureFit.overflow || split.supportFit.overflow).toBe(false);
  });

  it('keeps lands readable when there are no creatures', () => {
    const split = splitHalf([], upright(8), 840, 280, limits);
    expect(split.supportFit.card).toBeGreaterThan(80);
  });
});

describe('the spell being cast', () => {
  it('is on top of the stack while it is paid for, not in the hand', () => {
    const frame = structuredClone(navigation.PAY_OR_NOT.frame);
    const source = frame.projection.decision_context!.source!;
    const { agent } = frame.projection;
    const card = agent.stack.find(candidate => candidate.id === source.display_id)!;
    agent.stack = agent.stack.filter(candidate => candidate !== card);
    agent.hand.push({ ...card, zone: 'HAND' });
    frame.projection.stack_objects = frame.projection.stack_objects!.filter(entry => entry.object_id !== card.id);
    expect(frame.projection.decision_context!.announcing).toBe('spell');
    const view = boardView(frame, PLAYERS);
    expect(view.stack[0].announcing).toBe('spell');
    expect(view.stack[0].card?.id).toBe(source.display_id);
    expect(view.stack[0].entry.label).toBe(source.label);
    expect(view.stack.length).toBe((frame.projection.stack_objects ?? []).length + 1);
    expect(view.you.hand.map(item => item.card.id)).not.toContain(source.display_id);
  });

  it('marks the spell already on the stack instead of drawing it twice', () => {
    const frame = navigation.PAY_OR_NOT.frame;
    const source = frame.projection.decision_context!.source!;
    const entry = frame.projection.stack_objects!.find(candidate => candidate.object_id === source.display_id)!;
    const view = boardView(frame, PLAYERS);
    expect(view.stack).toHaveLength(frame.projection.stack_objects!.length);
    expect(view.stack[0]).toMatchObject({ announcing: 'spell', card: { id: source.display_id }, entry: { id: entry.id } });
  });

  it('draws a spell announced from outside the hand with its card', () => {
    const frame = structuredClone(navigation.PAY_OR_NOT.frame);
    const source = frame.projection.decision_context!.source!;
    const agent = frame.projection.agent;
    const card = agent.stack.find(candidate => candidate.id === source.display_id)!;
    agent.stack = agent.stack.filter(candidate => candidate !== card);
    frame.projection.stack_objects = frame.projection.stack_objects!.filter(entry => entry.object_id !== card.id);
    agent.graveyard.push({ ...card, zone: 'GRAVEYARD' });
    const view = boardView(frame, PLAYERS);
    expect(view.stack[0]).toMatchObject({ announcing: 'spell', card: { id: source.display_id } });
  });

  it('names an ability being activated by its source and leaves the source on the battlefield', () => {
    const frame = structuredClone(navigation.PAY_OR_NOT.frame);
    const land = frame.projection.agent.battlefield[0];
    const context = frame.projection.decision_context!;
    context.announcing = 'activated_ability';
    context.source = { entity_id: land.id, subject: { kind: 'object', id: { entity: land.id, incarnation: 0 } }, display_id: land.id, label: land.name ?? "Land" };
    const view = boardView(frame, PLAYERS);
    expect(view.stack[0]).toMatchObject({ announcing: 'activated_ability', card: null, entry: { source_permanent: land.id } });
    expect(stackName(view.stack[0])).toBe(`${possessive(land.name ?? 'Land')} ability`);
    expect(permanents(view).map(item => item.permanent.id)).toContain(land.id);
  });

  it('keeps stack_objects in top-first authority order so index 0 truly resolves next', () => {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    frame.projection.decision_context = undefined;
    frame.projection.stack_objects = [
      { id: 202, kind: 'triggered_ability', controller: 0, label: 'Momo, Friendly Flier — trigger' },
      { id: 201, kind: 'triggered_ability', controller: 1, label: 'Jet, Freedom Fighter — trigger' },
    ];
    const view = boardView(frame, PLAYERS);
    expect(view.stack.map(item => item.entry.id)).toEqual([202, 201]);
  });

  /** Two Opts: native stack 85 is card 73, stack 84 is card 23. */
  function twoOpts(objectIds: boolean): ExperienceFrame {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    frame.projection.decision_context = undefined;
    const base = frame.projection.agent.hand[0];
    frame.projection.agent.stack = [23, 73].map(id => ({ ...base, id, name: 'Opt', zone: 'STACK' }));
    frame.projection.opponent.stack = [];
    frame.projection.stack_objects = [
      { id: 85, kind: 'spell', controller: 0, label: 'Opt', ...(objectIds ? { object_id: 73 } : {}) },
      { id: 84, kind: 'spell', controller: 0, label: 'Opt', ...(objectIds ? { object_id: 23 } : {}) },
    ];
    return frame;
  }

  it('joins each spell to its card by object id', () => {
    const view = boardView(twoOpts(true), PLAYERS);
    expect(view.stack.map(item => [item.entry.id, item.card?.id])).toEqual([[85, 73], [84, 23]]);
    const text = view.stack[0].card?.text_box ?? null;
    expect(view.stack.map(stackInspection)).toMatchObject([
      { name: 'Opt', text, card: { id: 73 } },
      { name: 'Opt', text, card: { id: 23 } },
    ]);
  });

  it('leaves two same-named spells of an older frame unjoined rather than guess, and lists each once', () => {
    const view = boardView(twoOpts(false), PLAYERS);
    expect(view.stack.map(item => [item.entry.id, item.card])).toEqual([[85, null], [84, null]]);
    // Each still previews by its recorded name, with no card's text or ids.
    expect(view.stack.map(stackInspection)).toEqual([
      { name: 'Opt', text: null },
      { name: 'Opt', text: null },
    ]);
  });

  it('joins a lone spell of an older frame by its name', () => {
    const frame = twoOpts(false);
    frame.projection.agent.stack = frame.projection.agent.stack.slice(0, 1);
    frame.projection.stack_objects = frame.projection.stack_objects!.slice(0, 1);
    expect(boardView(frame, PLAYERS).stack.map(item => item.card?.id)).toEqual([23]);
  });

  it('quotes an ability\'s whole recorded text and pictures its source while that is on the battlefield', () => {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    frame.projection.decision_context = undefined;
    const source = frame.projection.agent.battlefield[0];
    // The native trigger description is "<source> — <event>: <effect>", recorded whole.
    const trigger = 'Dragon Token — Whenever this attacks: add one {R}';
    frame.projection.stack_objects = [
      { id: 90, kind: 'triggered_ability', controller: 0, label: trigger, source_permanent: source.id, source_object: source.id },
      { id: 89, kind: 'activated_ability', controller: 0, label: 'You gain 3 life', source_permanent: 9999 },
    ];
    const [present, departed] = boardView(frame, PLAYERS).stack;
    expect(stackName(present)).toBe(`“${trigger}”`);
    expect(stackAccessibleName(present)).toBe(`Triggered ability “${trigger}”`);
    expect(present.source?.id).toBe(source.id);
    expect(stackSubjectName(present)).toBe(source.name);
    expect(stackName(departed)).toBe('“You gain 3 life”');
    expect(stackAccessibleName(departed)).toBe('Activated ability “You gain 3 life”');
    expect(departed.source).toBeNull();
    expect(stackSubjectName(departed)).toBeNull();
    // Unlike an unjoined spell, a departed source's ability is titled by its kind and quotes its text.
    expect(stackInspection(departed)).toEqual({ name: 'Activated ability', text: 'You gain 3 life', ability: true });
  });

  /** Cityscape Leveler (card 8, stack 94) under its cast trigger (stack 95). */
  function leveler(sourceObject: boolean): ExperienceFrame {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    frame.projection.decision_context = undefined;
    const base = frame.projection.agent.hand[0];
    frame.projection.agent.stack = [{ ...base, id: 8, name: 'Cityscape Leveler', zone: 'STACK' }];
    frame.projection.opponent.stack = [];
    frame.projection.stack_objects = [
      { id: 95, kind: 'triggered_ability', controller: 0, label: 'Cityscape Leveler — When you cast this spell: destroy up to one target nonland permanent',
        ...(sourceObject ? { source_object: 8 } : {}) },
      { id: 94, kind: 'spell', controller: 0, label: 'Cityscape Leveler', object_id: 8 },
    ];
    return frame;
  }

  it('links a cast trigger to its source spell on the stack', () => {
    const [trigger, spell] = boardView(leveler(true), PLAYERS).stack;
    expect(trigger.source?.id).toBe(8);
    expect(trigger.source).toBe(spell.card);
    expect(stackSubjectName(trigger)).toBe('Cityscape Leveler');
  });

  it('keeps a cast trigger\'s text but no source once its spell has left the stack', () => {
    const frame = leveler(false);
    frame.projection.agent.stack = [];
    frame.projection.stack_objects = frame.projection.stack_objects!.slice(0, 1);
    const [trigger] = boardView(frame, PLAYERS).stack;
    expect(trigger.source).toBeNull();
    expect(stackSubjectName(trigger)).toBeNull();
    expect(stackName(trigger)).toContain('destroy up to one target nonland permanent');
  });

  /**
   * Seed 23's three-entry stop: the opponent's Counterspell (96) targets the
   * Leveler spell (94), whose cast trigger (95) targets a Beast token (85).
   * Afterwards the stack is empty and the Beast has died.
   */
  function countered(): { stop: ExperienceFrame; now: ExperienceFrame } {
    const stop = leveler(true);
    const beast = { ...stop.projection.agent.battlefield.find(item => item.name === 'Wind Drake')!, id: 85, name: 'Beast Token', controller_id: 1, text_box: '' };
    stop.projection.opponent.battlefield = [beast];
    const base = stop.projection.agent.hand[0];
    stop.projection.opponent.stack = [{ ...base, id: 9, name: 'Counterspell', owner_id: 1, zone: 'STACK', text_box: 'Counter target spell.' }];
    stop.projection.stack_objects = [
      { id: 96, kind: 'spell', controller: 1, label: 'Counterspell', object_id: 9, targets: [{ kind: 'stack', id: 94 }] },
      { ...stop.projection.stack_objects![0], targets: [{ kind: 'object', id: { entity: 85, incarnation: 0 } }] },
      stop.projection.stack_objects![1],
    ];
    const now = structuredClone(stop);
    now.projection.agent.stack = [];
    now.projection.opponent.stack = [];
    now.projection.opponent.battlefield = [];
    now.projection.stack_objects = [];
    return { stop, now };
  }

  it('names stack targets from the stop that draws the row, however often it is revisited', () => {
    const { stop, now } = countered();
    const names = (frame: ExperienceFrame) => boardView(frame, PLAYERS).stack.map(item => [item.entry.id, item.targets]);
    const atStop = [[96, ['Cityscape Leveler']], [95, ['Beast Token']], [94, []]];
    expect(names(stop)).toEqual(atStop);
    expect(names(now)).toEqual([]);
    expect(names(stop)).toEqual(atStop);
    // The live tip has neither target: reading it would say "a spell" and "a card no longer there".
    const [counter, trigger] = boardView(stop, PLAYERS).stack;
    const atNow = subjectNamer(now, { you: 'You', opponent: 'Heuristic' });
    expect(counter.entry.targets!.map(atNow)).toEqual(['a spell']);
    expect(trigger.entry.targets!.map(atNow)).toEqual(['a card no longer there']);
  });

  /**
   * What Board hands inspection: the drawn stop's stack rows and objects,
   * scoped to game and viewer, plus the opponent's hand while Open hands
   * draws it (Board's `topSide`), and the tray the frame's offers fill.
   */
  function inspectBoard(frame: ExperienceFrame, openHand: CardState[] = [], shown: Partial<Pick<InspectBoard, 'historyScope' | 'history'>> = {}): InspectBoard {
    const { agent, opponent } = frame.projection;
    return {
      scope: `${frame.match_id}:${agent.player_index}`,
      stack: boardView(frame, PLAYERS).stack,
      permanents: new Map([...agent.battlefield, ...opponent.battlefield].map(item => [item.id, item])),
      cards: new Map([...inspectableCards([agent, opponent]), ...agent.hand, ...openHand].map(card => [card.id, card])),
      historyScope: 'replay:game:viewer:0|recorded',
      history: [],
      offered: offeredCards(boardView(frame, PLAYERS).tray, []),
      ...shown,
    };
  }

  /** One history line naming one object: "Heuristic created Beast Token". */
  function line(id: string, verb: string, name: string, entity: number): HistoryLine {
    const segments: Segment[] = [{ text: `${verb} `, card: null }, { text: name, card: name, subjects: [{ entity, incarnation: 0 }] }];
    return {
      id, seq: null, boardSeq: null, seqs: [], sourceSeq: null, fromRevision: null, actor: 'opponent', who: 'Heuristic', side: 'opponent',
      castStackId: null, segments, sentenceSegments: segments, sentence: '', isMove: true, children: [], rule: null, subjects: [entity],
      count: 1, passes: null, jumpKey: null,
    };
  }
  const turnOf = (...lines: HistoryLine[]): HistoryTurn[] => [{ turn: 3, owner: 'Heuristic', ownerSide: 'opponent', lines, consequences: 0, busy: false }];

  it('reads a pinned history name from the line shown, gone while Watch is rewound before it and back when it returns', () => {
    const { stop } = countered();
    // Watch history is the track strictly before the shown decision: the earlier stop lacks both lines.
    const creation = line('seq-40', 'created', 'Beast Token', 85);
    const reveal = { ...line('seq-41', 'revealed', 'Counterspell', 9), children: [] };
    const later = turnOf(creation, reveal);
    const earlier = turnOf();
    const scope = 'replay:game:viewer:0|recorded';
    const beast: InspectSelection = { kind: 'line', line: 'seq-40', segment: 1, scope };
    const counter: InspectSelection = { kind: 'line', line: 'seq-41', segment: 1, scope };
    expect(inspected(beast, inspectBoard(stop, [], { history: later }))).toMatchObject({ name: 'Beast Token', text: '', permanent: { id: 85 } });
    expect(inspected(counter, inspectBoard(stop, [], { history: later }))).toMatchObject({ name: 'Counterspell', text: 'Counter target spell.', card: { id: 9 } });
    // Rewound past both lines: the dock is empty, so no face or art is asked for.
    expect(inspected(beast, inspectBoard(stop, [], { history: earlier }))).toBeNull();
    expect(inspected(counter, inspectBoard(stop, [], { history: earlier }))).toBeNull();
    // Forward again: the same viewer, line of play, line and segment restore it.
    expect(inspected(beast, inspectBoard(stop, [], { history: later }))).toMatchObject({ name: 'Beast Token', permanent: { id: 85 } });
    // A consequence line is found under its move; a segment that names no card shows nothing.
    expect(inspected(beast, inspectBoard(stop, [], { history: turnOf({ ...reveal, children: [creation] }) }))).toMatchObject({ name: 'Beast Token' });
    expect(inspected({ ...beast, segment: 0 }, inspectBoard(stop, [], { history: later }))).toBeNull();
  });

  it('keeps a history pin when the board rotates, and drops it on another viewer track or line of play', () => {
    const { stop } = countered();
    const history = turnOf(line('seq-40', 'created', 'Beast Token', 85));
    const pinned: InspectSelection = { kind: 'line', line: 'seq-40', segment: 1, scope: 'replay:game:viewer:0|recorded' };
    // Rotating draws seat 1 at the bottom; the recorded track is still seat 0's.
    const rotated = structuredClone(stop);
    [rotated.projection.agent, rotated.projection.opponent] = structuredClone([stop.projection.opponent, stop.projection.agent]);
    expect(inspectBoard(rotated).scope).not.toBe(inspectBoard(stop).scope);
    expect(inspected(pinned, inspectBoard(rotated, [], { history }))).toMatchObject({ name: 'Beast Token', permanent: { id: 85 } });
    // Seat 1's private track numbers its own lines: the same id is another event.
    expect(inspected(pinned, inspectBoard(stop, [], { history, historyScope: 'replay:game:viewer:1|recorded' }))).toBeNull();
    expect(inspected(pinned, inspectBoard(stop, [], { history, historyScope: 'replay:game:viewer:0|line:1' }))).toBeNull();
    expect(inspected(pinned, inspectBoard(stop, [], { history }))).toMatchObject({ name: 'Beast Token' });
  });

  it('keeps a whole-recording history pin when the recorded viewer changes', () => {
    const { stop } = countered();
    // A non-Watch recording's rail reads one history at every position; the acting viewer alternates.
    const history = turnOf(line('seq-12', 'played', 'Island', 61));
    const scope = 'replay:game:history|recorded';
    const pinned: InspectSelection = { kind: 'line', line: 'seq-12', segment: 1, scope };
    const other = structuredClone(stop);
    [other.projection.agent, other.projection.opponent] = structuredClone([stop.projection.opponent, stop.projection.agent]);
    for (const frame of [stop, other, stop]) {
      expect(inspected(pinned, inspectBoard(frame, [], { history, historyScope: scope }))).toMatchObject({ name: 'Island' });
    }
  });

  it('shows a pinned Lesson with its rules text while the tray offers it, gone on a rewound board and back on returning', () => {
    const learn = navigation.LEARN.frame;
    const scope = `${learn.match_id}:0`;
    const lessons: InspectSelection[] = [{ kind: 'offered', id: 83, scope }, { kind: 'offered', id: 84, scope }];
    const atLearn = inspectBoard(learn);
    expect(lessons.map(pin => inspected(pin, atLearn)?.name)).toEqual(['Accumulate Wisdom', 'Firebending Lesson']);
    expect(inspected(lessons[1], atLearn)?.text).toMatch(/^Kicker \{4\}/);
    // The position before it, at the same revision: no prompt and no offers, so no tray.
    const before = { ...learn, offers: [], prompt: null };
    expect(before.revision).toBe(learn.revision);
    expect(lessons.map(pin => inspected(pin, inspectBoard(before)))).toEqual([null, null]);
    // Forward again: the same decision offers them, text included.
    expect(inspected(lessons[0], inspectBoard(learn))).toMatchObject({ name: 'Accumulate Wisdom', text: expect.stringMatching(/^Look at the top three/) });
  });

  it('reads an open graveyard list from each shown stop: empty on stepping back, its card again on stepping forward', () => {
    const learn = navigation.LEARN.frame;
    const scope = `${learn.match_id}:0`;
    const open: ZoneSelection = { player: 0, zone: 'Graveyard', scope };
    const players = (frame: ExperienceFrame) => [frame.projection.agent, frame.projection.opponent];
    // Learn after:60: Divide by Zero has resolved into its owner's graveyard; the stop before (same revision) has none.
    const after = structuredClone(learn);
    after.projection.agent.graveyard = [{ ...learn.projection.agent.graveyard[0], id: 60, name: 'Divide by Zero', zone: 'GRAVEYARD' }];
    const before = structuredClone(learn);
    before.projection.agent.graveyard = [];
    expect(before.revision).toBe(after.revision);
    const names = (frame: ExperienceFrame) => openZoneCards(open, `${frame.match_id}:${frame.projection.agent.player_index}`, players(frame))?.map(card => card.name);
    expect(names(after)).toEqual(['Divide by Zero']);
    expect(names(before)).toEqual([]);
    expect(names(after)).toEqual(['Divide by Zero']);
  });

  it('keeps an open exile list whose only card is hidden from the viewer, saying none is visible rather than none is there', () => {
    const learn = navigation.LEARN.frame;
    const scope = `${learn.match_id}:0`;
    const open: ZoneSelection = { player: 1, zone: 'Exile', scope };
    // The opponent foretold a card: it is in exile but not drawn for this viewer, so its exile list is empty.
    const hiddenOnly = structuredClone(learn);
    hiddenOnly.projection.opponent.exile = [];
    // A later stop also exiles a face-up Mountain, which the viewer sees.
    const withMountain = structuredClone(learn);
    withMountain.projection.opponent.exile = [{ ...learn.projection.agent.graveyard[0], id: 80, name: 'Mountain', zone: 'EXILE' }];
    const shown = (frame: ExperienceFrame) =>
      openZoneCards(open, `${frame.match_id}:${frame.projection.agent.player_index}`, [frame.projection.agent, frame.projection.opponent])?.map(card => card.name);
    expect(shown(withMountain)).toEqual(['Mountain']);
    expect(shown(hiddenOnly)).toEqual([]);
    expect(shown(withMountain)).toEqual(['Mountain']);
    expect(NO_VISIBLE_ZONE_CARDS).toBe('No cards visible at this stop');
  });

  it('drops an open exile list under another viewer, whose board lacks the cards only the owner saw', () => {
    const learn = navigation.LEARN.frame;
    const seatZero = structuredClone(learn);
    // A face-down exiled card its owner may look at; the other seat's projection does not draw it.
    seatZero.projection.agent.exile = [{ ...learn.projection.agent.graveyard[0], id: 70, name: 'Hidden Lesson', zone: 'EXILE' }];
    const seatOne = structuredClone(learn);
    [seatOne.projection.agent, seatOne.projection.opponent] = structuredClone([learn.projection.opponent, learn.projection.agent]);
    seatOne.projection.opponent.exile = [];
    const open: ZoneSelection = { player: 0, zone: 'Exile', scope: `${learn.match_id}:0` };
    const shown = (frame: ExperienceFrame) =>
      openZoneCards(open, `${frame.match_id}:${frame.projection.agent.player_index}`, [frame.projection.agent, frame.projection.opponent]);
    expect(shown(seatZero)?.map(card => card.name)).toEqual(['Hidden Lesson']);
    expect(shown(seatOne)).toBeNull();
    // Another game is out of scope too.
    expect(openZoneCards(open, 'other:0', [seatZero.projection.agent])).toBeNull();
  });

  it('shows an arranged card by its group label while its group is shown', () => {
    const { stop } = countered();
    const pinned: InspectSelection = { kind: 'offered', id: 501, scope: `${stop.match_id}:0` };
    const items = [{ item: { entity: 501, incarnation: 0 }, label: 'Hill Giant' }];
    expect(inspected(pinned, { ...inspectBoard(stop), offered: offeredCards([], items) })).toEqual({ name: 'Hill Giant', text: null });
    expect(inspected(pinned, inspectBoard(stop))).toBeNull();
  });

  it('reads a pinned stack row again from each shown board until its entry leaves', () => {
    const { stop, now } = countered();
    const scope = `${stop.match_id}:0`;
    const pinned: InspectSelection = { kind: 'stack', entry: 95, scope };
    // While the Leveler is on the stack the trigger previews its source spell.
    expect(inspected(pinned, inspectBoard(stop))).toMatchObject({ name: 'Cityscape Leveler', card: { id: 8 } });
    // Counterspell resolves: the trigger stays, its source link is gone, so it shows its own instructions.
    const after = structuredClone(stop);
    after.projection.agent.stack = [];
    after.projection.stack_objects = [{ ...stop.projection.stack_objects![1], source_object: undefined }];
    expect(inspected(pinned, inspectBoard(after))).toEqual({ name: 'Triggered ability', text: stop.projection.stack_objects![1].label, ability: true });
    // The entry leaves: nothing is shown, not the Leveler and not its 8/8.
    expect(inspected(pinned, inspectBoard(now))).toBeNull();
  });

  it('shows nothing pinned under another viewer, nor for an object the shown board lacks', () => {
    const { stop } = countered();
    // Seat 1 pins its hand Counterspell; seat 0's projection has no such card.
    const seatOne = structuredClone(stop);
    [seatOne.projection.agent, seatOne.projection.opponent] = structuredClone([stop.projection.opponent, stop.projection.agent]);
    seatOne.projection.agent.hand = [{ ...stop.projection.opponent.stack[0], id: 41, zone: 'HAND' }];
    const pinned: InspectSelection = { kind: 'card', id: 41, scope: `${stop.match_id}:1` };
    expect(inspected(pinned, inspectBoard(seatOne))).toMatchObject({ name: 'Counterspell', text: 'Counter target spell.', card: { id: 41 } });
    expect(inspected(pinned, inspectBoard(stop))).toBeNull();
    // In scope but not drawn on the shown board: not even its name.
    expect(inspected({ ...pinned, scope: `${stop.match_id}:0` }, inspectBoard(stop))).toBeNull();
  });

  it('keeps an opponent hand card pinned only while Open hands draws it, and a revealed one throughout', () => {
    const { stop } = countered();
    const base = stop.projection.agent.hand[0];
    const hidden: CardState = { ...base, id: 41, name: 'Counterspell', owner_id: 1, zone: 'HAND', text_box: 'Counter target spell.' };
    const revealed: CardState = { ...base, id: 42, name: 'Hill Giant', owner_id: 1, zone: 'HAND', text_box: '' };
    stop.projection.opponent.hand = [revealed];
    const scope = `${stop.match_id}:0`;
    const secret: InspectSelection = { kind: 'card', id: 41, scope };
    const shown: InspectSelection = { kind: 'card', id: 42, scope };
    const open = [hidden, revealed];
    expect(inspected(secret, inspectBoard(stop))).toBeNull();
    expect(inspected(secret, inspectBoard(stop, open))).toMatchObject({ name: 'Counterspell', card: { id: 41 } });
    // Open hands off again: the pin goes blank rather than keeping the closed reveal's name.
    expect(inspected(secret, inspectBoard(stop))).toBeNull();
    for (const hand of [[], open, []]) expect(inspected(shown, inspectBoard(stop, hand))).toMatchObject({ name: 'Hill Giant', card: { id: 42 } });
  });

  /** Reassembling Skeleton activated from the graveyard: card 16, stack entry 85. */
  function skeleton(exact: boolean): ExperienceFrame {
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    frame.projection.decision_context = undefined;
    const base = frame.projection.agent.hand[0];
    frame.projection.agent.graveyard = [{ ...base, id: 16, name: 'Reassembling Skeleton', zone: 'GRAVEYARD' }];
    frame.projection.stack_objects = [{ id: 85, kind: 'activated_ability', controller: 0,
      label: 'Return this card from your graveyard to the battlefield tapped', source_permanent: 16, ...(exact ? { source_object: 16 } : {}) }];
    return frame;
  }

  it('pictures an ability\'s source in the graveyard without moving it or taking its offers', () => {
    const frame = skeleton(true);
    frame.offers = [{ ...frame.offers[0], id: 1, verb: 'activate', label: 'Activate Reassembling Skeleton', focus: [16], source: null,
      subjects: [{ role: 'source', object: { subject: { kind: 'object', id: { entity: 16, incarnation: 1 } }, display_id: 16 } }] } as typeof frame.offers[0]];
    const view = boardView(frame, PLAYERS);
    const [item] = view.stack;
    expect(item.source?.id).toBe(16);
    expect(stackSubjectName(item)).toBe('Reassembling Skeleton');
    expect(item.card).toBeNull();
    expect(item.offers).toEqual([]);
    expect(frame.projection.agent.graveyard.map(card => card.id)).toEqual([16]);
  });

  it('never names a card that left and returned as an ability\'s source', () => {
    const [item] = boardView(skeleton(false), PLAYERS).stack;
    expect(item.source).toBeNull();
    expect(stackSubjectName(item)).toBeNull();
  });

  it('draws exactly the recorded entries when an older entry has no object id', () => {
    // Biogenic Upgrade divided two counters and one: its label carries the shares.
    const frame = structuredClone(navigation.CHOOSE_TARGET.frame);
    frame.projection.decision_context = undefined;
    const base = frame.projection.agent.hand[0];
    frame.projection.agent.stack = [{ ...base, id: 2, name: 'Biogenic Upgrade', zone: 'STACK' }];
    frame.projection.opponent.stack = [];
    frame.projection.stack_objects = [{ id: 122, kind: 'spell', controller: 0, label: 'Biogenic Upgrade (2 to Gray Ogre, 1 to Hill Giant)' }];
    const view = boardView(frame, PLAYERS);
    expect(view.stack.map(item => item.entry.id)).toEqual([122]);
    expect(view.you.hand.map(item => item.card.id)).not.toContain(2);
  });

  it('keeps two older Opts as their two entries and no more', () => {
    const view = boardView(twoOpts(false), PLAYERS);
    expect(view.stack.map(item => item.entry.id)).toEqual([85, 84]);
  });

  it('draws spell cards as rows only in a recording with no entries', () => {
    const frame = twoOpts(true);
    frame.projection.stack_objects = undefined;
    const view = boardView(frame, PLAYERS);
    expect(view.stack.map(item => [item.entry.label, item.card?.id])).toEqual([['Opt', 73], ['Opt', 23]]);
  });

  it('draws blockers opposite the attackers they block without reordering idle boards', () => {
    const frame = structuredClone(navigation.DECLARE_BLOCKER.frame);
    const makeCreature = (id: number, name: string, controller: number, extra: Record<string, unknown> = {}) => ({
      id,
      name,
      controller_id: controller,
      tapped: false,
      damage: 0,
      summoning_sick: false,
      power: 2,
      toughness: 2,
      base_power: 2,
      base_toughness: 2,
      plus1_counters: 0,
      types: { is_creature: true, is_land: false, is_spell: false, is_artifact: false, is_enchantment: false, is_planeswalker: false, is_battle: false },
      ...extra,
    });
    // Opponent has an idle creature, an unblocked attacker, and two blocked attackers (in reverse order of our blockers).
    frame.projection.opponent.battlefield = [
      makeCreature(101, 'Idle Elf', 1),
      makeCreature(102, 'Unblocked Goblin', 1, { attacking: true }),
      makeCreature(103, 'First Blocked Ogre', 1, { attacking: true }),
      makeCreature(104, 'Second Blocked Drake', 1, { attacking: true }),
    ];
    frame.projection.agent.battlefield = [
      makeCreature(201, 'Idle Wall', 0),
      makeCreature(202, 'Blocker B', 0, { blocking: 104 }),
      makeCreature(203, 'Blocker A', 0, { blocking: 103 }),
    ];
    frame.offers = [];
    const view = boardView(frame, PLAYERS);
    expect(view.opponent.creatures.map(pile => pile.items[0].permanent.id)).toEqual([103, 104, 102, 101]);
    expect(view.you.creatures.map(pile => pile.items[0].permanent.id)).toEqual([203, 202, 201]);
  });
});

describe('handStrip', () => {
  const limits = {
    gap: 6,
    creatures: { gap: 8, minCard: 48, maxCard: 140, maxLines: 3 },
    support: { gap: 6, minCard: 40, maxCard: 104, maxLines: 2 },
  };
  // The layout's range on a crowded board: its rows may take the hand down from 232 to 160.
  const range = { min: 160, max: 232, step: 8 };
  const half = (creatures: number, lands: number) => ({
    creatures: Array.from({ length: creatures }, () => [false]), support: Array.from({ length: lands }, () => [false]), width: 830 });

  it('keeps a crowded board\'s height for the board', () => {
    expect(handStrip(720, [half(18, 12), half(18, 12)], limits, range)).toBeLessThanOrEqual(176);
  });

  it('never shrinks any row by more than 3% of its card width', () => {
    const halves = [half(7, 7), half(8, 9)];
    const hand = handStrip(720, halves, limits, range);
    for (const h of halves) {
      const at = (strip: number) => splitHalf(h.creatures, h.support, h.width - 22, (720 - strip) / 2 - 17, limits);
      expect(at(hand).creatureFit.card).toBeGreaterThanOrEqual(at(range.min).creatureFit.card * 0.97);
      expect(at(hand).supportFit.card).toBeGreaterThanOrEqual(at(range.min).supportFit.card * 0.97);
    }
  });
});

describe('names in sentences', () => {
  it('drops the kind and takes a plain apostrophe after a final s', () => {
    expect(shortName('Heuristic · scripted')).toBe('Heuristic');
    expect(possessive(shortName('Heuristic · scripted'))).toBe("Heuristic's");
    expect(decidesBy('Heuristic · scripted')).toBe('Scripted');
    expect(decidesBy('Search 1 · search 1×1')).toBe('Search 1×1');
    expect(decidesBy('You')).toBeNull();
    expect(possessive('Invasion Reinforcements')).toBe("Invasion Reinforcements'");
    expect(possessive('You')).toBe('your');
  });
});

describe('handFan', () => {
  const card = { min: 98, max: 150 };

  it('keeps a short hand at full size, apart', () => {
    expect(handFan(5, 900, card, 10)).toEqual({ card: 150, step: 160, covered: false });
  });

  it('shrinks cards before they overlap', () => {
    const fan = handFan(7, 900, card, 10);
    expect(fan.covered).toBe(false);
    expect(fan.card).toBeLessThan(150);
    expect(fan.card).toBeGreaterThanOrEqual(98);
    expect(fan.card * 7 + 10 * 6).toBeLessThanOrEqual(900);
  });

  it('overlaps only at the floor, filling the strip', () => {
    const fan = handFan(12, 900, card, 10);
    expect(fan).toMatchObject({ card: 98, covered: true });
    expect(fan.card + fan.step * 11).toBeCloseTo(900);
  });

  it('never covers more than the slice that shows a name and cost', () => {
    expect(handFan(40, 900, card, 10).step).toBe(24);
  });
});

describe('stack provenance', () => {
  const spell = { id: 1, kind: 'spell', controller: 0, label: 'Soul Tether' };
  it('names a prepare spell even when it spent no mana, and names flashback separately', () => {
    expect(stackProvenance({ ...spell, from_prepared: true })).toEqual(['prepare spell']);
    expect(stackProvenance({ ...spell, from_prepared: true, mana_spent: 3 })).toEqual(['prepare spell']);
    expect(stackProvenance(spell)).toEqual([]);
    expect(stackProvenance({ ...spell, flashback: true })).toEqual(['flashback']);
    expect(stackProvenance({ ...spell, cast_with: 'BeamMeUp' })).toEqual(['beam me up']);
    expect(stackProvenance({ ...spell, cast_with: 'Harmonize' })).toEqual(['harmonize']);
  });

  it('names the defender a sneaked creature will attack', () => {
    const frame = structuredClone(retained[0].frame);
    const defender = { kind: 'player' as const, id: frame.projection.opponent.player_index };
    frame.projection.stack_objects = [{ ...spell, sneak_defender: defender }];
    const [row] = boardView(frame, PLAYERS).stack;
    expect(row.targets).toEqual([]);
    expect(stackProvenance(row.entry)).toEqual(['sneak']);
    expect(stackProvenance(row.entry, row.sneakDefender)).toEqual(['sneak → Heuristic']);
  });
});

describe('hand ribbon overrides', () => {
  const asked = { position: true, offered: false };
  const quiet = { position: false, offered: false };

  it('shows one seat without moving the other, and keeps it out across positions', () => {
    const shown = toggleRibbon(NO_RIBBON_OVERRIDES, 'opponent', 'a', false);
    expect(ribbonIsOut(shown, 'opponent', 'a', quiet)).toBe(true);
    expect(ribbonIsOut(shown, 'opponent', 'b', quiet)).toBe(true);
    expect(ribbonIsOut(shown, 'you', 'a', quiet)).toBe(false);
    expect(ribbonIsOut(toggleRibbon(shown, 'opponent', 'b', false), 'opponent', 'b', quiet)).toBe(false);
  });

  it('tucks the acting seat for the position it is at, then lets it out again', () => {
    const tucked = toggleRibbon(NO_RIBBON_OVERRIDES, 'you', 'a', true);
    expect(ribbonIsOut(tucked, 'you', 'a', asked)).toBe(false);
    expect(ribbonIsOut(tucked, 'opponent', 'a', asked)).toBe(true);
    expect(ribbonIsOut(tucked, 'you', 'b', asked)).toBe(true);
    expect(ribbonIsOut(toggleRibbon(tucked, 'you', 'a', true), 'you', 'a', asked)).toBe(true);
  });

  it('tucking a pinned hand that the position also asks for unpins it', () => {
    const pinned = toggleRibbon(NO_RIBBON_OVERRIDES, 'you', 'a', false);
    const tucked = toggleRibbon(pinned, 'you', 'b', true);
    expect(ribbonIsOut(tucked, 'you', 'b', asked)).toBe(false);
    expect(ribbonIsOut(tucked, 'you', 'c', quiet)).toBe(false);
  });

  it('an offer on a hand card holds the hand out whatever was asked', () => {
    const tucked = toggleRibbon(NO_RIBBON_OVERRIDES, 'you', 'a', true);
    expect(ribbonIsOut(tucked, 'you', 'a', { position: true, offered: true })).toBe(true);
  });
});
