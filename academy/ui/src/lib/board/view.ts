/**
 * What the board draws for one authority frame.
 *
 * `boardView(frame)` is the one place that decides where each legal offer
 * appears: on the card or player it acts on (an anchor), as a button beside
 * the prompt, or in the tray for subjects the board does not draw (Lessons
 * outside the game, cards in hidden or collapsed zones). Both players' hands
 * are drawn, so a top-seat chooser's offers sit on its own hand cards. Every offer is also a
 * row of the full list, in authority order, so nothing strategic is reachable
 * only by the board. The view chooses nothing: a commit is always one offer.
 *
 * `fitRow` sizes the cards of one battlefield row so the largest boards fit
 * by construction: identical permanents fan into one pile, cards shrink, and
 * a row wraps onto further lines before anything scrolls.
 */
import type {
  CardState,
  DecisionObjectView,
  ExperienceFrame,
  InteractionOffer,
  PermanentState,
  PlayerState,
  SideboardCard,
  StackEntryView,
} from '$lib/types';
import { badgesOf } from './badges';
import { subjectNamer } from './recent';

// ———————————————————————————————————————— Types

/** Where clicking acts on an offer. */
export type Anchor =
  | { kind: 'object'; id: number }
  | { kind: 'stack'; id: number }
  | { kind: 'player'; index: number }
  | { kind: 'button' }
  | { kind: 'tray'; id: number | null };

export interface PlacedOffer {
  offer: InteractionOffer;
  /** One-based position in the full list; also its number key. */
  number: number;
  anchor: Anchor;
}

export interface PermanentItem {
  permanent: PermanentState;
  offers: PlacedOffer[];
  /** Auras and Equipment attached to this permanent, drawn behind it. */
  attached: PermanentItem[];
  /** What it has committed to the pending cost: "tapped to crew". */
  paid: string | null;
  /** The player this Aura enchants, by name ("you", "Opponent"); it is drawn
   *  first in that player's support row, beside their plate (CR 303.4). */
  enchanting: string | null;
}

/** Identical permanents fanned as one pile; each copy stays its own control. */
export interface Pile {
  key: string;
  items: PermanentItem[];
}

export interface SideView {
  player: PlayerState;
  /** Creatures: the row nearest the centre line. */
  creatures: Pile[];
  /** Auras enchanting this player, then lands, then other noncreature
   *  permanents: the row nearest the player. */
  support: Pile[];
  offers: PlacedOffer[];
  /** The hand cards this viewer sees, less a spell being announced (drawn on the stack). */
  hand: HandItem[];
  /** Hand cards this viewer cannot see: drawn as backs. */
  hiddenHand: number;
}

export interface HandItem {
  card: CardState;
  offers: PlacedOffer[];
}

export interface StackItem {
  entry: StackEntryView;
  card: CardState | null;
  /** An ability's source while the viewer can see that exact appearance
   *  (on the battlefield, or a card in a graveyard, exile or the command
   *  zone): what the row focuses, previews and pictures. It stays drawn in
   *  its own zone with its own offers. A spell, or an ability whose source
   *  has left, has none. */
  source: PermanentState | CardState | null;
  /** What the entry targets, named from the projection that draws the row
   *  ("you", a player, a permanent or another entry), so a replayed stop
   *  names what was there then. */
  targets: string[];
  /** The player or planeswalker a sneaked creature spell will enter attacking. */
  sneakDefender?: string;
  offers: PlacedOffer[];
  /** The spell or ability the person is casting or activating now: on the
   *  stack by the rules while its targets and costs are chosen. */
  announcing?: 'spell' | 'activated_ability';
}

export interface TrayItem {
  placed: PlacedOffer;
  /** The card the offer names, when the frame lets this viewer see it. */
  name: string | null;
  /** That card's projection, for inspecting its rules text, counters and
   *  play permissions; null for a sideboard candidate. */
  card: CardState | null;
  /** The sideboard candidate the offer names (a Lesson to learn), with its rules text. */
  candidate: SideboardCard | null;
}

export interface BoardView {
  you: SideView;
  opponent: SideView;
  stack: StackItem[];
  /** Subject-less and declining offers, in list order; the first pass/pay is primary. */
  buttons: PlacedOffer[];
  primary: PlacedOffer | null;
  tray: TrayItem[];
  /** Every offer, in authority order. */
  list: PlacedOffer[];
  /** Objects the decision is about: the creature a combat prompt asks about,
   *  or the spell or ability whose targets or costs are being chosen. */
  asked: Set<number>;
}

// ———————————————————————————————————————— Placement

const PRIMARY_VERBS = new Set(['pass_priority', 'pay']);
/** Declining stays a deliberate button: a click on a card never declines. */
const DECLINE_TYPES = new Set(['DECLINE_CHOICE', 'NO_ATTACK', 'NO_BLOCK']);
const COMBAT_VERBS = new Set(['declare_attackers', 'declare_blockers']);
const ROLE_ORDER = ['target', 'source', 'choice'];

/** Hand cards the rules let this viewer identify, including an inspected hand. */
function visibleHand(player: PlayerState, players: PlayerState[]): CardState[] {
  const hand = new Map(player.hand.map(card => [card.id, card]));
  for (const holder of players) {
    for (const card of holder.inspected ?? []) {
      if (card.zone === 'HAND' && card.owner_id === player.id) hand.set(card.id, card);
    }
  }
  return [...hand.values()];
}

function anchorOf(offer: InteractionOffer, frame: ExperienceFrame, drawn: Set<number>): Anchor {
  // A damage amount applies to both combatants, so it belongs beside the prompt.
  if (frame.projection.decision_context?.stage === 'assign_combat_damage'
    || PRIMARY_VERBS.has(offer.verb) || DECLINE_TYPES.has(offer.action_type)) return { kind: 'button' };
  // Click the attacker to attack or block it. Other declarations stay beside the prompt.
  if (COMBAT_VERBS.has(offer.verb) && !offer.subjects?.some(subject => subject.role === 'target' || subject.role === 'source')) {
    return { kind: 'button' };
  }
  const players = [frame.projection.agent, frame.projection.opponent];
  const subjects = [...(offer.subjects ?? [])]
    .sort((a, b) => ROLE_ORDER.indexOf(a.role) - ROLE_ORDER.indexOf(b.role));
  for (const { object } of subjects) {
    const subject = object.subject;
    if (subject.kind === 'player') return { kind: 'player', index: subject.id };
    if (subject.kind === 'stack') return { kind: 'stack', id: subject.id };
    if (drawn.has(object.display_id)) return { kind: 'object', id: object.display_id };
  }
  if (subjects.length) return { kind: 'tray', id: subjects[0].object.display_id };
  // Historical frames carry only the focus bridge.
  for (const id of offer.focus) {
    if (drawn.has(id)) return { kind: 'object', id };
    const player = players.find(candidate => candidate.id === id);
    if (player) return { kind: 'player', index: player.player_index };
  }
  return offer.focus.length ? { kind: 'tray', id: offer.focus[0] } : { kind: 'button' };
}

/** Objects named by combat buttons: the creature the prompt is about, or the
 * attacker and blocker an amount of combat damage is between. */
function askedObjects(buttons: PlacedOffer[], frame: ExperienceFrame): Set<number> {
  const asked = new Set<number>();
  const context = frame.projection.decision_context;
  const source = context?.source;
  if (source && source.subject.kind === 'object' && frame.prompt) asked.add(source.display_id);
  for (const { offer } of buttons) {
    if (context?.stage !== 'assign_combat_damage' && !COMBAT_VERBS.has(offer.verb)) continue;
    for (const subject of offer.subjects ?? []) asked.add(subject.object.display_id);
    if (!offer.subjects?.length) offer.focus.forEach(id => asked.add(id));
  }
  return asked;
}

/** Every card this viewer can see off the battlefield, by zone, then the
 *  cards it may inspect elsewhere (a library top it may play, a controlled
 *  opponent's hand). */
export function inspectableCards(players: PlayerState[]): CardState[] {
  return players.flatMap(player => [
    ...player.hand, ...player.graveyard, ...player.exile, ...(player.command ?? []), ...player.stack, ...(player.inspected ?? []),
  ]);
}

/** A zone a plate opens as a list of the cards this viewer sees in it. */
export type ListedZone = 'Graveyard' | 'Emblems' | 'Exile';

/** The cards a player's listed zone shows this viewer. */
export function zoneCards(player: PlayerState, zone: ListedZone): CardState[] {
  switch (zone) {
    case 'Graveyard': return player.graveyard;
    case 'Emblems': return player.command ?? [];
    case 'Exile': return player.exile;
  }
}

/**
 * An open zone list, kept as which zone it is rather than the cards it showed:
 * `scope` is the game and drawn viewer it was opened under.
 */
export interface ZoneSelection {
  player: number;
  zone: ListedZone;
  scope: string;
}

/**
 * What an open zone list says when the viewer sees none of its cards at this
 * stop. The zone may still hold cards hidden from the viewer (a foretold card),
 * so the text never claims it is empty; the plate keeps the public count.
 */
export const NO_VISIBLE_ZONE_CARDS = 'No cards visible at this stop';

/**
 * The open zone's cards the viewer sees on the shown board, read again at
 * every stop: empty when none is visible there (the list stays open, and the
 * zone may still hold hidden cards), null under another game or viewer, whose
 * cards the list must not keep.
 */
export function openZoneCards(selection: ZoneSelection, scope: string, players: readonly PlayerState[]): CardState[] | null {
  if (selection.scope !== scope) return null;
  const player = players.find(item => item.player_index === selection.player);
  return player ? zoneCards(player, selection.zone) : null;
}

function trayItem(frame: ExperienceFrame, placed: PlacedOffer): TrayItem {
  const id = placed.anchor.kind === 'tray' ? placed.anchor.id : null;
  if (id === null) return { placed, name: null, card: null, candidate: null };
  const players = [frame.projection.agent, frame.projection.opponent];
  const card = inspectableCards(players).find(candidate => candidate.id === id) ?? null;
  if (card) return { placed, name: card.name, card, candidate: null };
  const candidate = players.flatMap(player => player.sideboard ?? []).find(entry => entry.candidate_id === id) ?? null;
  return { placed, name: candidate?.name ?? null, card: null, candidate };
}

// ———————————————————————————————————————— Board rows

function isCreature(permanent: PermanentState): boolean {
  return permanent.types?.is_creature ?? (permanent.power !== null && permanent.toughness !== null);
}

function isLand(permanent: PermanentState): boolean {
  return permanent.types?.is_land ?? false;
}

/** Everything a person could tell two permanents apart by, plus their offers. */
function pileKey(item: PermanentItem): string {
  const p = item.permanent;
  if (item.paid || item.enchanting || item.attached.length || p.attacking || p.first_strike_participant || p.blocking !== undefined || p.effects?.length || p.copy_of) return `#${p.id}`;
  return JSON.stringify([p.name, p.definition_key, p.controller_id, p.power, p.toughness, p.face_down ?? false,
    p.summoning_sick, p.printed_loyalty ?? null, badgesOf(p),
    item.offers.map(placed => placed.offer.label)]);
}

function piles(items: PermanentItem[]): Pile[] {
  const byKey = new Map<string, Pile>();
  for (const item of items) {
    const key = pileKey(item);
    const pile = byKey.get(key);
    if (pile) pile.items.push(item);
    else byKey.set(key, { key, items: [item] });
  }
  return [...byKey.values()];
}

/**
 * Every permanent on the battlefield by id, each host holding its attachments,
 * whoever controls them. An Aura attached to a player names that player's id,
 * which shares the object reference space (CR 303.4), and is marked with whom
 * it enchants.
 */
function attachedItems(players: readonly PlayerState[], names: PlayerNames, agent: PlayerState, offersAt: (anchor: Anchor) => PlacedOffer[], paid: ReadonlyMap<number, string>): Map<number, PermanentItem> {
  const enchanted = new Map(players.map(player => [player.id, player.player_index === agent.player_index
    ? (names.you === 'You' ? 'you' : names.you) : names.opponent] as const));
  const items = new Map<number, PermanentItem>(players.flatMap(player => player.battlefield).map(permanent => [permanent.id,
    { permanent, offers: offersAt({ kind: 'object', id: permanent.id }), attached: [], paid: paid.get(permanent.id) ?? null,
      enchanting: permanent.attached_to === undefined ? null : enchanted.get(permanent.attached_to) ?? null }]));
  for (const item of items.values()) {
    const host = item.permanent.attached_to === undefined ? undefined : items.get(item.permanent.attached_to);
    if (host && host !== item) host.attached.push(item);
  }
  return items;
}

/**
 * Auras and Equipment are drawn with their host, even across the table; an
 * Aura enchanting a player leads that player's support row, whoever controls it.
 */
function side(
  player: PlayerState, hand: CardState[], onStack: ReadonlySet<number | undefined>,
  items: ReadonlyMap<number, PermanentItem>, offersAt: (anchor: Anchor) => PlacedOffer[],
): SideView {
  const hosts = player.battlefield.map(permanent => items.get(permanent.id)!).filter(item => {
    const host = item.permanent.attached_to === undefined ? undefined : items.get(item.permanent.attached_to);
    return (!host || host === item) && item.enchanting === null;
  });
  const enchanting = [...items.values()].filter(item => item.enchanting !== null && item.permanent.attached_to === player.id);
  const creatures = hosts.filter(item => isCreature(item.permanent));
  const rest = hosts.filter(item => !isCreature(item.permanent));
  const support = [...enchanting, ...rest.filter(item => isLand(item.permanent)), ...rest.filter(item => !isLand(item.permanent))];
  return {
    player,
    creatures: piles(creatures),
    support: piles(support),
    offers: offersAt({ kind: 'player', index: player.player_index }),
    hand: hand.filter(card => !onStack.has(card.id))
      .map(card => ({ card, offers: offersAt({ kind: 'object', id: card.id }) })),
    hiddenHand: Math.max(0, (player.zone_counts.HAND ?? player.hand.length + (player.hand_hidden_count ?? 0)) - hand.length),
  };
}

/**
 * Order blockers opposite the attackers they block so combat pairs stand
 * across the centre line without crossing block lines. Leaves both rows in
 * their original order whenever no blocks are declared.
 */
function alignCombatRows(a: SideView, b: SideView): void {
  const hasBlock = (sideView: SideView): boolean =>
    sideView.creatures.some(pile => pile.items.some(item => item.permanent.blocking !== undefined));
  const [defender, attacker] = hasBlock(a) ? [a, b] : hasBlock(b) ? [b, a] : [null, null];
  if (!defender || !attacker) return;

  const blockedIds = new Set<number>();
  for (const pile of defender.creatures) {
    for (const item of pile.items) {
      if (item.permanent.blocking !== undefined) blockedIds.add(item.permanent.blocking);
    }
  }
  const blockedAttackers: Pile[] = [];
  const unblockedAttackers: Pile[] = [];
  const idleAttackers: Pile[] = [];
  for (const pile of attacker.creatures) {
    if (pile.items.some(item => blockedIds.has(item.permanent.id))) blockedAttackers.push(pile);
    else if (pile.items.some(item => item.permanent.attacking)) unblockedAttackers.push(pile);
    else idleAttackers.push(pile);
  }
  attacker.creatures = [...blockedAttackers, ...unblockedAttackers, ...idleAttackers];

  const rank = new Map<number, number>();
  attacker.creatures.forEach((pile, index) => {
    for (const item of pile.items) rank.set(item.permanent.id, index);
  });
  const blockers: { pile: Pile; targetRank: number; order: number }[] = [];
  const idleDefenders: Pile[] = [];
  defender.creatures.forEach((pile, order) => {
    const target = pile.items.find(item => item.permanent.blocking !== undefined)?.permanent.blocking;
    if (target !== undefined) blockers.push({ pile, targetRank: rank.get(target) ?? Number.MAX_SAFE_INTEGER, order });
    else idleDefenders.push(pile);
  });
  blockers.sort((x, y) => x.targetRank - y.targetRank || x.order - y.order);
  defender.creatures = [...blockers.map(entry => entry.pile), ...idleDefenders];
}

/**
 * A spell entry's card on the stack. New frames name it by `object_id`; an
 * older frame joins only a name that one entry and one card share, since two
 * spells of one name cannot be told apart by name.
 */
function spellCard(entry: StackEntryView, entries: readonly StackEntryView[], cards: readonly CardState[]): CardState | null {
  if (entry.kind !== 'spell') return null;
  if (entry.object_id !== undefined) return cards.find(card => card.id === entry.object_id) ?? null;
  const named = cards.filter(card => card.name === entry.label);
  const entriesNamed = entries.filter(other => other.kind === 'spell' && other.object_id === undefined && other.label === entry.label);
  return named.length === 1 && entriesNamed.length === 1 ? named[0] : null;
}

/** What an ability's source may be, by drawn id; built at most once per projection. */
interface SourceIndex {
  permanents: ReadonlyMap<number, PermanentState>;
  /** Cards in a graveyard, exile or the command zone, and spells on the stack. */
  cards: ReadonlyMap<number, CardState>;
}

function sourceIndex(players: readonly PlayerState[]): SourceIndex {
  return {
    permanents: new Map(players.flatMap(player => player.battlefield.map(permanent => [permanent.id, permanent] as const))),
    cards: new Map(players.flatMap(player => [...player.graveyard, ...player.exile, ...(player.command ?? []), ...player.stack]
      .map(card => [card.id, card] as const))),
  };
}

/**
 * An ability's source while the viewer can see that exact appearance: a
 * permanent, a spell on the stack (a cast trigger, cascade), or a card in a
 * graveyard, exile or the command zone. New frames name it by
 * `source_object`, which the projection drops once the source has changed
 * zones (CR 400.7); a card keeps its id across zones, so only a permanent is
 * joined by `source_permanent`, the id no later appearance takes.
 */
function abilitySource(entry: StackEntryView, index: () => SourceIndex): PermanentState | CardState | null {
  if (entry.kind === 'spell') return null;
  if (entry.source_object !== undefined) {
    const { permanents, cards } = index();
    return permanents.get(entry.source_object) ?? cards.get(entry.source_object) ?? null;
  }
  return entry.source_permanent === undefined ? null : index().permanents.get(entry.source_permanent) ?? null;
}

/**
 * Stack rows in display order (top first) with their spell cards and ability
 * sources. Recorded stack entries alone set the rows and their order; the
 * per-seat spell lists become rows only in recordings that carry no entries.
 */
function stackItems(frame: ExperienceFrame, names: PlayerNames, offersAt: (anchor: Anchor) => PlacedOffer[]): StackItem[] {
  const { agent, opponent } = frame.projection;
  const players = [agent, opponent];
  // Rows speak to the viewing seat: its own targets read "you".
  const subjectName = subjectNamer(frame, { you: 'You', opponent: names.opponent });
  const cards = [...agent.stack, ...opponent.stack];
  // `projection.stack_objects` is already top-first (managym observation.rs iterates stack_objects.rev()).
  const entries = frame.projection.stack_objects ?? [];
  // Only ability rows read the index, so a stack of spells never builds it.
  let built: SourceIndex | null = null;
  const sources = (): SourceIndex => (built ??= sourceIndex(players));
  const items: StackItem[] = entries.length
    ? entries.map(entry => {
      const card = spellCard(entry, entries, cards);
      const offers = [...offersAt({ kind: 'stack', id: entry.id }), ...(card ? offersAt({ kind: 'object', id: card.id }) : [])];
      const sneakDefender = entry.sneak_defender ? subjectName(entry.sneak_defender) : undefined;
      return { entry, card, source: abilitySource(entry, sources), targets: (entry.targets ?? []).map(subjectName), sneakDefender, offers };
    })
    : cards.map(card => ({ entry: { id: -card.id - 1, kind: 'spell', controller: card.owner_id, label: card.name }, card,
      source: null, targets: [], offers: offersAt({ kind: 'object', id: card.id }) })).reverse();
  const announced = announcement(frame);
  if (announced) {
    const { source, kind } = announced;
    // A spell is on the stack from its announcement (CR 601.2a): its own row says it is still being cast.
    const stacked = kind === 'spell' ? items.find(item => item.entry.kind === 'spell' && item.card?.id === source.display_id) : undefined;
    if (stacked) {
      stacked.announcing = kind;
      return items;
    }
    // A recording made before spells were announced onto the stack draws the card here rather than in its zone
    // (hand, graveyard, exile); an ability's source stays where it is.
    const card = kind === 'spell' ? inspectableCards(players).find(candidate => candidate.id === source.display_id) ?? null : null;
    const entry: StackEntryView = { id: -source.display_id - 1, kind, controller: frame.projection.decision_context!.actor, label: source.label,
      ...(kind === 'activated_ability' ? { source_permanent: source.display_id, source_object: source.display_id } : {}) };
    items.unshift({ entry, card, source: abilitySource(entry, sources), targets: [], offers: card ? offersAt({ kind: 'object', id: card.id }) : [], announcing: kind });
  }
  return items;
}

/** The spell or ability the acting viewer is announcing, if any. */
export function announcement(frame: ExperienceFrame): { kind: 'spell' | 'activated_ability'; source: DecisionObjectView } | null {
  const context = frame.projection.decision_context;
  return context?.announcing && context.source ? { kind: context.announcing, source: context.source } : null;
}

/** "your", "Heuristic's", "Invasion Reinforcements'": a name ending in s takes the apostrophe alone. */
export function possessive(name: string): string {
  if (name === 'You') return 'your';
  return /s$/i.test(name) ? `${name}'` : `${name}'s`;
}

/** Stack badges for prepare-spell identity and how the spell was cast. */
export function stackProvenance(entry: StackEntryView, sneakDefender?: string): string[] {
  return [entry.sneak_defender && (sneakDefender ? `sneak → ${sneakDefender}` : 'sneak'), entry.from_prepared && 'prepare spell', entry.flashback && 'flashback', entry.cast_with === 'Harmonize' && 'harmonize', entry.cast_with === 'BeamMeUp' && 'beam me up', entry.chosen_creature_type && `chosen ${entry.chosen_creature_type}`, entry.colors?.length ? `colors ${entry.colors.join('/')}` : false].filter((tag): tag is string => Boolean(tag));
}

/**
 * A stack row's name: a spell's name, or an ability's recorded description
 * quoted whole ("“Dragon Token — Whenever this attacks: add {R}”"). The text
 * is the rules text from its controller's side, so the row names that
 * controller beneath it. An activation being announced has no text yet and
 * reads "X's ability".
 */
export function stackName(item: StackItem): string {
  const { entry } = item;
  if (entry.kind === 'spell') return entry.label;
  if (item.announcing) return `${possessive(entry.label)} ability`;
  return `“${entry.label}”`;
}

/**
 * What is on the stack, said to the viewing seat: a spell by its name, an
 * ability by its kind and controller ("your opponent's activated ability").
 * Ability text speaks from its controller's side, so it is never put in a
 * sentence addressed to the other player.
 */
export function stackSubject(item: StackItem, viewer: number): string {
  if (item.entry.kind === 'spell') return item.entry.label;
  const kind = stackKind(item).toLowerCase();
  return `${item.entry.controller === viewer ? 'your' : "your opponent's"} ${kind}`;
}

/** A stack row's accessible name: an ability says its kind before its quoted text. */
export function stackAccessibleName(item: StackItem): string {
  const name = stackName(item);
  if (item.entry.kind === 'spell' || item.announcing) return name;
  return `${stackKind(item)} ${name}`;
}

/** "Spell", "Triggered ability" or "Activated ability": what a row stands for. */
export function stackKind(item: StackItem): string {
  if (item.entry.kind === 'spell') return 'Spell';
  return item.entry.kind.includes('trigger') ? 'Triggered ability' : 'Activated ability';
}

/** The name a stack row previews and pictures: its spell's card or its ability's visible source. */
export function stackSubjectName(item: StackItem): string | null {
  return item.card?.name ?? item.source?.name ?? null;
}

// ———————————————————————————————————————— The view

/** How the board's sentences name its two players: "You" and "Heuristic". */
export interface PlayerNames {
  you: string;
  opponent: string;
}

/**
 * An offer as the board labels it, with players named as everywhere else on
 * the board. The rules engine names players by setup role ("Target Hero")
 * or by seat ("event: Seat 2"); a person sees "Target yourself", "Target
 * Heuristic", "event: Heuristic". Only the label changes; the offer is the
 * same command.
 */
export function namedOffer(offer: InteractionOffer, frame: ExperienceFrame, players: PlayerNames): InteractionOffer {
  const { agent } = frame.projection;
  const name = (index: number): string => index === agent.player_index
    ? (players.you === 'You' ? 'yourself' : players.you) : players.opponent;
  const seatName = (index: number): string => (index === agent.player_index && players.you === 'You' ? 'you' : name(index));
  let label = offer.label.replace(/\bSeat ([12])\b/g, (_, seat: string) => seatName(Number(seat) - 1));
  if (/^Target (Hero|Villain)$/.test(label)) {
    // Historical frames carry only the focus bridge, by player id.
    const subject = offer.subjects?.map(candidate => candidate.object.subject).find(candidate => candidate.kind === 'player');
    const index = subject?.kind === 'player' ? subject.id : [agent, frame.projection.opponent].find(player => player.id === offer.focus[0])?.player_index;
    if (index !== undefined) label = `Target ${name(index)}`;
  }
  return label === offer.label ? offer : { ...offer, label, confirm_label: label };
}

export function boardView(frame: ExperienceFrame, players: PlayerNames): BoardView {
  const { agent, opponent } = frame.projection;
  const seats = [agent, opponent];
  const [yourHand, theirHand] = seats.map(player => visibleHand(player, seats));
  const drawn = new Set([
    ...yourHand, ...theirHand, ...agent.stack, ...opponent.stack, ...agent.battlefield, ...opponent.battlefield,
  ].map(card => card.id));
  const list: PlacedOffer[] = frame.offers.map((offer, index) =>
    ({ offer: namedOffer(offer, frame, players), number: index + 1, anchor: anchorOf(offer, frame, drawn) }));
  const at = new Map<string, PlacedOffer[]>();
  const anchorKey = (anchor: Anchor): string =>
    anchor.kind === 'player' ? `player:${anchor.index}` : 'id' in anchor ? `${anchor.kind}:${anchor.id}` : anchor.kind;
  const place = (anchor: Anchor, placed: PlacedOffer): void => {
    const key = anchorKey(anchor);
    const group = at.get(key);
    if (group) {
      if (!group.includes(placed)) group.push(placed);
    } else {
      at.set(key, [placed]);
    }
  };
  for (const placed of list) {
    place(placed.anchor, placed);
    // Alias anchors go only on drawn objects (battlefield and hand) so piles
    // stay whole and every copy sends the canonical offer; tray/list stay one per offer.
    if (placed.anchor.kind === 'object') {
      for (const alias of placed.offer.aliases ?? []) {
        if (alias.kind === 'object' && drawn.has(alias.id.entity)) {
          place({ kind: 'object', id: alias.id.entity }, placed);
        }
      }
    }
  }
  const placedAt = new Set<PlacedOffer>();
  const offersAt = (anchor: Anchor): PlacedOffer[] => {
    const found = at.get(anchorKey(anchor)) ?? [];
    found.forEach(placed => placedAt.add(placed));
    return found;
  };

  // What the pending cost has already taken, by the object as it is now.
  const paid = new Map((frame.projection.decision_context?.paid ?? [])
    .flatMap(entry => (entry.object ? [[entry.object.display_id, entry.phrase] as const] : [])));
  const items = attachedItems(seats, players, agent, offersAt, paid);
  const stack = stackItems(frame, players, offersAt);
  const onStack = new Set(stack.map(item => item.card?.id));
  const you = side(agent, yourHand, onStack, items, offersAt);
  const them = side(opponent, theirHand, onStack, items, offersAt);
  alignCombatRows(you, them);

  const buttons = offersAt({ kind: 'button' });
  // Anything anchored to something not drawn falls back to the tray.
  const tray = list.filter(placed => !placedAt.has(placed)).map(placed => trayItem(frame, placed));

  return {
    you,
    opponent: them,
    stack,
    buttons,
    primary: buttons.find(placed => PRIMARY_VERBS.has(placed.offer.verb)) ?? null,
    tray,
    list,
    asked: askedObjects(buttons, frame),
  };
}

/** All rendered permanents on a side, including attachments behind their hosts. */
export function fieldItems(side: SideView): PermanentItem[] {
  return [...side.creatures, ...side.support].flatMap(pile => pile.items.flatMap(item => [item, ...item.attached]));
}

/** Every place an offer is drawn, for the invariant that each appears somewhere. */
export function offerPlacements(view: BoardView): Map<number, number> {
  const counts = new Map<number, number>();
  const count = (placed: PlacedOffer): void => { counts.set(placed.offer.id, (counts.get(placed.offer.id) ?? 0) + 1); };
  for (const s of [view.you, view.opponent]) {
    s.offers.forEach(count);
    fieldItems(s).forEach(item => item.offers.forEach(count));
    s.hand.forEach(item => item.offers.forEach(count));
  }
  view.stack.forEach(item => item.offers.forEach(count));
  view.buttons.forEach(count);
  view.tray.forEach(item => count(item.placed));
  return counts;
}

/**
 * A copy the payer would tap is told apart from its pile: each planned copy
 * stands alone, showing its own place in the plan; the rest stay piled.
 */
export function unpilePlanned(piles: Pile[], planned: ReadonlyMap<number, unknown>): Pile[] {
  return piles.flatMap(pile => {
    const marked = pile.items.filter(item => planned.has(item.permanent.id));
    if (!marked.length) return [pile];
    const rest = pile.items.filter(item => !planned.has(item.permanent.id));
    return [...marked.map(item => ({ key: `${pile.key}#plan${item.permanent.id}`, items: [item] })),
      ...(rest.length ? [{ ...pile, items: rest }] : [])];
  });
}

// ———————————————————————————————————————— Sizing

/**
 * Every card is drawn at a printed card's proportions, 63:88 (width over
 * height), in hand and on the battlefield alike. A tapped permanent turns a
 * quarter: its footprint is the same card lying on its side.
 */
export const CARD_RATIO = 63 / 88;

export interface RowFit {
  /** Card width in px, upright. */
  card: number;
  /** Horizontal offset between copies in one pile, px. */
  fan: number;
  lines: number;
  /** True when even the smallest size needs horizontal scrolling. */
  overflow: boolean;
}

export interface RowLimits {
  gap: number;
  minCard: number;
  maxCard: number;
  maxLines: number;
}

/**
 * What `fitRow` needs of one pile: whether each card in it, attachments
 * included and in drawing order, is turned on its side (tapped).
 */
export type PileShape = readonly boolean[];

/** The width a card takes on the board: upright `card`, or its height when it lies on its side. */
export function footprint(card: number, turned: boolean): number {
  return turned ? Math.round(card / CARD_RATIO) : card;
}

/** A pile's width: each card sits `fan` right of the one before, and the widest reach wins. */
export function pileWidth(shape: PileShape, card: number, fan: number): number {
  let width = 0;
  shape.forEach((turned, index) => { width = Math.max(width, index * fan + footprint(card, turned)); });
  return width;
}

function linesNeeded(piles: readonly PileShape[], width: number, card: number, fan: number, gap: number): number {
  let lines = 1;
  let used = 0;
  for (const shape of piles) {
    const w = pileWidth(shape, card, fan);
    if (used > 0 && used + gap + w > width) { lines += 1; used = w; }
    else used += (used > 0 ? gap : 0) + w;
  }
  return lines;
}

/**
 * The largest card that fits `piles` into a `width` × `height` row. A row of
 * n lines gives each line height / n, which must hold an upright card; a
 * turned card is wider and shorter, so it costs width only. A smaller card
 * is tried before another line.
 *
 * A larger card never needs fewer lines (every pile widens with it and lines
 * wrap greedily), so each line count's largest fitting card is found by
 * bisection. The board asks this thousands of times a frame (`splitHalf`,
 * `handStrip`), so a pixel-by-pixel walk would cost tens of milliseconds on
 * a crowded board.
 */
export function fitRow(piles: readonly PileShape[], width: number, height: number, limits: RowLimits): RowFit {
  const { gap, minCard, maxCard, maxLines } = limits;
  if (!piles.length || width <= 0 || height <= 0) return { card: maxCard, fan: fanOf(maxCard), lines: 1, overflow: false };
  const fits = (card: number, lines: number): boolean => linesNeeded(piles, width, card, fanOf(card), gap) <= lines;
  let best: RowFit | null = null;
  for (let lines = 1; lines <= maxLines; lines += 1) {
    const lineHeight = (height - gap * (lines - 1)) / lines;
    let high = Math.min(maxCard, Math.floor(lineHeight * CARD_RATIO));
    if (high < minCard || !fits(minCard, lines)) continue;
    // `low` fits; find the largest card up to `high` that does.
    let low = minCard;
    while (low < high) {
      const mid = Math.ceil((low + high) / 2);
      if (fits(mid, lines)) low = mid;
      else high = mid - 1;
    }
    if (!best || low > best.card) best = { card: low, fan: fanOf(low), lines, overflow: false };
  }
  if (best) return best;
  return { card: minCard, fan: fanOf(minCard), lines: maxLines, overflow: true };
}

/** Copies in a pile overlap but leave each copy's name bar edge in sight. */
function fanOf(card: number): number {
  return Math.max(8, Math.round(card * 0.22));
}

/** Each pile's shape: its cards, attachments included, and which of them are tapped. */
export function pileShapes(piles: Pile[]): PileShape[] {
  return piles.map(pile => pile.items.flatMap(item => [item.permanent.tapped, ...item.attached.map(attached => attached.permanent.tapped)]));
}

export interface HalfSplit {
  /** Height given to the creature row, px; the support row takes the rest. */
  creatures: number;
  creatureFit: RowFit;
  supportFit: RowFit;
}

/**
 * Divides one player's half between its creature row and its land/support row
 * by what each needs, so a crowded row takes height from a sparse one.
 * Creatures are what a player reads most, so they win ties, and the support
 * row may run a little smaller than the creatures before it gains height.
 */
export function splitHalf(
  creatures: readonly PileShape[],
  support: readonly PileShape[],
  width: number,
  height: number,
  limits: { creatures: RowLimits; support: RowLimits; gap: number },
): HalfSplit {
  const usable = height - limits.gap;
  let best: (HalfSplit & { score: number }) | null = null;
  for (let share = 0.3; share <= 0.761; share += 0.02) {
    const top = Math.round(usable * share);
    const creatureFit = fitRow(creatures, width, top, limits.creatures);
    const supportFit = fitRow(support, width, usable - top, limits.support);
    const c = creatures.length ? creatureFit.card : Infinity;
    const s = support.length ? supportFit.card + 12 : Infinity;
    const score = Math.min(c, s) * 1000 + (creatures.length ? creatureFit.card : 0);
    if (!best || score > best.score) best = { creatures: top, creatureFit, supportFit, score };
  }
  return best!;
}

/**
 * The hand strip's height, px: as tall as the hand can use while the board
 * keeps its card sizes. Heights are tried from `max` down; the first at which
 * no row of either half loses more than 3% of the card width it has with the
 * shortest hand wins. A sparse board lends the hand its spare height; a
 * crowded one keeps it. `boardHeight` is the board above and including the
 * hand; each half's width is its rows' width.
 */
export function handStrip(
  boardHeight: number,
  halves: { creatures: readonly PileShape[]; support: readonly PileShape[]; width: number }[],
  limits: { creatures: RowLimits; support: RowLimits; gap: number },
  range: { min: number; max: number; step: number },
): number {
  if (boardHeight <= 0 || halves.some(half => half.width <= 0)) return range.min;
  // Each half's rows: half the board above the hand, less its border and padding.
  const sizes = (hand: number): number[] => halves.flatMap(half => {
    const fit = splitHalf(half.creatures, half.support, half.width - 22, (boardHeight - hand) / 2 - 17, limits);
    return [fit.creatureFit.card, fit.supportFit.card];
  });
  const base = sizes(range.min);
  for (let hand = range.max; hand > range.min; hand -= range.step) {
    if (sizes(hand).every((card, index) => card >= base[index] * 0.97)) return hand;
  }
  return range.min;
}

/** Cards in hand, laid out across the strip. */
export interface HandFan {
  /** Each card's width, px. */
  card: number;
  /** From one card's left edge to the next's, px. */
  step: number;
  /** Whether each card but the last is partly covered by the next. */
  covered: boolean;
}

/** A covered card keeps at least this much of its left edge in view, px. */
const HAND_MIN_SLICE = 24;

/**
 * Lay out `count` cards in hand within `width` px: as large as `card.max`
 * while they fit side by side `gap` apart, then smaller, down to `card.min`,
 * and only then overlapping, each later card over the one before, its left
 * slice (name and cost) in view. A hand that fits keeps its cards apart.
 */
export function handFan(count: number, width: number, card: { min: number; max: number }, gap: number): HandFan {
  if (count <= 1) return { card: card.max, step: card.max + gap, covered: false };
  const side = Math.floor((width - gap * (count - 1)) / count);
  // A short strip can make the full size smaller than the floor; the full size wins.
  const size = Math.max(Math.min(card.min, card.max), Math.min(card.max, side));
  if (size * count + gap * (count - 1) <= width) return { card: size, step: size + gap, covered: false };
  return { card: size, step: Math.max(HAND_MIN_SLICE, (width - size) / (count - 1)), covered: true };
}

// ———————————————— Hand ribbons: the person's say

type RibbonSide = 'you' | 'opponent';
type RibbonOverride = 'pinned' | { tucked: unknown } | null;

/**
 * What a person asked of each hand ribbon, beside what the position asks.
 * `'pinned'` keeps a seat's hand out until it is tucked; `{ tucked }` holds it
 * tucked for that position (compared by identity) and lapses when another
 * position is shown. Each seat has its own; neither moves the other.
 */
export type RibbonOverrides = Readonly<Record<RibbonSide, RibbonOverride>>;

export const NO_RIBBON_OVERRIDES: RibbonOverrides = { you: null, opponent: null };

/**
 * Whether `side`'s hand is out at position `at`. `position` is what the
 * position asks by itself (its seat is acting, or open hands shows it);
 * `offered` is an offer sitting on one of its cards, which no tuck hides.
 */
export function ribbonIsOut(overrides: RibbonOverrides, side: RibbonSide, at: unknown, by: { position: boolean; offered: boolean }): boolean {
  if (by.offered) return true;
  const override = overrides[side];
  if (override === 'pinned') return true;
  if (override !== null && override.tucked === at) return false;
  return by.position;
}

/** Show hand / Tuck hand on `side`'s plate at position `at`: only that seat changes. */
export function toggleRibbon(overrides: RibbonOverrides, side: RibbonSide, at: unknown, position: boolean): RibbonOverrides {
  const out = ribbonIsOut(overrides, side, at, { position, offered: false });
  const next: RibbonOverride = out ? (position ? { tucked: at } : null) : (position ? null : 'pinned');
  return { ...overrides, [side]: next };
}
