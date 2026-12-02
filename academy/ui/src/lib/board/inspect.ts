/** Power/toughness provenance and rules text shared by Academy’s inspection surfaces. */
import type { CardFace } from '$lib/card-faces.svelte';
import type { CardState, ContinuousEffect, ObjectRenderId, PermanentState } from '$lib/types';
import type { HistoryLine, HistoryTurn } from './history';
import type { DecisionCard } from '$lib/decision-group';
import { stackKind, type StackItem, type TrayItem } from './view';

export interface PtPart {
  label: string;
  power: number;
  toughness: number;
  /** True for the starting value (printed or set); false for a change to it. */
  base: boolean;
}

export interface PtProvenance {
  power: number;
  toughness: number;
  parts: PtPart[];
}

const DURATIONS: Record<string, string> = {
  EndOfTurn: 'until end of turn',
  UntilYourNextTurn: 'until your next turn',
  WhileYouControlSource: 'while its source is controlled',
};

export function effectLabel(effect: ContinuousEffect): string {
  const duration = DURATIONS[effect.duration];
  return [effect.source ?? 'An effect', duration].filter(Boolean).join(', ');
}

/** The permanent's P/T as a sum of named parts, or null when it has none. */
export function ptProvenance(permanent: PermanentState, face: CardFace | null): PtProvenance | null {
  // The projection reports 0/0 for a noncreature; only a creature has power and toughness.
  const creature = permanent.types?.is_creature ?? true;
  if (!creature || permanent.power === null || permanent.toughness === null) return null;
  const effects = [...(permanent.effects ?? [])].sort((a, b) => a.timestamp - b.timestamp);
  const parts: PtPart[] = [];
  const set = effects.filter(effect => effect.modification === 'SetBasePt').at(-1);
  if (set) parts.push({ label: `Set by ${effectLabel(set)}`, power: set.power ?? 0, toughness: set.toughness ?? 0, base: true });
  else if (face?.power != null && face.toughness != null) {
    parts.push({ label: permanent.copy_of ? `Printed (copy of ${permanent.copy_of.name})` : 'Printed', power: face.power, toughness: face.toughness, base: true });
  }
  const counters = permanent.plus1_counters;
  if (counters) parts.push({ label: counterTerm('+1/+1', counters), power: counters, toughness: counters, base: false });
  for (const effect of effects) {
    if (effect.modification !== 'ModifyPt') continue;
    parts.push({ label: effectLabel(effect), power: effect.power ?? 0, toughness: effect.toughness ?? 0, base: false });
  }
  if (parts.some(part => part.base)) {
    const power = permanent.power - parts.reduce((sum, part) => sum + part.power, 0);
    const toughness = permanent.toughness - parts.reduce((sum, part) => sum + part.toughness, 0);
    if (power || toughness) parts.push({ label: 'Other effects', power, toughness, base: false });
  }
  return { power: permanent.power, toughness: permanent.toughness, parts };
}

/** "+2/+0", "−1/−1": a P/T change as printed in rules text. */
export function signed(power: number, toughness: number): string {
  const one = (value: number): string => (value < 0 ? `−${-value}` : `+${value}`);
  return `${one(power)}/${one(toughness)}`;
}

/** A keyword or counter kind as a label: `first_strike` reads "First strike". */
export function labelText(name: string): string {
  const words = name.replace(/_/g, ' ');
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function counterTerm(kind: string, count: number): string {
  return `${count} ${kind.replace(/_/g, ' ')} counter${count === 1 ? '' : 's'}`;
}

/** "2 stun counters", "1 stash counter": counters by kind, positive counts only. */
export function counterTerms(counters: Record<string, number> | undefined): string[] {
  return Object.entries(counters ?? {}).filter(([, n]) => n > 0).map(([kind, n]) => counterTerm(kind, n));
}

const SOURCE_CARD_TYPES = new Set([
  'artifact', 'battle', 'creature', 'enchantment',
  'instant', 'kindred', 'land', 'planeswalker', 'sorcery',
]);

/** Readable source quality phrase for hexproof-from and protection. */
export function sourceQuality(quality: string): string {
  return SOURCE_CARD_TYPES.has(quality) ? `${quality} sources` : quality;
}

/** Play permissions from the inspected card's viewer projection. */
export function permissionTerms(card: Pick<CardState, 'cast_permission' | 'cast_permissions'> | null, permanentName: (id: number) => string, playerName: (id: number) => string): string[] {
  const grants = card?.cast_permissions ?? (card?.cast_permission ? [card.cast_permission] : []);
  return grants.flatMap(grant => {
    const player = playerName(grant.player_id);
    const verb = grant.play_lands ? 'play' : 'cast';
    const terms: string[] = [];
    if (grant.source_permanent_id != null) {
      const source = permanentName(grant.source_permanent_id);
      terms.push(grant.follows_source_controller
        ? `The controller of ${source} may ${verb} this (currently ${player}).`
        : `${player} may ${verb} this while they control ${source}.`);
    }
    if (grant.flashback) {
      const duration = grant.this_turn ? ' this turn' : '';
      terms.push(`${player} may cast this with flashback${duration}. Exile it when it leaves the stack.`);
    }
    const rest: string[] = [];
    if (grant.cost != null) rest.push(`for ${grant.cost}`);
    if (grant.on_adventure) rest.push('as the permanent spell only');
    if (grant.this_turn && !grant.flashback) rest.push('this turn only');
    if (grant.through_next_turn) rest.push('until the end of their next turn');
    if (grant.own_turn_only) rest.push('during their own turn only');
    if (grant.after_turn != null) rest.push(`only after turn ${grant.after_turn}`);
    if (grant.flash) rest.push('as though it had flash');
    if (grant.any_mana) rest.push('spending mana of any type');
    if (grant.waterbend) rest.push('paying generic mana by waterbending');
    if (grant.foretold) rest.push('foretold, face down');
    if (grant.face_down) rest.push('face down, seen only while it may be played');
    if (grant.prepared) rest.push('as a prepared copy kept while linked to its source');
    if (grant.condition) rest.push(`only if ${grant.condition}`);
    if (rest.length || !terms.length) {
      terms.push(`${player} may ${verb} this${rest.length ? ' ' + rest.join(', ') : ''}.`);
    }
    return terms;
  });
}

/** What an inspection shows: a name, its rules text, and the object it reads, if one. */
export interface InspectSubject {
  name: string;
  text: string | null;
  permanent: number | null;
  card: number | null;
  /** `name` titles a stack ability with no visible source rather than naming a card. */
  ability?: boolean;
}

/**
 * What a name in a line inspects: the objects it stands for, where they are
 * at the shown stop. Text shows only when every subject is still there under
 * that name and they agree; a name-only line, a departed object or unlike
 * objects of one name ("2 Beast Tokens", a 3/3 and a 4/4 trample) show the
 * name alone, never another object's text. Only incarnation zero is indexed
 * by the board (see `presentation.ts`).
 */
export function subjectInspection(
  name: string,
  subjects: readonly ObjectRenderId[],
  permanents: ReadonlyMap<number, PermanentState>,
  cards: ReadonlyMap<number, CardState>,
): InspectSubject {
  const found = subjects.map(subject => {
    if (subject.incarnation !== 0) return null;
    const permanent = permanents.get(subject.entity);
    if (permanent) return permanent.name === name ? { text: permanent.text_box ?? null, permanent: permanent.id, card: null } : null;
    const card = cards.get(subject.entity);
    return card?.name === name ? { text: card.text_box ?? null, permanent: null, card: card.id } : null;
  });
  const [first] = found;
  if (found.length === 1 && first) return { name, ...first };
  const agreed = found.length > 1 && found.every(item => item !== null && item.text === first?.text);
  return { name, text: agreed ? first?.text ?? null : null, permanent: null, card: null };
}

/**
 * What a person chose to inspect, kept rather than what it showed: the
 * preview is read again from what is shown now, so a pinned subject never
 * shows a departed object's text, another stop's values, another viewer's
 * private cards or a history line the shown history no longer has. `scope`
 * names where it was chosen: the game and drawn viewer for the board and a
 * decision, the history track and line of play for a history line. Outside
 * that scope it shows nothing, and it shows again when the scope returns.
 */
export type InspectSelection = InspectChoice & { scope: string };

export type InspectChoice =
  /** A stack row, by entry id: its spell or live source, then its own instructions. */
  | { kind: 'stack'; entry: number }
  /** A drawn object by id. */
  | { kind: 'permanent' | 'card'; id: number }
  /** A card name in a shown history line, by line id and segment index: the line names its objects. */
  | { kind: 'line'; line: string; segment: number }
  /**
   * A card a shown decision offers but the board does not draw (a Lesson
   * outside the game, an arranged library card), by its tray anchor or group
   * item id, while a shown panel offers it.
   */
  | { kind: 'offered'; id: number };

/** A card a shown tray or grouped panel offers that the board does not draw. */
export interface OfferedCard {
  /** The tray anchor (sideboard candidate) or group item id the panel binds. */
  id: number;
  name: string;
  text: string | null;
}

/** What an inspection reads: the shown stop's stack rows and drawn objects, its history and its decision. */
export interface InspectBoard {
  /** The game and drawn viewer. */
  scope: string;
  stack: readonly StackItem[];
  permanents: ReadonlyMap<number, PermanentState>;
  cards: ReadonlyMap<number, CardState>;
  /** The history track and line of play `history` belongs to. */
  historyScope: string;
  /** The history as the rail shows it now. */
  history: readonly HistoryTurn[];
  /** The cards the shown tray or grouped panel offers that the board does not draw; none on a board with no panel. */
  offered: readonly OfferedCard[];
}

/**
 * What the panels on screen offer beyond the drawn board: the tray's
 * sideboard candidates (with their rules text) and a grouped decision's
 * items, each by the id the panel binds. Pass only what is shown.
 */
export function offeredCards(tray: readonly TrayItem[], items: readonly DecisionCard[]): OfferedCard[] {
  return [
    ...tray.flatMap(item => item.candidate ? [{ id: item.candidate.candidate_id, name: item.candidate.name, text: item.candidate.text_box ?? null }] : []),
    ...items.map(card => ({ id: card.item.entity, name: card.label, text: null })),
  ];
}

/** The shown history line with this id, a move or one of its consequences. */
export function historyLine(history: readonly HistoryTurn[], id: string): HistoryLine | null {
  for (const turn of history) {
    for (const line of turn.lines) {
      if (line.id === id) return line;
      const child = line.children.find(item => item.id === id);
      if (child) return child;
    }
  }
  return null;
}

/**
 * A stack row's preview: its spell's card (else the spell's recorded name
 * alone), or its ability's source while that exact appearance is visible,
 * else the ability's kind and recorded text.
 */
export function stackInspection(item: StackItem): InspectSubject {
  const { card, source } = item;
  if (card) return { name: card.name, text: card.text_box ?? null, permanent: null, card: card.id };
  if (source && 'tapped' in source) return { name: source.name ?? 'Permanent', text: source.text_box ?? null, permanent: source.id, card: null };
  if (source) return { name: source.name, text: source.text_box ?? null, permanent: null, card: source.id };
  // A spell whose card an older recording cannot single out keeps its recorded name, never another object's text or ids.
  if (item.announcing || item.entry.kind === 'spell') return { name: item.entry.label, text: null, permanent: null, card: null };
  return { name: stackKind(item), text: item.entry.label, permanent: null, card: null, ability: true };
}

/**
 * The selection as the shown board has it, or null when it is out of scope or
 * its stack entry or object is not drawn there: a card seen only through a
 * closed optional reveal (Open hands) or before it left must not keep its
 * name in the dock, nor a history name once the shown history lacks its line.
 */
export function inspected(selection: InspectSelection | null, board: InspectBoard): InspectSubject | null {
  if (!selection) return null;
  if (selection.kind === 'line') {
    if (selection.scope !== board.historyScope) return null;
    const segment = historyLine(board.history, selection.line)?.segments[selection.segment];
    return segment?.card ? subjectInspection(segment.card, segment.subjects ?? [], board.permanents, board.cards) : null;
  }
  if (selection.scope !== board.scope) return null;
  switch (selection.kind) {
    case 'stack': {
      const item = board.stack.find(row => row.entry.id === selection.entry);
      return item ? stackInspection(item) : null;
    }
    case 'permanent': {
      const permanent = board.permanents.get(selection.id);
      return permanent ? { name: permanent.name ?? 'Permanent', text: permanent.text_box ?? null, permanent: permanent.id, card: null } : null;
    }
    case 'card': {
      const card = board.cards.get(selection.id);
      return card ? { name: card.name, text: card.text_box ?? null, permanent: null, card: card.id } : null;
    }
    case 'offered': {
      const card = board.offered.find(item => item.id === selection.id);
      return card ? { name: card.name, text: card.text, permanent: null, card: null } : null;
    }
  }
}
