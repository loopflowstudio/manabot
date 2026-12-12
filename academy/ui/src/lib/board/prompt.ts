/**
 * The prompt's one line: what to do now, in plain words.
 *
 * `promptLine(frame, view, keys)` names the decision ("Choose blockers", "Pay {2}{U}");
 * `keys` false (a recording, where Space plays the transport) leaves out the
 * live keyboard's words.
 * `promptHint(frame, view)` describes how to answer a mana payment. The engine's
 * own instruction stays available behind the prompt's details; this line adds
 * no rules and chooses nothing.
 */
import type { ExperienceFrame, Observation, PermanentState } from '$lib/types';
import type { PaymentPreview } from '$lib/payment-preview';
import { payLabel, paymentPlan } from './payment';
import { stackSubject, type BoardView, type PlacedOffer } from './view';

function anyCards(view: BoardView): boolean {
  const permanents = [view.you, view.opponent].flatMap(side => [...side.creatures, ...side.support])
    .flatMap(pile => pile.items).flatMap(item => [item, ...item.attached]);
  return [view.you, view.opponent].some(side => side.hand.some(item => item.offers.length)) || permanents.some(item => item.offers.length)
    || view.stack.some(item => item.offers.length) || view.you.offers.length + view.opponent.offers.length > 0;
}

function yourMain(frame: ExperienceFrame): boolean {
  const { turn, agent } = frame.projection;
  return turn.active_player_id === agent.id && /MAIN/i.test(`${turn.phase} ${turn.step}`);
}

/** The creature a combat prompt asks about, when it is exactly one of yours. */
function askedCreature(frame: ExperienceFrame, view: BoardView): string | null {
  const asked = frame.projection.agent.battlefield.filter(permanent => view.asked.has(permanent.id));
  return asked.length === 1 ? asked[0].name ?? null : null;
}

/** What waits on top of the stack, named for the viewing seat. */
function topOfStack(frame: ExperienceFrame, view: BoardView): string | null {
  return view.stack[0] ? stackSubject(view.stack[0], frame.projection.agent.player_index) : null;
}

function capitalized(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** What the decision asks, in one stable line: hovering a choice never rewrites it. */
export function promptLine(frame: ExperienceFrame, view: BoardView, keys = true): string {
  const context = frame.projection.decision_context;
  const creature = askedCreature(frame, view);
  const source = context?.source?.label ?? null;
  const top = topOfStack(frame, view);
  const progress = context?.mana_progress;
  const balance = progress && progress.floating !== '{0}'
    ? `${progress.remaining} left · ${progress.floating} floating`
    : null;
  // Declining the tap does not decline the spell, so say what is being asked.
  if (context?.instruction.startsWith('Choose a creature to tap for harmonize')) {
    return `Tap a creature to cheapen ${source ?? 'this spell'}, or none`;
  }
  switch (frame.action_space) {
    case 'PRIORITY':
      if (top) return `${capitalized(top)} is on the stack. Respond, or ${keys ? 'Space to ' : ''}pass priority`;
      if (!anyCards(view)) return keys ? 'Nothing to play. Space passes' : 'Nothing to play';
      return `${yourMain(frame) ? 'Play a land or cast a spell' : 'Cast or activate now'}, or ${keys ? 'Space to ' : ''}pass`;
    case 'PAY_OR_NOT':
    case 'WATERBEND':
      // CR 702.94a: the reveal costs nothing now; the price is paid on a later cast.
      if (context?.stage === 'miracle') return `Reveal ${source ?? 'the drawn card'} for miracle?`;
      if (balance) return `${source ? `Pay for ${source} · ` : ''}${balance}`;
      if (context?.life_cost != null) return `Pay ${context.life_cost} life${source ? ` for ${source}` : ''}, or decline`;
      return context?.mana_cost
        ? `Pay ${context.mana_cost}${source ? ` for ${source}` : ''}`
        : `Pay the cost${source ? ` of ${source}` : ''}, or decline`;
    case 'CHOOSE_TARGET':
      if (context?.retarget) {
        const { subject, chosen } = context.retarget;
        const label = subject.kind === 'stack'
          ? `${subject.label} · #${subject.id}`
          : `a copy of ${subject.label}${subject.original == null ? '' : ` · #${subject.original}`}`;
        return `Choose target ${chosen.length + 1} for ${label}`;
      }
      return `Choose a target${source ? ` for ${source}` : ''}`;
    case 'DECLARE_ATTACKER':
      return creature ? `Attack with ${creature}?` : 'Choose attackers';
    case 'DECLARE_BLOCKER':
      return creature ? `Block with ${creature}: click an attacker, or don't block` : 'Choose blockers: click an attacker to block it';
    case 'LEARN':
      return 'Learn: take a Lesson, discard and draw, or skip';
    case 'ORDER_TRIGGERS':
      return 'Choose which trigger goes on the stack next';
    case 'DISCARD':
      return 'Choose a card to discard';
    case 'SCRY':
      return 'Scry: keep each card on top, or put it on the bottom';
    case 'LOOK_AND_SELECT':
      // One family serves private looks, costs and public choices: say which.
      // Opening-hand steps (mulligan bottom, begin on the battlefield, its exile) carry their own line.
      if (context?.stage.startsWith('opening_')) return context.instruction.replace(/\.$/, '');
      if (context?.stage === 'private_inspection') return `Choose from the cards you looked at${source ? ` (${source})` : ''}`;
      if (context?.stage === 'resolution_cast' || context?.stage === 'free_cast') return `Cast a spell now, or decline${source ? ` (${source})` : ''}`;
      if (context?.stage === 'additional_cost') return `Choose what to pay${source ? ` for ${source}` : ''}`;
      if (context?.stage === 'as_enters_exile') return `Choose cards to exile as ${source ?? 'the permanent'} enters`;
      if (context?.stage === 'as_enters_sacrifice') return `Choose permanents to sacrifice as ${source ?? 'the permanent'} enters`;
      return `Choose from the offered cards${source ? ` (${source})` : ''}`;
    case 'MODAL':
      // Mid-payment, a modal choice is what a tap pays, not a mode of the spell.
      if (context?.stage === 'payment') return `Choose what the tap pays${source ? ` for ${source}` : ''}${balance ? ` · ${balance}` : ''}`;
      if (context?.stage === 'mana_spend') return `Choose which mana to spend${balance ? ` · ${balance}` : ''}`;
      // A mana ability's color choice belongs to the tapped source, not the spell being paid.
      if (context?.stage === 'mana_color') return 'Choose the mana to add';
      if (context?.stage === 'assign_combat_damage') return 'Assign combat damage';
      if (context?.stage === 'choose_creature_type') return 'Choose a creature type';
      if (context?.stage === 'name_card') return `Name a card${source ? ` for ${source}` : ''}`;
      if (context?.stage === 'order_replacement') {
        // A lone "may" replacement has nothing to order.
        const optional = frame.offers.length === 2 && frame.offers.some(offer => offer.action_type === 'DECLINE_CHOICE');
        return optional ? "Apply this replacement, or don't" : 'Choose which replacement applies next';
      }
      if (context?.stage === 'divide') return `Divide among targets${source ? ` for ${source}` : ''}`;
      if (context?.stage === 'entry_choice') return `Choose as ${source ?? 'the permanent'} enters`;
      if (context?.stage === 'order_entry_choices') return 'Choose which entering permanent to decide next';
      if (context?.stage === 'partition_piles') return `Put each card into the face-up or face-down pile${source ? ` (${source})` : ''}`;
      if (context?.stage === 'choose_pile') return `Choose which pile goes to hand${source ? ` (${source})` : ''}`;
      if (context?.stage === 'optional_effect' || context?.stage === 'each_player_may') {
        return `Take the optional effect, or decline${source ? ` (${source})` : ''}`;
      }
      return `Choose a mode${source ? ` for ${source}` : ''}`;
    case 'LEGEND_RULE':
      return 'Choose which legendary permanent to keep';
    default:
      return frame.prompt?.title ?? '';
  }
}

/** The payment instructions hold steady as previews arrive and change. */
export function promptHint(frame: ExperienceFrame, view: BoardView): string | null {
  if (frame.action_space !== 'PAY_OR_NOT' || !frame.projection.decision_context?.mana_cost) return null;
  if (!view.primary) return 'Click lands to tap them yourself';
  return 'Space pays automatically, or click lands to tap them yourself';
}

/** Where passing priority on an empty stack leads: the next step, in words. */
const NEXT_STEP: Record<string, string> = {
  BEGINNING_UNTAP: 'To draw', BEGINNING_UPKEEP: 'To draw', BEGINNING_DRAW: 'To main',
  PRECOMBAT_MAIN_STEP: 'To combat', COMBAT_BEGIN: 'To attackers', COMBAT_DECLARE_ATTACKERS: 'To blockers',
  DECLARE_ATTACKERS_STEP: 'To blockers', COMBAT_DECLARE_BLOCKERS: 'To damage', DECLARE_BLOCKERS_STEP: 'To damage',
  COMBAT_FIRST_STRIKE_DAMAGE: 'To regular damage', COMBAT_DAMAGE: 'To end of combat', COMBAT_END: 'To main 2',
  POSTCOMBAT_MAIN_STEP: 'To end step', ENDING_END: 'To cleanup', END_STEP: 'To cleanup', ENDING_CLEANUP: 'To next turn',
};

/** The most characters the primary button shows on its one line, beside its key. */
export const PRIMARY_CHARS = 24;

export interface PrimaryLabel {
  /** What pressing it does next, shortly: "Pass priority", "To combat", "Pay {1}{U}". */
  text: string;
  /** The offer it commits and what follows, for the accessible name. */
  description: string;
}

/**
 * An offer's words on the board. The payment offer hands the choice of lands
 * to the automatic payer, so it reads "Auto pay"; the recorded label stays
 * "Pay the cost".
 */
export function offerText(offer: { verb?: string; label: string }): string {
  return offer.verb === 'pay' ? offer.label.replace(/^Pay the cost/, 'Auto pay') : offer.label;
}

/**
 * Disambiguate rail choice labels when two or more legal choices share the
 * same base text and point at distinct battlefield permanents (e.g. two
 * creatures with the same name). Unique labels are returned unchanged.
 */
export function offerChoiceLabel(
  placed: PlacedOffer,
  list: readonly PlacedOffer[],
  projection: Observation,
): string {
  const base = offerText(placed.offer);
  if (placed.anchor.kind !== 'object') return base;
  const peers = list.filter(
    candidate => candidate.anchor.kind === 'object' && offerText(candidate.offer) === base,
  );
  if (peers.length <= 1) return base;

  const byId = new Map<number, { perm: PermanentState; side: 'yours' | 'theirs' }>([
    ...projection.agent.battlefield.map(perm => [perm.id, { perm, side: 'yours' as const }] as const),
    ...projection.opponent.battlefield.map(perm => [perm.id, { perm, side: 'theirs' as const }] as const),
  ]);
  const infos = peers.map(peer => ({
    id: peer.offer.id,
    info: peer.anchor.kind === 'object' ? (byId.get(peer.anchor.id) ?? null) : null,
  }));
  const present = infos.flatMap(entry => (entry.info ? [entry.info] : []));
  // Only disambiguate battlefield permanents (not identical basic lands in hand).
  if (present.length === 0) return base;
  const sidesDiffer = new Set(present.map(entry => entry.side)).size > 1;
  const ptsDiffer = new Set(present.map(entry => `${entry.perm.power}/${entry.perm.toughness}`)).size > 1;
  const tappedDiffer = new Set(present.map(entry => Boolean(entry.perm.tapped))).size > 1;

  const describe = (entry: { perm: PermanentState; side: 'yours' | 'theirs' } | null): string => {
    if (!entry) return '';
    const { perm, side } = entry;
    const parts: string[] = [];
    if (sidesDiffer) parts.push(side);
    if (ptsDiffer && perm.power !== null && perm.toughness !== null) parts.push(`${perm.power}/${perm.toughness}`);
    if (perm.damage) parts.push(`${perm.damage} dmg`);
    if (perm.plus1_counters) parts.push(`+${perm.plus1_counters}/+${perm.plus1_counters}`);
    if (perm.attacking) parts.push('attacking');
    if (perm.blocking !== undefined) parts.push('blocking');
    if (tappedDiffer && perm.tapped) parts.push('tapped');
    return parts.join(' · ');
  };

  const tags = infos.map(entry => describe(entry.info));
  const myIdx = infos.findIndex(entry => entry.id === placed.offer.id);
  if (myIdx < 0) return base;
  const myTag = tags[myIdx];
  const sameTagIndices = tags.flatMap((tag, i) => (tag === myTag ? [i] : []));
  const ordinal = sameTagIndices.length > 1 ? `#${sameTagIndices.indexOf(myIdx) + 1}` : '';
  const suffix = [myTag, ordinal].filter(Boolean).join(' ');
  return suffix ? `${base} (${suffix})` : base;
}

/**
 * The primary button's words: what pressing it does next rather than the
 * offer's verb. With something on the stack it passes priority; on an empty
 * stack it moves to the next step. The offer committed is unchanged and named
 * in the description.
 */
export function primaryLabel(frame: ExperienceFrame, view: BoardView, preview: PaymentPreview | null = null): PrimaryLabel | null {
  const primary = view.primary;
  if (!primary) return null;
  const offer = primary.offer.label;
  if (primary.offer.verb === 'pay') {
    // The plan is the automatic payer's, read for this offer; without one the button keeps the cost.
    const context = frame.projection.decision_context;
    const full = payLabel(context?.mana_progress?.remaining ?? context?.mana_cost ?? null, paymentPlan(preview, frame), preview);
    // The button says the price on one line; the lands it taps are drawn on
    // the board and named in its accessible name.
    if (full) return { text: full.split(' · ')[0], description: `${offer}: ${full.slice('Auto pay '.length)}` };
    return { text: offerText(primary.offer), description: offerText(primary.offer) };
  }
  // Passing lets the top resolve only if every other player passes too, so
  // the button says what it does; the prompt line above names the top.
  const top = topOfStack(frame, view);
  if (top) return { text: 'Pass priority', description: `${offer} with ${top} on the stack` };
  const { turn, agent, opponent } = frame.projection;
  let next = NEXT_STEP[turn.step];
  if (turn.step === 'COMBAT_DECLARE_ATTACKERS' || turn.step === 'DECLARE_ATTACKERS_STEP') {
    const attacking = [agent, opponent].some(player => player.battlefield.some(permanent => permanent.attacking));
    if (!attacking) next = 'To end of combat';
  }
  return next ? { text: next, description: `${offer}: ${next.toLowerCase()}` } : { text: offer, description: offer };
}
