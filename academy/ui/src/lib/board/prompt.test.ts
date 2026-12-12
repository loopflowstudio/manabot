import { readdirSync, readFileSync } from 'node:fs';

import { render } from 'svelte/server';
import { describe, expect, it } from 'vitest';

import type { ExperienceFrame } from '$lib/types';
import { offerChoiceLabel, primaryLabel, promptHint, promptLine } from './prompt';
import { boardView } from './view';
import Rail from './Rail.svelte';

const PLAYERS = { you: 'You', opponent: 'Heuristic' };

const FIXTURES = new URL('../../../../../managym/academy/fixtures/', import.meta.url);

function framesIn(value: unknown, found: ExperienceFrame[] = []): ExperienceFrame[] {
  if (Array.isArray(value)) value.forEach(item => framesIn(item, found));
  else if (value && typeof value === 'object') {
    const record = value as Record<string, unknown>;
    if (Array.isArray(record.offers) && record.projection && 'revision' in record && record.prompt) found.push(record as unknown as ExperienceFrame);
    Object.values(record).forEach(item => framesIn(item, found));
  }
  return found;
}

const frames = readdirSync(FIXTURES).filter(name => name.endsWith('.json'))
  .flatMap(name => framesIn(JSON.parse(readFileSync(new URL(name, FIXTURES), 'utf8'))));

describe('promptLine', () => {
  it.each(frames.map(frame => [frame.action_space, frame] as const))('%s: one short line in plain words', (_, frame) => {
    const line = promptLine(frame, boardView(frame, PLAYERS));
    expect(line.length).toBeGreaterThan(5);
    expect(line.length).toBeLessThan(110);
    expect(line).not.toMatch(/offer|commit|clause|nonparticipation/i);
  });

  it('leaves the live keyboard out of a recording', () => {
    const frame = structuredClone(frames[0]);
    frame.action_space = 'PRIORITY';
    for (const stack of [[], [{ id: 9, kind: 'spell', controller: 1, label: 'Lightning Bolt' }]]) {
      frame.projection.stack_objects = stack as typeof frame.projection.stack_objects;
      const view = boardView(frame, PLAYERS);
      expect(promptLine(frame, view)).toMatch(/Space/);
      expect(promptLine(frame, view, false)).not.toMatch(/Space/);
    }
  });

  it('names a card choice for what it is: a private look, a cost or a public choice', () => {
    const base = structuredClone(frames[0]);
    base.action_space = 'LOOK_AND_SELECT';
    const line = (stage: string) => {
      const frame = { ...base, projection: { ...base.projection, decision_context: { ...base.projection.decision_context!, stage } } };
      return promptLine(frame, boardView(frame, PLAYERS));
    };
    expect(line('private_inspection')).toMatch(/^Choose from the cards you looked at/);
    expect(line('additional_cost')).toMatch(/^Choose what to pay/);
    expect(line('select_cards')).toMatch(/^Choose from the offered cards/);
    base.projection.decision_context!.instruction = 'Exile a card from your hand.';
    expect(line('opening_exile')).toBe('Exile a card from your hand');
    expect(line('resolution_cast')).toMatch(/^Cast a spell now, or decline/);
    for (const stage of ['private_inspection', 'additional_cost', 'select_cards']) expect(line(stage)).not.toMatch(/reveal/i);
  });

  it('asks for the cost in the line and says how Space pays it in the hint', () => {
    const pay = frames.find(frame => frame.action_space === 'PAY_OR_NOT' && frame.projection.decision_context?.mana_cost);
    expect(pay).toBeDefined();
    const view = boardView(pay!, PLAYERS);
    expect(promptLine(pay!, view)).toMatch(/^Pay \{[^.]*$/);
    expect(promptHint(pay!, view)).toMatch(/^Space pays automatically/);
  });

  it('asks for a miracle reveal as a reveal, not a payment', () => {
    const pay = structuredClone(frames.find(frame => frame.action_space === 'PAY_OR_NOT' && frame.projection.decision_context?.mana_cost)!);
    pay.projection.decision_context!.stage = 'miracle';
    expect(promptLine(pay, boardView(pay, PLAYERS))).toMatch(/^Reveal .+ for miracle\?$/);
  });

  it('keeps committed costs out of the payment prompt', () => {
    const pay = frames.find(frame => frame.action_space === 'PAY_OR_NOT' && frame.projection.decision_context?.mana_cost)!;
    const paying = { ...pay, projection: { ...pay.projection, decision_context: { ...pay.projection.decision_context!,
      paid: [{ phrase: 'Gray Ogre, sacrificed when the payment completes' }, { phrase: 'tapped Hill Giant to crew' }] } } };
    expect(promptLine(paying, boardView(paying, PLAYERS))).toBe(promptLine(pay, boardView(pay, PLAYERS)));
  });

  it('shows the native balance without recomputing it from the pool', () => {
    const pay = structuredClone(frames.find(frame => frame.action_space === 'PAY_OR_NOT' && frame.projection.decision_context?.mana_cost)!);
    const context = pay.projection.decision_context!;
    context.mana_cost = '{1}{R}';
    context.mana_progress = { remaining: '{1}', floating: '{R}' };
    const view = boardView(pay, PLAYERS);
    expect(promptLine(pay, view)).toContain('{1} left · {R} floating');
    expect(primaryLabel(pay, view)?.text).toBe('Auto pay {1}');
    delete context.mana_progress;
    expect(promptLine(pay, view)).toMatch(/^Pay \{1\}\{R\}/);
    expect(primaryLabel(pay, view)?.text).toBe('Auto pay {1}{R}');
  });

  it('names a tap-pays choice, a mana color, combat damage and replacement order by what they ask, other modal choices as modes', () => {
    const pay = frames.find(frame => frame.action_space === 'PAY_OR_NOT' && frame.projection.decision_context?.mana_cost)!;
    const modal = (stage: string): ExperienceFrame => ({ ...pay, action_space: 'MODAL', projection: { ...pay.projection,
      decision_context: { ...pay.projection.decision_context!, stage, source: { ...pay.projection.decision_context!.source!, label: 'Appeal to Eirdu' } } } });
    const line = (frame: ExperienceFrame): string => promptLine(frame, boardView(frame, PLAYERS));
    expect(line(modal('payment'))).toBe('Choose what the tap pays for Appeal to Eirdu');
    expect(line(modal('mode'))).toBe('Choose a mode for Appeal to Eirdu');
    expect(line(modal('optional_effect'))).toBe('Take the optional effect, or decline (Appeal to Eirdu)');
    expect(line(modal('each_player_may'))).toBe('Take the optional effect, or decline (Appeal to Eirdu)');
    expect(line(modal('mana_color'))).toBe('Choose the mana to add');
    expect(line(modal('assign_combat_damage'))).toBe('Assign combat damage');
    expect(line(modal('choose_creature_type'))).toBe('Choose a creature type');
    expect(line(modal('name_card'))).toBe('Name a card for Appeal to Eirdu');
    expect(line(modal('order_replacement'))).toBe('Choose which replacement applies next');
    const may = modal('order_replacement');
    may.offers = [may.offers[0], { ...may.offers[0], action_type: 'DECLINE_CHOICE' }];
    expect(line(may)).toBe("Apply this replacement, or don't");
    expect(line(modal('divide'))).toBe('Divide among targets for Appeal to Eirdu');
    expect(line(modal('entry_choice'))).toBe('Choose as Appeal to Eirdu enters');
    expect(line(modal('order_entry_choices'))).toBe('Choose which entering permanent to decide next');
    expect(line(modal('partition_piles'))).toBe('Put each card into the face-up or face-down pile (Appeal to Eirdu)');
    expect(line(modal('choose_pile'))).toBe('Choose which pile goes to hand (Appeal to Eirdu)');
  });

  it('invites a land or a sorcery-speed spell only in your own main phase', () => {
    const frame = structuredClone(frames[0]);
    frame.action_space = 'PRIORITY';
    frame.projection.stack_objects = [];
    frame.projection.turn.active_player_id = frame.projection.opponent.id;
    expect(promptLine(frame, boardView(frame, PLAYERS))).not.toMatch(/Play a land/);
  });

  it('asks about the original stack entry or the pending copy', () => {
    const frame = structuredClone(frames.find(candidate => candidate.action_space === 'CHOOSE_TARGET')!);
    const context = frame.projection.decision_context!;
    const line = (): string => promptLine(frame, boardView(frame, PLAYERS));
    context.retarget = { subject: { kind: 'stack', label: 'Arc Trail', id: 291 }, chosen: [null] };
    expect(line()).toBe('Choose target 2 for Arc Trail · #291');
    frame.projection.stack_objects = [213, 214].map(id => ({
      id, kind: 'activated_ability', controller: 0, label: 'Deal 2 damage to target any target',
    }));
    context.retarget = { subject: { kind: 'stack', label: 'Ability of Weaponize the Monsters', id: 213 }, chosen: [] };
    expect(line()).toBe('Choose target 1 for Ability of Weaponize the Monsters · #213');
    context.retarget = { subject: { kind: 'copy', label: 'Lightning Bolt' }, chosen: [] };
    expect(line()).toBe('Choose target 1 for a copy of Lightning Bolt');
  });
});

describe('stack names in the prompt', () => {
  /** Seat 0 sacrificed a Food Token; its ability waits, its rules text in seat 0's words. */
  function food(viewer: 0 | 1): ExperienceFrame {
    const frame = structuredClone(frames[0]);
    frame.action_space = 'PRIORITY';
    frame.projection.decision_context = undefined;
    frame.projection.agent.player_index = viewer;
    frame.projection.opponent.player_index = 1 - viewer;
    frame.projection.stack_objects = [{ id: 31, kind: 'activated_ability', controller: 0, label: 'You gain 3 life', source_permanent: 77 }];
    return frame;
  }

  it('names an ability by its kind and controller, never in its controller\'s words', () => {
    expect(promptLine(food(1), boardView(food(1), PLAYERS)))
      .toBe("Your opponent's activated ability is on the stack. Respond, or Space to pass priority");
    expect(promptLine(food(0), boardView(food(0), PLAYERS)))
      .toBe('Your activated ability is on the stack. Respond, or Space to pass priority');
  });

  it('passes priority from either seat, with the top named in the accessible label', () => {
    for (const viewer of [0, 1] as const) {
      const frame = food(viewer);
      frame.offers = [{ ...frame.offers[0], id: 1, verb: 'pass_priority', label: 'Pass priority', focus: [] }];
      const label = primaryLabel(frame, boardView(frame, PLAYERS))!;
      expect(label.text).toBe('Pass priority');
      expect(label.description).toBe(`Pass priority with ${viewer === 0 ? 'your' : "your opponent's"} activated ability on the stack`);
      expect(label.description).not.toContain('gain 3 life');
    }
  });

  it('names a triggered ability of an older frame by its kind too', () => {
    const frame = structuredClone(frames[0]);
    frame.action_space = 'PRIORITY';
    frame.projection.decision_context = undefined;
    frame.projection.stack_objects = [{ id: 9, kind: 'triggered_ability', controller: frame.projection.agent.player_index,
      label: 'Fire Nation Cadets — Whenever this attacks (while your graveyard has at least 1 Lesson): Add {R}{R}.' }];
    expect(promptLine(frame, boardView(frame, PLAYERS), false)).toBe('Your triggered ability is on the stack. Respond, or pass priority');
  });
});

describe('primaryLabel', () => {
  function emptyStack(): ExperienceFrame {
    const frame = structuredClone(frames[0]);
    frame.action_space = 'PRIORITY';
    frame.projection.decision_context = undefined;
    frame.projection.stack_objects = [];
    frame.projection.agent.stack = [];
    frame.projection.opponent.stack = [];
    frame.offers = [{
      id: 0, actor: frame.projection.agent.player_index, verb: 'pass_priority',
      label: 'Pass priority', confirm_label: 'Pass priority', action_type: 'PASS_PRIORITY',
      source: null, help: null, choices: [], focus: [],
    }];
    return frame;
  }

  it.each([
    ['BEGINNING_UPKEEP', 'To draw'],
    ['PRECOMBAT_MAIN_STEP', 'To combat'],
    ['POSTCOMBAT_MAIN_STEP', 'To end step'],
  ])('%s: says what passing does next', (step, text) => {
    const frame = emptyStack();
    frame.projection.turn.step = step;
    const label = primaryLabel(frame, boardView(frame, PLAYERS));
    expect(label?.text).toBe(text);
    expect(label?.description).toContain('Pass priority');
  });

  it('names the next damage step while the stack is empty', () => {
    const frame = emptyStack();
    frame.projection.turn.step = 'COMBAT_FIRST_STRIKE_DAMAGE';
    expect(primaryLabel(frame, boardView(frame, PLAYERS))?.text).toBe('To regular damage');
    frame.projection.turn.step = 'COMBAT_DAMAGE';
    expect(primaryLabel(frame, boardView(frame, PLAYERS))?.text).toBe('To end of combat');
  });

  it('passes priority while a spell waits, naming the spell', () => {
    const frame = emptyStack();
    frame.projection.stack_objects = [{ id: 9001, kind: 'spell', controller: 0, label: 'Lightning Bolt' }];
    const view = boardView(frame, PLAYERS);
    expect(primaryLabel(frame, view)?.text).toBe('Pass priority');
    expect(primaryLabel(frame, view)?.description).toContain('with Lightning Bolt on the stack');
    expect(promptLine(frame, view)).toContain('Lightning Bolt is on the stack');
  });

  it('skips blockers when nothing attacks', () => {
    const frame = emptyStack();
    frame.projection.turn.step = 'COMBAT_DECLARE_ATTACKERS';
    [frame.projection.agent, frame.projection.opponent].forEach(player => player.battlefield.forEach(permanent => { permanent.attacking = false; }));
    expect(primaryLabel(frame, boardView(frame, PLAYERS))?.text).toBe('To end of combat');
  });

  it('shows the cost a payment pays', () => {
    const pay = frames.find(frame => frame.offers.some(offer => offer.verb === 'pay') && frame.projection.decision_context?.mana_cost)!;
    expect(primaryLabel(pay, boardView(pay, PLAYERS))?.text).toBe(`Auto pay ${pay.projection.decision_context!.mana_cost}`);
  });

  it('says the cost on the button and the lands it taps in its accessible name', () => {
    const pay = frames.find(frame => frame.offers.some(offer => offer.verb === 'pay') && frame.projection.decision_context?.mana_cost)!;
    const lands = pay.projection.agent.battlefield.filter(permanent => permanent.types?.is_land).slice(0, 2);
    const preview = {
      state: 'exact' as const, explanation: '', cost: pay.projection.decision_context!.mana_cost!,
      sources: lands.map(land => ({ source: { kind: 'object' as const, id: { entity: land.id, incarnation: 0 } }, label: 'x', output: { amounts: [0, 1, 0, 0, 0, 0], classes: [] } })),
      pool_after_production: null, pool_after_spending: null,
    };
    const cost = pay.projection.decision_context!.mana_cost;
    const names = lands.map(land => land.name);
    const listed = names[0] === names[1] ? `${names[0]} ×2` : names.join(', ');
    const label = primaryLabel(pay, boardView(pay, PLAYERS), preview);
    expect(label?.text).toBe(`Auto pay ${cost}`);
    expect(label?.description).toBe(`${pay.offers.find(offer => offer.verb === 'pay')!.label}: ${cost} · ${listed}`);
    // A preview that is not exact draws nothing; the button keeps the cost.
    expect(primaryLabel(pay, boardView(pay, PLAYERS), { ...preview, state: 'needs_choice' })?.text).toBe(`Auto pay ${cost}`);
  });
});

describe('offerChoiceLabel', () => {
  it('disambiguates identical target labels by board state or ordinal while leaving unique labels alone', () => {
    const base = structuredClone(frames.find(f => f.action_space === 'CHOOSE_TARGET') ?? frames[0]);
    base.projection.agent.battlefield = [
      { id: 10, name: 'Ally', controller_id: 0, tapped: false, power: 1, toughness: 1, damage: 0, summoning_sick: false, plus1_counters: 0 },
    ] as typeof base.projection.agent.battlefield;
    base.projection.opponent.battlefield = [
      { id: 20, name: 'Ally', controller_id: 1, tapped: true, power: 1, toughness: 1, damage: 0, summoning_sick: false, plus1_counters: 0 },
      { id: 21, name: 'Ally', controller_id: 1, tapped: false, power: 1, toughness: 1, damage: 0, summoning_sick: false, plus1_counters: 0 },
      { id: 30, name: 'Gray Ogre', controller_id: 1, tapped: false, power: 2, toughness: 2, damage: 0, summoning_sick: false, plus1_counters: 0 },
    ] as typeof base.projection.opponent.battlefield;
    const makeOffer = (id: number, label: string, displayId: number) => ({
      offer: {
        id,
        actor: 0,
        verb: 'choose' as const,
        source: null,
        label,
        help: null,
        choices: [],
        confirm_label: label,
        action_type: 'CHOOSE_TARGET',
        focus: [displayId],
      },
      number: id + 1,
      anchor: { kind: 'object' as const, id: displayId },
    });
    const list = [
      makeOffer(0, 'Target Ally', 10),
      makeOffer(1, 'Target Ally', 20),
      makeOffer(2, 'Target Ally', 21),
      makeOffer(3, 'Target Gray Ogre', 30),
    ];
    expect(offerChoiceLabel(list[0], list, base.projection)).toBe('Target Ally (yours)');
    expect(offerChoiceLabel(list[1], list, base.projection)).toBe('Target Ally (theirs · tapped)');
    expect(offerChoiceLabel(list[2], list, base.projection)).toBe('Target Ally (theirs)');
    expect(offerChoiceLabel(list[3], list, base.projection)).toBe('Target Gray Ogre');

    // Identical cards in hand (not on the battlefield) stay clean without (#1)/(#2) suffixes.
    const handList = [
      makeOffer(10, 'Play Island', 901),
      makeOffer(11, 'Play Island', 902),
    ];
    expect(offerChoiceLabel(handList[0], handList, base.projection)).toBe('Play Island');
    expect(offerChoiceLabel(handList[1], handList, base.projection)).toBe('Play Island');
  });
});

it('inspects the exact same-name creature reserved to crew', () => {
  const frame = structuredClone(frames.find(candidate =>
    candidate.projection.decision_context && candidate.projection.agent.battlefield.length > 0
  )!);
  const layer = frame.projection.agent.battlefield;
  const first = { ...layer[0], name: 'Hill Giant' };
  const second = { ...first, id: 99_002 };
  frame.projection.agent.battlefield = [first, second];
  const noop = (): void => {};
  for (const giant of [first, second]) {
    const phrase = `Hill Giant · #${giant.id} will tap when you finish`;
    frame.projection.decision_context!.paid = [{
      phrase,
      object: {
        label: 'Hill Giant', display_id: giant.id, entity_id: giant.id,
        subject: { kind: 'object', id: { entity: giant.id, incarnation: 0 } },
      },
    }];
    const { body } = render(Rail, { props: {
      frame, view: boardView(frame, PLAYERS), line: 'Choose a creature to crew', hint: null,
      live: true, primaryText: null, status: '', whose: 'Your choice', thinking: null,
      opponentChoosing: false, workStarted: null, interrupted: false, canPassTurn: false,
      history: [], opponentName: PLAYERS.opponent, onact: noop, onpassturn: noop, onstack: noop,
      oninspect: noop, onpointoffer: noop, paymentNote: null,
    } });
    expect(body).toContain(`data-inspect-permanent="${giant.id}"`);
    expect(body).toContain(phrase);
    expect(body).not.toContain(`data-inspect-permanent="${giant.id === first.id ? second.id : first.id}"`);
  }
});
