import { expect, test, type Page } from '@playwright/test';
import bolt from '../../../protocol/fixtures/bolt-target.json' with { type: 'json' };
import type { ExperienceFrame, PermanentState, PresentationEvent, RecoveryEnvelope } from '../src/lib/types';
import { denseFrame } from './fixtures/laptop-board';
import { gameReply } from './fixtures/game';

/** Setup with the matchup named, so first-visit defaults do not choose one. */
const SETUP = '/?hero=ur_lessons&villain=gw_allies';

function badgeFrame(): ExperienceFrame {
  const frame = denseFrame();
  let id = 700;
  function creature(name: string, power: number, toughness: number, state: Partial<PermanentState> = {}): PermanentState {
    return { id: ++id, name, power, toughness, base_power: power, base_toughness: toughness, controller_id: 0,
      tapped: false, summoning_sick: false, damage: 0, plus1_counters: 0, ...state };
  }
  const bear = { keywords: ['defender'], keyword_grants: {} };
  const prowess = [{ label: 'Prowess' }];
  const { agent, opponent } = frame.projection;
  agent.battlefield = [
    creature('Platypus-Bear', 2, 3, { ...bear, attacks_despite_defender: true }),
    creature('Mai, Jaded Edge', 1, 3, { summoning_sick: true, keyword_abilities: prowess }),
    creature('Fire Nation Cadets', 1, 2, { keyword_abilities: [{ label: 'Firebending 2' }] }),
    creature('Sokka, Tenacious Tactician', 3, 3),
    creature('Ally', 1, 1, { is_token: true, keywords: ['menace'], keyword_grants: { menace: { source: 'Sokka, Tenacious Tactician' } },
      keyword_abilities: [{ label: 'Prowess', granted: true, source: 'Sokka, Tenacious Tactician' }] }),
  ];
  opponent.battlefield = [
    creature('Platypus-Bear', 2, 3, bear),
    creature('Ty Lee, Chi Blocker', 2, 1, { keywords: ['flash'], keyword_grants: {}, keyword_abilities: prowess }),
    creature('Fire Nation Cadets', 1, 2, { restrictions: [{ kind: 'doesnt_untap', source: 'Watery Grasp' }] }),
    creature('Soldier', 1, 1, { is_token: true }),
    creature('Soldier', 1, 1, { is_token: true, keyword_abilities: [{ label: 'Firebending 1' }] }),
    creature('Sire of Seven Deaths', 7, 7, { keywords: ['first_strike', 'vigilance', 'menace', 'trample', 'reach', 'lifelink'],
      keyword_grants: {}, keyword_abilities: [{ label: 'Ward—Pay 7 life' }, { label: 'Ward—Discard a card', granted: true, effect_timestamp: 9 }],
      effects: [{ modification: 'GrantStatic', timestamp: 9, source: 'Shield', duration: 'EndOfTurn' }] }),
  ].map(card => ({ ...card, controller_id: 1 }));
  agent.hand = agent.hand.slice(0, 3);
  agent.zone_counts.HAND = agent.hand.length;
  return frame;
}

async function show(page: Page, frame: ExperienceFrame, history: PresentationEvent[] = []) {
  const game = gameReply();
  let publish = () => {};
  await page.routeWebSocket('**/ws/play', socket => {
    publish = () => socket.send(JSON.stringify({
      type: 'observation', ...game,
      recovery: { ...bolt.recovery as RecoveryEnvelope, frame, accepted_commands: [], presentation_tail: history, presentation_cursor: history.at(-1)?.seq ?? 0, replay_cursor: frame.revision },
    }));
    socket.onMessage(raw => {
      if (['new_game', 'resume'].includes(JSON.parse(String(raw)).type)) publish();
    });
  });
  await page.goto(SETUP);
  await expect(page.getByTestId('connection-badge')).toHaveText('connected');
  await page.getByRole('button', { name: 'Start game', exact: true }).click();
  await expect(page.getByTestId('game')).toBeVisible();
  await page.evaluate(() => document.fonts.ready);
  return () => {
    frame.revision++;
    frame.frame_hash = `badges-${frame.revision}`;
    publish();
  };
}

async function wholeChips(page: Page) {
  await page.evaluate(() => document.fonts.ready);
  const { count, collisions } = await page.evaluate(() => {
    const chips = [...document.querySelectorAll<HTMLElement>('button.field .chip')];
    const collisions = chips.flatMap(chip => {
      const card = chip.closest<HTMLElement>('button.field')!;
      const rect = chip.getBoundingClientRect();
      const art = chip.closest('.art')?.getBoundingClientRect();
      const overlaps = [...card.querySelectorAll('.pt, .policy')].some(plate => {
        const p = plate.getBoundingClientRect();
        return rect.left < p.right && p.left < rect.right && rect.top < p.bottom && p.top < rect.bottom;
      });
      return chip.scrollWidth > chip.clientWidth || overlaps || (art && (
        rect.left < art.left || rect.right > art.right || rect.top < art.top || rect.bottom > art.bottom
      )) ? [`${card.dataset.cardName} ${chip.textContent}`] : [];
    });
    return { count: chips.length, collisions };
  });
  expect(count).toBeGreaterThan(0);
  expect(collisions).toEqual([]);
}

test('same-name Monk Tokens have their own art, frame, stack thumbnail, history preview and credit', async ({ page }) => {
  const frame = badgeFrame();
  const white = 'token.monk_1_1_w_prowess';
  const red = 'token.monk';
  const printings = new Map([
    [white, { color: 'W', artist: 'White Monk artist' }],
    [red, { color: 'R', artist: 'Red Monk artist' }],
  ]);
  const monk: PermanentState = {
    ...frame.projection.agent.battlefield[1], name: 'Monk Token', is_token: true, summoning_sick: false,
    power: 1, toughness: 1, base_power: 1, base_toughness: 1, definition_key: white,
  };
  frame.projection.agent.battlefield = [monk, { ...monk, id: 720, definition_key: red }];
  frame.projection.opponent.battlefield = [];
  frame.projection.stack_objects = [
    { id: 730, kind: 'triggered_ability', controller: 0, label: 'Prowess', source_object: 720 },
  ];

  await page.route('**/api/card-faces?**', route => {
    const params = new URL(route.request().url()).searchParams;
    const faces = params.get('of') === 'key' ? params.getAll('names').flatMap(key => {
      const printing = printings.get(key);
      return printing ? [[key, {
        cost: '', colors: [printing.color], type_line: 'Token Creature — Monk', keywords: [], power: 1, toughness: 1,
      }]] : [];
    }) : [];
    return route.fulfill({ json: Object.fromEntries(faces) });
  });
  await page.route('**/api/card-art/**', route => {
    const url = new URL(route.request().url());
    if (url.pathname.endsWith('/credits')) {
      const credits = url.searchParams.getAll('keys').flatMap(key => {
        const printing = printings.get(key);
        return printing ? [[key, { artist: printing.artist, source: `https://scryfall.com/${key}`, copyright: 'Wizards' }]] : [];
      });
      return route.fulfill({ json: Object.fromEntries(credits) });
    }
    const key = url.pathname.split('/').at(-1)?.replace(/\.jpg$/, '');
    if (url.searchParams.get('of') !== 'key' || !key || !printings.has(key)) return route.fulfill({ status: 204 });
    return route.fulfill({ contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>' });
  });

  await show(page, frame, [{
    seq: 900, group: 900, from_revision: frame.revision - 1, to_revision: frame.revision,
    caused_by: null, importance: 'normal', suggested_ms: 400, sound: null,
    kind: { kind: 'died', objects: [{ entity: 731, incarnation: 2 }] },
    labels: { objects: { '731:2': 'Monk Token' }, object_keys: { '731:2': white } },
  }]);
  for (const [id, key] of [[monk.id, white], [720, red]] as const) {
    const card = page.locator(`button.field[data-object-id="${id}"]`);
    const color = printings.get(key)!.color.toLowerCase();
    await expect(card.locator('.bar')).toHaveAttribute('style', new RegExp(`--bar: var\\(--card-${color}\\)`));
    await expect(card.locator('.picture')).toHaveCSS('background-image', new RegExp(`${key}\\.jpg\\?of=key`));
    await expect(card.getByTestId('pile-count-badge')).toHaveCount(0);
  }
  await expect(page.getByTestId('stack-entry').locator('.thumb')).toHaveCSS('background-image', /token\.monk\.jpg\?of=key/);
  await page.locator('button.field[data-object-id="720"]').focus();
  const preview = page.getByTestId('card-preview');
  await expect(preview).toContainText('Token Creature — Monk');
  await expect(preview.locator('.art')).toHaveCSS('background-image', /token\.monk\.jpg\?of=key/);

  await page.locator('[data-history-seq="900"] .card-name').hover();
  await expect(preview).toContainText('Token Creature — Monk');
  await expect(preview.locator('.art')).toHaveCSS('background-image', /token\.monk_1_1_w_prowess\.jpg\?of=key/);

  await page.getByTestId('game-menu').click();
  const credits = page.getByRole('region', { name: 'Settings' }).getByTestId('art-credits');
  await expect(credits).toBeVisible();
  await credits.locator('summary').click();
  await expect(credits.locator('li')).toHaveText(['Monk Token — Red Monk artist', 'Monk Token — White Monk artist']);
});

for (const colorScheme of ['light', 'dark'] as const) {
  test(`battlefield badges and inspection in ${colorScheme} at 1280×800`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
    const frame = badgeFrame();
    // In dark mode the card-face service is unavailable. The same effective
    // badge, provenance and inspection assertions run in both themes.
    if (colorScheme === 'dark') await page.route('**/api/card-faces?**', route => route.fulfill({ json: {} }));
    const publish = await show(page, frame);
    const card = (id: number) => page.locator(`button.field[data-object-id="${id}"]`);
    const chips = (id: number) => card(id).locator('.chip');
    await expect(chips(701)).toHaveText(['Defender']);
    await expect(chips(701)).toHaveCSS('text-decoration-line', 'line-through');
    await expect(chips(706)).toHaveCSS('text-decoration-line', 'none');
    await expect(card(702).locator('.sick svg')).toHaveAttribute('width', '16');
    await expect(card(702).locator('.sick')).toHaveAttribute('title', 'Summoning sick');
    await expect(chips(702).last()).toHaveText('Prowess');
    await expect(chips(703)).toHaveText(['Firebending 2']);
    await expect(card(705).locator('.chip.granted')).toHaveText(['Menace', 'Prowess']);
    await expect(chips(707)).toHaveText(['Prowess']);
    await expect(card(707)).toHaveAccessibleName(/Flash/);
    await expect(chips(708)).toHaveText(["Doesn't untap"]);
    await expect(chips(709)).toHaveCount(0);
    await expect(chips(710)).toHaveText(['Firebending 1']);
    await expect(page.getByTestId('pile-count-badge')).toHaveCount(0);
    await expect(chips(711).last()).toHaveText(/^\+\d+$/);
    await wholeChips(page);
    await page.screenshot({ path: testInfo.outputPath('battlefield.png') });

    const inspect = page.getByTestId('card-preview');
    await card(701).focus();
    await expect(inspect).toContainText('Defender · can attack anyway');
    await card(705).focus();
    await expect(inspect).toContainText('Prowess · Sokka, Tenacious Tactician');
    await card(707).focus();
    await expect(inspect).toContainText('Flash');
    await card(711).focus();
    await expect(inspect).toContainText('Ward—Pay 7 life');
    await expect(inspect).toContainText('Ward—Discard a card · Shield, until end of turn');

    await page.screenshot({ path: testInfo.outputPath('inspection.png') });

    // A later grant survives ability loss. Removing that grant on the next
    // frame must clear it even though the card keeps its public id and face.
    const stripped = frame.projection.agent.battlefield[1];
    stripped.abilities_lost = true;
    stripped.keyword_abilities = [{ label: 'Ward {2}', granted: true, effect_timestamp: 11 }];
    stripped.effects = [
      { modification: 'LoseAllAbilities', timestamp: 10, source: 'Frogify', duration: 'Indefinite' },
      { modification: 'GrantStatic', timestamp: 11, source: 'Shield', duration: 'EndOfTurn' },
    ];
    publish();
    await expect(card(702)).toHaveAccessibleName(/Lost base abilities · Frogify.*Ward \{2\} · Shield/);
    await expect(card(702).locator('.chip.granted')).toHaveText('Ward {2}');
    delete stripped.keyword_abilities;
    stripped.effects.pop();
    publish();
    await expect(card(702)).toHaveAccessibleName(/No abilities · Frogify/);
    await expect(card(702).locator('.chip.granted')).toHaveCount(0);

    // Crowd the same row. The copy's hidden facts remain available after the
    // resize, including if a two-line name and a turned card leave no chip row.
    const crowded = frame.projection.agent.battlefield;
    const fresh = crowded[1];
    delete fresh.abilities_lost;
    delete fresh.effects;
    fresh.keyword_abilities = [{ label: 'Prowess' }];
    fresh.keywords = ['flying', 'haste', 'trample'];
    fresh.counters = { charge: 2 };
    fresh.restrictions = [{ kind: 'cant_block' }];
    for (let i = 0; i < 18; ++i) crowded.push({ ...fresh, id: 800 + i, tapped: i % 2 === 0, plus1_counters: i + 1 });
    publish();
    await expect(card(817)).toBeVisible();
    await expect(card(802).locator('.overflow')).toHaveText(/^\+\d+$/);
    await expect(card(802).locator('.overflow')).toHaveAttribute('title', /Prowess|Trample/);
    await expect(card(802)).toHaveAccessibleName(/Summoning sick.*Can't block.*Prowess/);
    expect((await card(817).boundingBox())!.width).toBeLessThan(80);
    await wholeChips(page);
    await page.mouse.move(4, 4);
    await page.screenshot({ path: testInfo.outputPath('crowded.png') });
  });
}

for (const colorScheme of ['light', 'dark'] as const) {
  test(`headline abilities fit beside lands and a four-card hand in ${colorScheme}`, async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 800 });
    await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
    const frame = denseFrame();
    const { agent, opponent } = frame.projection;
    agent.hand = agent.hand.slice(0, 4);
    agent.zone_counts.HAND = 4;
    const [cadets, tyLee, unagi] = agent.battlefield.filter(p => p.power !== null).slice(0, 3);
    Object.assign(cadets, { name: 'Fire Nation Cadets', power: 1, toughness: 2, tapped: false, damage: 0, keyword_abilities: [{ label: 'Firebending 2' }] });
    Object.assign(tyLee, { name: 'Ty Lee, Chi Blocker', power: 2, toughness: 1, keywords: ['flash'], tapped: true, restrictions: [{ kind: 'doesnt_untap', source: 'Watery Grasp' }],
      keyword_abilities: [{ label: 'Prowess' }] });
    Object.assign(unagi, { name: 'The Unagi of Kyoshi Island', power: 5, toughness: 5, keywords: ['flash'], tapped: false, keyword_abilities: [{ label: 'Ward—Waterbend {4}' }] });
    agent.battlefield = [cadets, tyLee, unagi, ...agent.battlefield.filter(p => p.types?.is_land)];
    opponent.battlefield = opponent.battlefield.filter(p => p.types?.is_land);
    await show(page, frame);
    const card = (id: number) => page.locator(`button.field[data-object-id="${id}"]`);
    await expect(card(cadets.id).locator('.chip')).toHaveText([/^Firebend(ing)? 2$/]);
    await expect(card(tyLee.id).locator('.chip')).toHaveText(["Doesn't untap", 'Prowess']);
    await expect(card(unagi.id).locator('.chip')).toHaveText(['Ward']);
    await expect(card(unagi.id).locator('.chip')).toHaveAttribute('title', 'Ward—Waterbend {4}');
    // The board chooses the card size from both rows and the hand.
    expect((await card(cadets.id).boundingBox())!.width).toBeLessThanOrEqual(82);
    await wholeChips(page);
    await page.setViewportSize({ width: 1280, height: 788 });
    await expect.poll(async () => (await card(cadets.id).boundingBox())!.width).toBeLessThanOrEqual(80);
    await expect(card(cadets.id).locator('.chip')).toHaveText([/^Firebend(ing)? 2$/]);
    await expect(card(tyLee.id).locator('.chip')).toHaveText(["Doesn't untap", 'Prowess']);
    await wholeChips(page);
  });
}

test('a land stripped of its abilities keeps its mana ability, drawn as pips', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  const frame = badgeFrame();
  const { agent } = frame.projection;
  const land: PermanentState = { ...agent.battlefield[3], id: 801, name: 'Dark Depths', power: null, toughness: null,
    base_power: null, base_toughness: null,
    types: { is_creature: false, is_land: true, is_spell: false, is_artifact: false, is_enchantment: false,
      is_planeswalker: false, is_battle: false } };
  agent.battlefield.push(land);
  land.abilities_lost = true;
  land.remaining_activated_abilities = [{ label: '{T}: Add {R}', granted: true, source: 'Magus of the Moon' }];
  const publish = await show(page, frame);
  const card = page.locator(`button.field[data-object-id="${land.id}"]`);
  await expect(card).toHaveAccessibleName(/Lost base abilities.*\{T\}: Add \{R\} · Magus of the Moon/);
  await card.focus();
  const abilities = page.getByTestId('card-preview').locator('.keywords');
  await expect(abilities).toContainText('Lost base abilities');
  await expect(abilities).toContainText('Magus of the Moon');
  await expect(abilities.locator('.pip-img[src="/mana/R.svg"]')).toHaveCount(1);
  await expect(abilities.locator('.pip.tap')).toHaveCount(1);
  expect(await abilities.innerText()).toContain('Add');
  const chip = card.locator('.chip.granted');
  await expect(chip).toHaveText(/\{T\}\s*: Add \{R\}/);
  await expect(chip.locator('.pip-img[src="/mana/R.svg"]')).toHaveCount(1);
  await wholeChips(page);
  await page.screenshot({ path: testInfo.outputPath('stripped-land.png') });

  delete land.remaining_activated_abilities;
  publish();
  await expect(card).toHaveAccessibleName(/No abilities/);
  await expect(card.locator('.chip.granted')).toHaveCount(0);
});

test('recorded Watch badges leave the policy percentage visible', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  const frame = badgeFrame();
  const mai = frame.projection.agent.battlefield[1];
  frame.offers = [{ ...frame.offers[0], verb: 'activate', action_type: 'PRIORITY_ACTIVATE_ABILITY',
    label: 'Activate Mai', focus: [mai.id] }];
  const choice = { key: 'mai', kind: 'choice', turn: 9, phase: 'PRECOMBAT_MAIN', step: 'PRECOMBAT_MAIN_STEP',
    actor: 0, automatic: false, can_reveal: false, revision: frame.revision };
  await page.route('**/api/traces/badges/recording', route => route.fulfill({ json: {
    id: 'badges', positions: [choice], total: 1, next_offset: null, revision: frame.revision, status: 'completed',
    can_produce: false, winner: null, players: [], source_kind: null, watch: true,
  } }));
  await page.route('**/api/traces/badges/positions/**', route => route.fulfill({ json: {
    ...choice, observation: frame.projection, decision: { frame, viewer: 0, offer_id: frame.offers[0].id },
    outputs: { probabilities: [1], search_scores: [] }, viewer: 0, revealed: false, description: 'Activate Mai',
    history: [], history_labels: [], history_before: null, cursor: 0, transition_start: 0, consequences_recorded: true,
  } }));
  await page.goto('/replay?trace=badges&position=mai');
  await page.evaluate(() => document.fonts.ready);
  const card = page.locator(`button.field[data-object-id="${mai.id}"]`);
  await expect(card.getByTestId('card-policy')).toContainText('100%');
  await expect(card.locator('.chip.ability')).toHaveText('Prowess');
  const policy = (await card.getByTestId('card-policy').boundingBox())!;
  const chips = (await card.locator('.chips').boundingBox())!;
  expect(chips.y + chips.height).toBeLessThan(policy.y);
  await wholeChips(page);
});

test('a Curse enchanting the opponent and a can\'t-attack-alone creature read on the board', async ({ page }, testInfo) => {
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  const frame = badgeFrame();
  const { agent, opponent } = frame.projection;
  const base = agent.battlefield[3];
  agent.battlefield.push(
    { ...base, id: 801, name: "Sinner's Judgment", attached_to: opponent.id, power: null, toughness: null,
      base_power: null, base_toughness: null, counters: { judgment: 1 },
      types: { is_creature: false, is_land: false, is_spell: false, is_artifact: false, is_enchantment: true,
        is_planeswalker: false, is_battle: false } },
    { ...base, id: 802, name: 'Militia Rallier', power: 3, toughness: 3, base_power: 3, base_toughness: 3,
      restrictions: [{ kind: 'cant_attack_alone' }] },
  );
  await show(page, frame);
  const card = (id: number) => page.locator(`button.field[data-object-id="${id}"]`);
  const mark = card(801).getByTestId('enchanting-mark');
  await expect(mark.getByText('←', { exact: true })).toBeVisible();
  await expect(mark).toHaveAttribute('title', /^enchanting /);
  await expect(card(801)).toHaveAccessibleName(/enchanting/);
  // The mark fits inside its card, whole.
  const fits = await mark.evaluate(el => {
    const art = el.closest('button.field')!.getBoundingClientRect();
    const rect = el.getBoundingClientRect();
    return el.scrollWidth <= el.clientWidth && rect.left >= art.left && rect.right <= art.right && rect.top >= art.top && rect.bottom <= art.bottom;
  });
  expect(fits).toBe(true);
  // The Curse sits on the opponent's side, not among its controller's cards.
  const curse = (await card(801).boundingBox())!;
  const yours = (await card(704).boundingBox())!;
  expect(curse.y + curse.height).toBeLessThan(yours.y);
  await expect(card(802).locator('.chip')).toContainText(["Can't attack alone"]);
  await wholeChips(page);
  await page.screenshot({ path: testInfo.outputPath('enchanting.png') });
});

test("Painter's Servant paints the battlefield until it dies", async ({ page }) => {
  test.setTimeout(60_000);
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.routeWebSocket('**/ws/play', socket => {
    const server = socket.connectToServer();
    socket.onMessage(raw => {
      const message = JSON.parse(String(raw));
      server.send(message.type === 'new_game'
        ? JSON.stringify({ ...message, config: { ...message.config, seed: '0' } })
        : raw);
    });
  });
  await page.goto(SETUP);
  await expect(page.getByTestId('connection-badge')).toHaveText('connected');
  await page.getByText('Import decklist files', { exact: true }).click();
  await page.getByLabel('Use imported decks for the next game').check();
  for (const [side, deck] of [
    ['Your', "12 Mountain\n4 Painter's Servant\n4 Raging Goblin\n4 Lightning Bolt"],
    ['Opponent', '20 Plains'],
  ]) {
    await page.getByLabel(`${side} deck file`, { exact: true }).setInputFiles({
      name: `${side.toLowerCase()}.txt`, mimeType: 'text/plain', buffer: Buffer.from(deck),
    });
  }
  await page.getByRole('button', { name: 'Check decklists', exact: true }).click();
  await expect(page.getByText(/Ready — development-v1/)).toBeVisible();
  await page.getByTestId('opponent-select').selectOption('passive');
  await page.getByRole('button', { name: 'Start game', exact: true }).first().click();

  const offer = (text: string | RegExp) => page.getByTestId('action-option').filter({ hasText: text }).first();
  const field = (name: string) => page.locator(`button.field[data-card-name="${name}"]`);
  const primary = page.getByTestId('primary-action');
  const stack = (name: string) => page.getByTestId('stack-entry').filter({ hasText: name });
  const mountain = field('Mountain').first();
  const goblin = field('Raging Goblin');
  const servant = field("Painter's Servant");
  const colorChip = (card: typeof mountain) => card.locator('.chip[title^="Colors:"]');
  const inspect = page.getByTestId('card-preview');

  async function resolve(name: string) {
    await expect(stack(name)).toBeVisible();
    await expect(primary).toContainText('Pass priority');
    await primary.click();
  }

  await offer('Keep hand').click();
  await offer('Play Mountain').click();
  await offer('Cast Raging Goblin').click();
  await expect(goblin).toBeVisible();
  await expect(colorChip(field('Mountain'))).toHaveCount(0);
  await expect(colorChip(goblin)).toHaveCount(0);

  const game = page.getByTestId('game');
  const board = page.locator('main');
  async function playMountainOn(turn: number) {
    for (let decision = 0; decision < 12; decision++) {
      await expect(game).toHaveAttribute('data-live', 'true');
      if (await game.getAttribute('data-turn') === String(turn)) break;
      const revision = await board.getAttribute('data-frame-revision');
      await primary.click({ timeout: 5_000 });
      await expect(board).not.toHaveAttribute('data-frame-revision', revision!);
    }
    await expect(game).toHaveAttribute('data-turn', String(turn));
    await offer('Play Mountain').click({ timeout: 5_000 });
    await expect(offer('Play Mountain')).toHaveCount(0);
  }
  await playMountainOn(3);
  await offer("Cast Painter's Servant").click();
  await offer(/\bBlue\b/).click({ timeout: 5_000 });
  await expect(game).toHaveAttribute('data-live', 'true');

  for (const [card, label, colors] of [
    [mountain, 'Blue', 'Blue'],
    [goblin, 'Blue/Red', 'Blue, Red'],
    [servant, 'Blue', 'Blue'],
  ] as const) {
    await expect(colorChip(card)).toHaveText(label);
    await expect(card).toHaveAccessibleName(new RegExp(`Colors: ${colors}`));
    await card.hover();
    await expect(inspect).toContainText(`Colors: ${colors}`);
  }
  await expect(inspect).toContainText('chosen color Blue');
  await wholeChips(page);

  const boltInHand = page.locator('.ribbon-card button[data-card-name="Lightning Bolt"]').first();
  await boltInHand.hover();
  await expect(inspect).toContainText('Colors: Blue, Red');

  // Leave red mana and another Bolt available so the response window stays open.
  await playMountainOn(5);
  await offer('Cast Lightning Bolt').click();
  await offer("Target Painter's Servant").click();
  const boltOnStack = stack('Lightning Bolt');
  await expect(boltOnStack.getByTestId('stack-targets')).toContainText("Painter's Servant");
  await expect(boltOnStack.getByTestId('stack-provenance')).toHaveText('colors Blue/Red');
  await resolve('Lightning Bolt');
  await expect(servant).toHaveCount(0);
  await expect(colorChip(field('Mountain'))).toHaveCount(0);
  await expect(colorChip(goblin)).toHaveCount(0);
});
