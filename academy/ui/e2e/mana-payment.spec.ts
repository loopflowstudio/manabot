import { expect, test, type Locator, type Page } from '@playwright/test';
import type { Command, ExperienceFrame } from '../src/lib/types';

/** Setup with the matchup named, so first-visit defaults do not choose one. */
const SETUP = '/?hero=ur_lessons&villain=gw_allies';

// Payment on the board: the automatic payer's plan is drawn on the lands it
// would tap, the primary button reads it, and tapping a land yourself is the
// authority's own offer. Previewing never sends a Command.

declare global {
  interface Window { __mana: { frame: ExperienceFrame | null; commands: Command[]; previews: number } }
}
async function track(page: Page): Promise<void> {
  await page.addInitScript(() => {
    localStorage.setItem('academy.auto-tap', 'off');
    window.__mana = { frame: null, commands: [], previews: 0 };
    const Native = window.WebSocket;
    class PaymentSocket extends Native {
      constructor(url: string | URL, protocols?: string | string[]) {
        super(url, protocols);
        this.addEventListener('message', event => {
          const payload = JSON.parse(String(event.data));
          const frame = payload.recovery?.frame ?? payload.update?.frame;
          if (frame) window.__mana.frame = frame;
        });
      }
      send(data: string | ArrayBufferLike | Blob | ArrayBufferView): void {
        if (typeof data === 'string') {
          const message = JSON.parse(data);
          if (message.type === 'new_game') {
            message.config = { ...message.config, payment_fixture: true };
            data = JSON.stringify(message);
          }
          if (message.type === 'command') window.__mana.commands.push(message.command);
        }
        super.send(data);
      }
    }
    window.WebSocket = PaymentSocket;
  });
}
const frame = (page: Page): Promise<ExperienceFrame> => page.evaluate(() => window.__mana.frame!);
const commands = (page: Page): Promise<number> => page.evaluate(() => window.__mana.commands.length);
const planned = (page: Page): Locator => page.locator('.board [data-testid=board-card][data-payment-source]');
const boardCard = (page: Page, id: string): Locator => page.locator(`.board [data-testid=board-card][data-object-id="${id}"]`);
const rail = (page: Page, text: string | RegExp): Locator => page.getByTestId('action-option').filter({ hasText: text });

async function waitForRevision(page: Page, before: number): Promise<void> {
  await expect.poll(async () => (await frame(page)).revision, { timeout: 20_000 }).toBeGreaterThan(before);
  await expect(page.getByTestId('game')).toHaveAttribute('data-live', 'true');
}
async function clickCard(card: Locator): Promise<void> {
  // A copy under another in its pile shows only its right edge.
  const box = (await card.boundingBox())!;
  await card.click({ position: { x: box.width - 6, y: box.height / 2 } });
}

for (const [width, height] of [[1280, 800], [1440, 900]]) {
  test(`pay through the plan drawn on the lands at ${width}`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width, height });
    await track(page);
    await page.goto(SETUP);
    await expect(page.getByTestId('connection-badge')).toHaveText('connected');
    await page.getByRole('button', { name: 'Start game', exact: true }).click();
    await expect(page.getByTestId('game')).toHaveAttribute('data-live', 'true');

    // A pile's top copy names it with its count; the copies beneath show no name of their own.
    const pile = page.locator('.board .pile').filter({ has: page.getByTestId('pile-count-badge') }).first();
    await expect(pile.locator('.title:visible')).toHaveCount(1);
    await expect(pile.locator('.title:visible')).toContainText('×');

    // Restricted floating mana says what it is beside its pips.
    let before = (await frame(page)).revision;
    await rail(page, 'White Lotus Hideout').first().click();
    await waitForRevision(page, before);
    before = (await frame(page)).revision;
    await rail(page, /Add \{U\} .*Lesson/).first().click();
    await waitForRevision(page, before);
    const pool = page.locator('[data-plate-side=you]');
    await expect(pool.getByTestId('mana-pool')).toContainText('Floating');
    await expect(pool.getByTestId('mana-pool-class')).toContainText('Lesson');

    // Pointing at the spell shows its plan on the lands and sends nothing.
    const sent = await commands(page);
    const strike = page.locator('.hand [data-testid=board-card][data-card-name="Lightning Strike"]');
    await strike.hover();
    await expect(planned(page)).toHaveCount(2);
    await expect(planned(page).first()).toHaveAttribute('aria-label', /would tap for \{[WUBRGC]\}/);
    expect(await commands(page)).toBe(sent);

    // Cast it on the card, target the opponent on their plate, then pay.
    before = (await frame(page)).revision;
    await strike.click();
    await waitForRevision(page, before);
    await expect(page.getByTestId('game')).toHaveAttribute('data-action-space', 'CHOOSE_TARGET');
    before = (await frame(page)).revision;
    await page.locator('[data-plate-side=opponent] [data-testid=player-target]').click();
    await waitForRevision(page, before);
    await expect(page.getByTestId('game')).toHaveAttribute('data-action-space', 'PAY_OR_NOT');
    const primary = page.getByTestId('primary-action');
    const prompt = page.getByTestId('decision-prompt');
    await expect(prompt).toContainText('{1}{R} left · {U} floating');
    await expect(primary).toHaveText(/^Auto pay \{1\}\{R\}/);
    await expect(primary).toHaveAccessibleName(/\{1\}\{R\} · \S+/);
    await expect(planned(page)).toHaveCount(2);
    await expect(page.getByTestId('decision-hint')).toContainText('Space pays automatically, or click lands');
    await expect(page.getByTestId('action-option')).toHaveCount((await frame(page)).offers.length);
    for (const colorScheme of ['dark', 'light'] as const) {
      await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
      await expect(planned(page).first()).toBeInViewport();
      await expect(primary).toBeInViewport({ ratio: 1 });
      await page.screenshot({ path: testInfo.outputPath(`payment-${width}-${colorScheme}.png`) });
    }

    // A reload finds the same pending payment and asks for its plan again.
    const paymentHash = (await frame(page)).frame_hash;
    const plannedIds = await planned(page).evaluateAll(cards => cards.map(card => card.getAttribute('data-object-id')).sort());
    await page.reload();
    await expect.poll(async () => (await frame(page))?.frame_hash).toBe(paymentHash);
    await expect(planned(page)).toHaveCount(2);
    expect(await planned(page).evaluateAll(cards => cards.map(card => card.getAttribute('data-object-id')).sort())).toEqual(plannedIds);

    // Pointing at an alias copy in a pile of identical lands previews tapping
    // the canonical copy the engine will tap; clicking the alias sends that
    // canonical offer and taps the canonical copy.
    const mountainOffer = (await frame(page)).offers.find(offer => offer.label === 'Tap Mountain for {R}')!;
    const canonicalMountainId = String(mountainOffer.subjects![0].object.display_id);
    const { ownId, x, y } = await page.evaluate(() => {
      const land = [...document.querySelectorAll<HTMLElement>('.you .row.support [data-testid=board-card].legal:not([data-payment-source])')]
        .find(card => card.dataset.cardName === 'Mountain')!;
      const box = land.getBoundingClientRect();
      return { ownId: land.dataset.objectId!, x: box.left + 6, y: box.top + box.height / 2 };
    });
    expect(mountainOffer.aliases?.some(alias => alias.kind === 'object' && String(alias.id.entity) === ownId)).toBe(true);
    await page.mouse.move(x, y);
    await expect(page.locator(`[data-object-id="${canonicalMountainId}"][data-payment-source="1"]`)).toHaveCount(1);
    await expect(primary).toHaveText(/^Auto pay \{1\}\{R\}\s*Space$/);
    before = (await frame(page)).revision;
    await clickCard(boardCard(page, ownId));
    await waitForRevision(page, before);
    expect((await page.evaluate(() => window.__mana.commands.at(-1)!)).offer_id).toBe(mountainOffer.id);
    await page.mouse.move(2, 2);
    await expect(boardCard(page, canonicalMountainId)).toHaveAttribute('aria-label', /tapped/i);

    // The tap floats red rather than spending it. Lesson mana cannot pay
    // Lightning Strike, so the automatic plan still needs another source.
    const after = await frame(page);
    expect(after.action_space).toBe('PAY_OR_NOT');
    expect(after.projection.decision_context?.mana_cost).toBe('{1}{R}');
    expect(after.projection.decision_context?.paid ?? []).toHaveLength(0);
    await expect(prompt).toContainText('{1} left · {U}{R} floating');
    await expect(primary).toHaveAccessibleName(/: \{1\} · \S+$/);
    await expect(planned(page)).toHaveCount(1);
    const remaining = await planned(page).evaluateAll(cards => cards.map(card => card.getAttribute('data-object-id')));
    before = after.revision;
    await page.keyboard.press('Space');
    await waitForRevision(page, before);
    for (const id of remaining) await expect(boardCard(page, id!)).toHaveAttribute('aria-label', /tapped/i);
    await expect(page.getByTestId('stack-entry').filter({ hasText: 'Lightning Strike' })).toHaveCount(1);
    await expect(planned(page)).toHaveCount(0);
  });
}

for (const [mode, deck] of [
  ['All', '16 Island'],
  ['Only when usable', '4 Island\n4 Consider'],
]) {
  test(`a human can float mana from the chosen land at priority with ${mode}`, async ({page}) => {
    await page.goto(SETUP);
    // A choice made before the page hydrates never reaches the app.
    await expect(page.getByTestId('connection-badge')).toHaveText('connected');
    const taps = page.getByRole('combobox', {name: 'Mana floats'});
    await expect(taps.locator('option:checked')).toHaveText('Off');
    await taps.selectOption({label: mode});
    const payment = page.getByRole('combobox', {name: 'Mana payment'});
    await expect(payment.locator('option:checked')).toHaveText('Manual');
    await payment.selectOption('auto');
    await page.getByText('Import decklist files', {exact: true}).click();
    await page.getByLabel('Use imported decks for the next game').check();
    await page.getByLabel('Your deck source', {exact: true}).fill(deck);
    await page.getByLabel('Opponent deck source', {exact: true}).fill('16 Mountain');
    await page.getByRole('button', {name: 'Start game', exact: true}).click();
    await page.getByTestId('action-option').filter({ hasText: 'Keep hand' }).click();
    const actions = page.getByTestId('action-option');
    await actions.filter({hasText: 'Play Island'}).first().click();
    const tap = actions.filter({hasText: 'Tap Island for mana'});
    await expect(tap).toBeEnabled();
    await page.reload();
    await tap.click();
    await expect(tap).toHaveCount(0);
  });
}
