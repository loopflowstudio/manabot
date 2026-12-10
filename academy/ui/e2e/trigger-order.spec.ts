import { expect, test, type Page } from '@playwright/test';
import type { ExperienceFrame } from '../src/lib/types';
import { finishBoardNarration } from './presentation-readiness';

/** Setup with the matchup named, so first-visit defaults do not choose one. */
const SETUP = '/?hero=ur_lessons&villain=gw_allies';

declare global {
  interface Window { __triggerFrame: ExperienceFrame | null }
}

async function track(page: Page, fixture = 'trigger_order_fixture'): Promise<void> {
  await page.addInitScript(fixture => {
    window.__triggerFrame = null;
    const Native = window.WebSocket;
    class FixtureSocket extends Native {
      constructor(url: string | URL, protocols?: string | string[]) {
        super(url, protocols);
        this.addEventListener('message', event => {
          const payload = JSON.parse(String(event.data));
          const frame = payload.recovery?.frame ?? payload.update?.frame;
          if (frame) window.__triggerFrame = frame;
        });
      }
      send(data: string | ArrayBufferLike | Blob | ArrayBufferView): void {
        if (typeof data === 'string') {
          const message = JSON.parse(data);
          if (message.type === 'new_game') {
            message.config = { ...message.config, [fixture]: true };
            data = JSON.stringify(message);
          }
        }
        super.send(data);
      }
    }
    window.WebSocket = FixtureSocket;
  }, fixture);
}

async function choose(page: Page, label: string): Promise<void> {
  const frame = await page.evaluate(() => window.__triggerFrame!);
  const offer = frame.offers.find(offer => offer.label.includes(label));
  expect(offer, label).toBeDefined();
  const button = page.locator(`[data-testid="action-option"][data-offer-id="${offer!.id}"]`);
  await button.focus();
  await page.keyboard.press('Enter');
  await expect.poll(() => page.evaluate(() => window.__triggerFrame?.revision)).toBeGreaterThan(frame.revision);
  await finishBoardNarration(page);
}

for (const first of ['Callous Inspector', 'Bastion of Remembrance']) {
  test(`controller chooses ${first} first and recovers the actual order decision`, async ({ page }) => {
    await track(page);
    await page.goto(SETUP);
    await expect(page.getByTestId('connection-badge')).toHaveText('connected');
    await page.getByRole('button', { name: 'Start game', exact: true }).click();
    await expect(page.getByTestId('game')).toBeVisible();
    // Callous Inspector is the only permanent Deadly Dispute can sacrifice, so
    // native skipping commits it and the cast arrives at the order decision.
    await choose(page, 'Cast Deadly Dispute');
    await expect.poll(() => page.evaluate(() => window.__triggerFrame?.action_space)).toBe('ORDER_TRIGGERS');
    await expect(page.getByTestId('action-panel')).toContainText('Later placements resolve first');
    const orderButtons = page.getByTestId('action-option');
    await expect(orderButtons.filter({ hasText: 'Callous Inspector' })).toContainText('Deal 1 damage to you. Create 1 Clue token');
    await expect(orderButtons.filter({ hasText: 'Callous Inspector' })).not.toContainText('Menace');
    await expect(orderButtons.filter({ hasText: 'Bastion of Remembrance' })).toContainText('Each opponent loses 1 life and you gain 1 life');
    await expect(orderButtons.filter({ hasText: 'Bastion of Remembrance' })).not.toContainText('enters the battlefield');
    await expect(orderButtons.first()).toContainText('Put on stack next');
    const hash = await page.evaluate(() => window.__triggerFrame!.frame_hash);
    await page.reload();
    await expect.poll(() => page.evaluate(() => window.__triggerFrame?.frame_hash)).toBe(hash);
    await expect(page.getByTestId('action-option')).toHaveCount(2);
    await choose(page, first);
    for (let count = 0; count < 4; count++) {
      const frame = await page.evaluate(() => window.__triggerFrame!);
      if (!frame.offers.some(offer => offer.label === 'Pass priority')) break;
      await choose(page, 'Pass priority');
      const projection = await page.evaluate(() => window.__triggerFrame!.projection);
      if (projection.game_over || projection.agent.life === 0) break;
      // Both trigger resolutions precede the Dispute still on the stack.
      if (count === 1) break;
    }
    const projection = await page.evaluate(() => window.__triggerFrame!.projection);
    expect(projection.agent.life).toBe(first === 'Callous Inspector' ? 1 : 0);
  });
}

test('Warp shows its price, exile gate, and later normal recast', async ({ page }) => {
  await track(page, 'warp_fixture');
  await page.goto(SETUP);
  await page.getByRole('button', { name: 'Start game', exact: true }).click();
  await expect(page.getByTestId('game')).toHaveAttribute('data-live', 'true');
  const frame = () => page.evaluate(() => window.__triggerFrame!);
  async function skip(): Promise<void> {
    const before = await frame();
    if (before.offers.some(o => o.label === 'Pass priority')) {
      await choose(page, 'Pass priority');
    } else {
      const confirm = page.getByTestId('primary-action');
      await expect(confirm).toContainText('No attack');
      await confirm.click();
      await expect.poll(async () => (await frame()).revision).toBeGreaterThan(before.revision);
      await finishBoardNarration(page);
    }
  }
  const options = page.getByTestId('action-option');
  const casts = options.filter({ hasText: /Cast Bygone Colossus/i });
  for (let step = 0; step < 20 && !(await frame()).offers.some(o => /with warp/i.test(o.label)); step++) {
    await skip();
  }
  await expect(casts).toHaveCount(2);
  await expect(casts.filter({ hasText: /with warp/i })).toContainText('3');
  const warp = (await frame()).offers.find(o => /with warp/i.test(o.label))!;
  await choose(page, warp.label);

  for (let step = 0; step < 20 && !(await frame()).projection.agent.exile.some(c => c.name === 'Bygone Colossus'); step++) {
    await skip();
  }
  const exiled = (await frame()).projection.agent.exile.find(c => c.name === 'Bygone Colossus');
  const exileTurn = (await frame()).projection.turn.turn_number;
  expect(exiled?.cast_permission?.after_turn).toBe(exileTurn);
  await page.getByRole('button', { name: /Exile: 1. Show cards/i }).click();
  const exile = page.getByRole('dialog', { name: 'Your exile' });
  await exile.getByRole('button', { name: 'Bygone Colossus' }).hover();
  await expect(page.getByTestId('inspect-card').filter({ visible: true })).toContainText(
    `only after turn ${exileTurn}`,
  );
  await exile.getByRole('button', { name: 'Close' }).click();
  await expect(casts).toHaveCount(0);

  for (let step = 0; step < 20 && !(await frame()).offers.some(o => /Cast Bygone Colossus/i.test(o.label)); step++) {
    await skip();
  }
  await expect(casts).toHaveCount(1);
  await expect(casts.first()).not.toContainText(/with warp/i);
  await choose(page, 'Cast Bygone Colossus');
  await expect(page.getByRole('group', { name: 'Your creatures' })
    .getByRole('button', { name: /^Bygone Colossus 9\/9/ })).toBeVisible();
});
