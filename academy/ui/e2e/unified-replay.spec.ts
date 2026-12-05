import { expect, test } from '@playwright/test';

// Live production and archived terminal playback share the replay controls.
test('live Watch resumes the same timeline after reloading an earlier choice', async ({ page }) => {
  test.setTimeout(180_000);
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  await page.setViewportSize({width: 1280, height: 800});
  await page.emulateMedia({reducedMotion: 'reduce', colorScheme: 'light'});
  await page.goto('/?watch=1');
  await page.getByRole('combobox', {name: 'Deal mode', exact: true}).selectOption('repeat');
  await page.getByLabel('Seed', {exact: true}).fill('0');
  await page.getByRole('combobox', {name: 'Seat 2 bot', exact: true}).selectOption('random');
  await page.getByRole('button', {name: 'Start watching', exact: true}).click();
  await page.getByRole('button', {name: 'Continue', exact: true}).click();
  await expect(page.getByTestId('position-counter')).toHaveText('Position 1 / 3');
  await expect(page.getByRole('checkbox', {name: 'Show both hands'})).toBeChecked();
  const id = new URL(page.url()).searchParams.get('trace')!;
  expect(id).toBeTruthy();

  // Earlier reads cannot produce.
  const produced: string[] = [];
  page.on('request', request => { if (request.method() === 'POST' && request.url().endsWith('/step')) produced.push(request.url()); });
  const recordedKey = new URL(page.url()).searchParams.get('position');
  await expect(page.getByTestId('action-option').first()).toBeDisabled();
  await page.reload();
  await expect(page.getByTestId('position-counter')).toHaveText('Position 1 / 3');
  expect(new URL(page.url()).searchParams.get('position')).toBe(recordedKey);
  expect(produced).toHaveLength(0);
  expect(errors).toEqual([]);
});

test('verified evaluation import reads the same timeline without producing a policy decision', async ({page}, testInfo) => {
  const errors: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  test.setTimeout(180_000);
  // Terminal playback needs a completed recording, not a randomly sized
  // native game produced through hundreds of browser requests. The fixture
  // plays and replay-verifies one evaluation game through the vector runner:
  // a few seconds on an idle laptop, but it stretches under suite load, so
  // the request waits for that work rather than the 20 s action timeout.
  const sourceResponse = await page.request.get('/api/__fixtures/recorded-evaluation', {timeout: 60_000});
  expect(sourceResponse.ok()).toBe(true);
  const source = await sourceResponse.text();
  const steps: string[] = [];
  page.on('request', request => { if (request.url().endsWith('/step')) steps.push(request.url()); });
  await page.goto('/games');
  await page.getByText('Open a recorded game file', {exact: true}).click();
  await page.getByLabel('Open a game file').setInputFiles({name: 'evaluation.json', mimeType: 'application/json', buffer: Buffer.from(source)});
  await expect(page.getByTestId('game-board')).toBeVisible({timeout: 60_000});
  await expect(page.getByTestId('recording-heading')).toHaveText('Evaluation game');
  const slider = page.getByRole('slider', {name: 'Replay position'});
  const last = Number(await slider.getAttribute('max'));
  await slider.fill(String(last - 2));
  await expect(page.getByTestId('game-result-dialog')).toHaveCount(0);
  await page.getByRole('button', {name: 'Next', exact: true}).click();
  await expect(page.getByTestId('game-result-dialog')).toBeVisible();
  await expect(page.getByTestId('replay-perspective')).toContainText('Both hands · spectator view');
  // The move list and the strip name the recording's moves and jump to them.
  const moves = page.getByTestId('game-log').locator('button[data-move]');
  expect(await moves.count()).toBeGreaterThan(1);
  // One line: folded by default, the transport's ticked scrubber is the slider; opening Decisions shows the strip under the board.
  await expect(page.getByTestId('decision-strip')).toHaveCount(0);
  await expect(page.getByTestId('replay-transport').getByRole('slider')).toHaveValue(String(last - 1));
  await page.getByTestId('strip-toggle').click();
  await expect(page.getByTestId('decision-strip')).toHaveAttribute('data-open', 'true');
  await expect(slider).toHaveCount(1);
  await expect(page.getByTestId('decision-strip').getByRole('slider')).toHaveCount(1);
  await expect(page.getByTestId('replay-transport').getByRole('slider')).toHaveCount(0);
  await page.getByTestId('strip-toggle').click();
  await expect(page.getByTestId('replay-transport').getByRole('slider')).toHaveValue(String(last - 1));
  await expect(slider).toHaveCount(1);
  // Every position says what it is; the end says who won.
  await expect(page.getByTestId('action-panel')).toContainText('Game over ·');
  const end = page.url();
  await slider.fill('1');
  await expect(page.getByTestId('action-panel').locator('.whose')).toHaveText(/choice|After .* move|automatic pass/);
  await slider.fill(String(last - 2));
  await page.getByRole('button', {name: 'Next', exact: true}).click();
  await expect.poll(() => page.url()).toBe(end);
  const perspective = page.getByRole('combobox', {name: 'Perspective'});
  const before = await perspective.inputValue();
  await perspective.selectOption(before === '1' ? '0' : '1');
  const chosen = await perspective.inputValue();
  await page.reload();
  await expect(perspective).toHaveValue(chosen);
  await expect(slider).toHaveValue(String(last - 1));
  await page.getByRole('button', {name: 'Next', exact: true}).focus();
  await page.keyboard.press('Enter');
  await expect(slider).toHaveValue(String(last));
  await expect(page.getByRole('button', {name: 'Next', exact: true})).toBeDisabled();
  await page.reload();
  await expect(slider).toHaveValue(String(last));
  expect(steps).toHaveLength(0);

  for (const viewport of [{width: 1280, height: 800}, {width: 1440, height: 900}]) {
    for (const colorScheme of ['light', 'dark'] as const) {
      await page.setViewportSize(viewport);
      await page.emulateMedia({colorScheme});
      await expect(page.getByTestId('game-result-dialog')).toBeInViewport({ratio: 1});
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
      await page.screenshot({path: testInfo.outputPath(`result-${viewport.width}-${colorScheme}.png`)});
    }
  }
  // Keys: Home, → and ←, Shift+→ to the next decision, End.
  await page.mouse.click(5, 300);
  await page.keyboard.press('Home');
  await expect(slider).toHaveValue('0');
  await page.keyboard.press('ArrowRight');
  await expect(slider).toHaveValue('1');
  await page.keyboard.press('ArrowLeft');
  await expect(slider).toHaveValue('0');
  // History lists moves up to the cursor, so jump back into it from the end.
  // A move opens the decision it answers; the line before it becomes current.
  await page.keyboard.press('End');
  await expect(slider).toHaveValue(String(last));
  await page.getByTestId('game-log').getByTestId('log-entry').locator('button[data-move]').nth(1).click();
  await expect(slider).not.toHaveValue(String(last));
  await expect(page.getByTestId('game-log').locator('button[aria-current="true"]')).toHaveCount(1);
  await page.keyboard.press('End');
  await expect(slider).toHaveValue(String(last));
  await page.keyboard.press('Home');
  await page.getByRole('combobox', {name: 'Speed', exact: true}).selectOption('16');
  await page.getByRole('button', {name: 'Play', exact: true}).click();
  await expect(page.getByRole('button', {name: 'Pause', exact: true})).toBeVisible();
  await page.getByRole('button', {name: 'Pause', exact: true}).click();
  expect(steps).toHaveLength(0);
  expect(errors).toEqual([]);
});
