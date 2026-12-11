<script lang="ts">
  import {recordedGames} from '$lib/game-file';

  type GameSource = {games: string[]} | {log: string; cards?: File};

  let {onOpen, disabled = false}: {onOpen:(id:string) => void; disabled?:boolean} = $props();
  let source = $state.raw<GameSource | null>(null);
  let files = $state<FileList>();
  let cardTable: File | undefined;
  let choices = $state<string[]>([]);
  let selected = $state(0);
  let busy = $state(false);
  let error = $state('');

  // A file picked before hydration is already in the native input's FileList.
  $effect(() => {
    if (files) void importGames(Array.from(files));
  });

  async function submit(game: GameSource, index?: number): Promise<void> {
    const arenaLog = 'log' in game;
    // Send native game records as original source spans to preserve u64 identities.
    const body = arenaLog
      ? JSON.stringify({log: game.log, cards: await (game.cards ?? cardTable)?.text(), game: index})
      : game.games[index ?? 0];
    const response = await fetch(arenaLog ? '/api/watch/import/arena-log' : '/api/watch/import', {
      method: 'POST', headers: {'content-type': 'application/json'}, body,
    });
    const result = await response.json();
    if (!response.ok) {
      const detail = result.detail;
      throw new Error(typeof detail === 'string'
        ? arenaLog ? detail : detail.replaceAll('_', ' ')
        : detail?.message ?? 'Game could not be imported.');
    }
    if (arenaLog && 'games' in result) {
      choices = result.games.map(([first, second]: [string, string], i: number) =>
        `Game ${i + 1} · ${first} vs ${second}`);
    } else {
      onOpen(result.id);
    }
  }

  async function readFile(file: File): Promise<string> {
    if (!file.name.toLowerCase().endsWith('.gz')) return file.text();
    return new Response(file.stream().pipeThrough(new DecompressionStream('gzip'))).text();
  }

  async function readSource(files: File[]): Promise<GameSource | null> {
    if (!files.length) return null;
    const log = files.find(file => /\.log(?:\.gz)?$/i.test(file.name));
    const cards = files.find(file => file.name.toLowerCase() === 'cards.json');
    if (log && files.length === (cards ? 2 : 1)) return {log: await readFile(log), cards};
    if (files.length !== 1) throw new Error('Choose one game file. For an MTG Arena log, you can also select cards.json.');
    if (cards) throw new Error('cards.json is an Arena card table. Choose the MTG Arena log, then add cards.json with it.');
    const [file] = files;
    const text = await readFile(file);
    try { return {games: recordedGames(text)}; }
    catch { throw new Error(`${file.name} is not a game file. Choose a JSON or JSON Lines recording, or an MTG Arena .log or .log.gz file.`); }
  }

  async function importGames(files?: File[]): Promise<void> {
    busy = true;
    error = '';
    try {
      if (files) {
        source = null;
        cardTable = undefined;
        choices = [];
        selected = 0;
        source = await readSource(files);
        if (!source || 'log' in source) return;
        if (source.games.length > 1) {
          choices = source.games.map((_, index) => `Game ${index + 1}`);
          return;
        }
      }
      if (source) await submit(source, choices.length ? selected : undefined);
    } catch (reason) {
      error = reason instanceof Error ? reason.message : String(reason);
    } finally {
      busy = false;
    }
  }
</script>
<details class="my-4 rounded border border-line bg-panel p-3">
  <summary class="cursor-pointer">Open a recorded game file</summary>
  <fieldset disabled={disabled || busy} class="mt-3 space-y-2">
    <legend class="sr-only">Import a recording</legend>
    <label for="game-file">Open a game file</label>
    <input id="game-file" aria-describedby="game-file-caption" type="file" accept=".json,.jsonl,.log,.gz" multiple bind:files />
    <p id="game-file-caption" class="type-caption">An exported training game, evaluation trace, or MTG Arena log. You can select cards.json with the log or choose it separately.</p>
    {#if source && 'log' in source && !source.cards}
      <label for="arena-card-table">Arena card table (optional)</label>
      <input id="arena-card-table" type="file" accept=".json" onchange={event => { cardTable = event.currentTarget.files?.[0]; }} />
    {/if}
    {#if choices.length > 1}
      <label>Recorded game <select bind:value={selected}>{#each choices as label, index}<option value={index}>{label}</option>{/each}</select></label>
      <button class="btn btn-secondary" onclick={() => void importGames()}>Open selected game</button>
    {:else if source && 'log' in source}
      <button class="btn btn-secondary" onclick={() => void importGames()}>Open Arena log</button>
    {/if}
  </fieldset>
  {#if error}<p role="alert">{error}</p>{/if}
</details>
