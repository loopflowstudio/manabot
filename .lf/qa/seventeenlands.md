Read when the change touches the 17Lands corpus (`manabot/seventeenlands`, `content/seventeenlands`, `experiments/data/17lands_pro_games`).

- Fresh-machine fetch without touching the shared cache: move the local corpus
  aside under `.runs/`, then
  `MANABOT_DATA_CACHE=$PWD/.runs/<dir>/empty-cache doppler run -p manabot -c prd -- uv run --extra artifacts python -m manabot.data fetch experiments/data/17lands_pro_games`
  (42 files, about 25 s) and `diff -r` against the moved copy.
- Cache-only re-gather: `uv run python -m manabot.seventeenlands gather --out .runs/<dir>/out`
  reads `.runs/seventeenlands/cache` first and makes no request when every
  response is cached. Cold it takes about 90 s (most of it scanning the
  Scryfall bulk file in `resolve_cards`), warm about 12 s. `diff -r` against
  `experiments/data/17lands_pro_games` must be empty; a change to the
  transcript or index needs a republish
  (`doppler run -p manabot -c prd -- uv run --extra artifacts python -m manabot.data publish experiments/data/17lands_pro_games`)
  and the manifest committed.
- Watch a corpus game: build the UI once (`npm --prefix academy/ui ci`,
  `ACADEMY_STATIC_BUILD=1 npm --prefix academy/ui run build`), then
  `ACADEMY_FRONTEND_BUILD=$PWD/academy/ui/build uv run managym replay <log.gz> --no-open --port <unused> --traces-dir .runs/<dir>`
  and open the `open` URL from the `ACADEMY_PLAY_READY` line. Without the
  build it exits with `site.missing`. Drive it with Playwright from
  `academy/ui/node_modules`: wait for `getByTestId('position-counter')`,
  focus the first `input[type=range]` and press ArrowRight/End. Card art
  loads lazily: wait about 3 s after a jump before screenshotting, or art
  looks missing.
- Live `check` takes about 3 s and needs no credentials.
