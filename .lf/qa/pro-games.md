Read when the change touches the on-camera pro-game corpus (`manabot/pro_games`, `content/pro_games`) or the Arena logs it compiles for Academy.

# Pro-game corpus

The surface is the CLI `uv run python -m manabot.pro_games {look,admit,compile,validate,report}`
from the repository root. Keep its outputs under `.runs/pro-games/<name>/`.

- `validate` (about 2 s) and `compile --out .runs/pro-games/<name>/logs` (about
  3 s) cover all nine transcripts; pass game ids to narrow them.
- Before comparing a compress or refactor, keep the previous pass's
  `logs/` and `report.txt` and check with
  `diff -r <old>/logs <new>/logs` and `diff <old>/report.txt <new>/report.txt`.
  For a behavior-neutral change, both must be byte-identical.
- `admit <game_id>` with no file re-admits the committed transcript and
  refreshes `readable/` and `cards.json`. On an unchanged corpus,
  `git status` must stay clean.
- Break transcripts in a copy of the corpus (`cp -R content/pro_games
  .runs/pro-games/<name>/corpus`, then `--corpus` on that copy). Each of these
  must exit 1 with one line that names the game, the VOD second and the
  failure: deleting a play, misnaming a moved card, moving a play outside
  its VOD range or giving a mid-game look the wrong life. A first look's life
  sets the starting position, so changing it is not an error.
- An unknown game id exits 1 with `uncataloged game id(s): …` from every
  command.

## Watching in Academy

The Arena reader lives in the MTG-666 checkout
`../manabot.mtg-666-watch-mtg-arena`. That checkout has its own
`managym/_managym*.so` and `academy/ui/node_modules`, but no `.venv`. Copy
`.runs/pro-games/pass13/{run.py,browser.mjs,stops.json}` to a new
`.runs/pro-games/<name>/`, change the `pass13` paths, and run it with this
checkout's interpreter: `.venv/bin/python .runs/pro-games/<name>/run.py`.
`run.py` starts the API from the companion's directory, so its `managym`
is imported, and refuses imports of manabot, Torch, MLX and Etude. It
starts Vite on free ports, steps all 120 Worlds 2026 SF G4 positions in
headless Chromium at 1280×800, and stops both servers by process group. It
takes about 100 s.
