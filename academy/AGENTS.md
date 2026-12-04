# Academy agent guide

## Academy's shared decision surface

Academy makes the acting agent's viewer-safe observations and complete legal
action space understandable to a human. Navigation, grouping and labels may
clarify that shared contract; they must not hide strategic choices, silently
select actions, reveal unavailable information or introduce human-only game
semantics. Fix awkward decisions at the shared authority rather than disguising
them in the browser. Preserve Command binding, stale rejection, actual pending
decisions on reconnect, replay/fork identity and accessibility. Cancellation or
undo requires an explicit shared action and cannot erase committed costs or
revealed information. Keep priority-stop automation distinct from deliberate
human decisions. Live grouped decisions (combat declarations on the board,
Scry, Surveil, and OrderLibrary in `ArrangePanel`, and `PartitionPiles` in the
two-pile partition panel) are drafted whole and committed in one `decision_group_command`
compiled to sequential native `Action`s with no engine action-space change:
fold raw single-step offers under a collapsed disclosure while drafting (not
beside the draft), and keep them listed in Replay and Study where recorded
policy probabilities attach. Play's retained `hero_*`/`villain_*` setup fields name
human/opponent roles; `GameConfig.human_seat` orders them at the native
boundary. Record and project actual native seats; Watch keeps its two-seat
acting-view contract. A game is named by its id and nothing else identifies a
player or grants access: `/?game=<id>` resumes it, the server rebuilds one that
left memory from its stored record, and a launch starts one game however often
its address is opened. `localStorage['academy.game']` holds only the unfinished
game `/` returns to; each tab keeps its Command in flight and last frame in
`sessionStorage['academy.tab.<game>']`, so two tabs never overwrite each
other's submission. First-visit setup defaults never replace a matchup the
address or the game just played chose.
Game-file imports send original JSON source spans: JS numeric re-encoding can
round u64 identities and invalidate digests. Watch history is the selected
acting viewer's recorded track strictly before that decision's
`presentation_cursor`; spectator reveal never supplies history labels. Event
emphasis stays separate from choice focus and lane navigation; show transient
board deltas (damage, life changes, touched outlines) only on the stop and turn
they happen, clearing them at now and across turns. Frame policy comparisons
neutrally. Default trained policies to `PolicyDescriptor.recommended` before the
first eligible one. Reserve preview space so hover never shifts layout, render
braced mana/tap symbols (`{W}`–`{G}`, `{T}`, `{Q}`) through `ManaText`/`Pips`
rather than raw text, and fit primary views into one 1280×800 screen with
floating board overlays closed by default. Show each offer once in a panel,
never as a list row and a button together. Ring, lift or outline a card only
for a live offer on it. Hold the next choices until the walk has caught up to
the position they belong to. Draw hidden cards as card backs deep enough to
read as cards. In Play your hand stays out and no strip, chart or tray covers
it.

## Frontend checks

- Finish frontend generation/check/build commands before starting Playwright's
  Vite dev servers. Running `svelte-kit sync` or a build during browser proofs
  can reload active pages and destroy in-page revision probes; use isolated
  ports and stable generated files for concurrent headless runs.
- Each Academy e2e spec belongs to one Playwright config
  (`academy/ui/playwright.*.config.ts` `testMatch`) with its own fixture
  server; under another config it fails for want of fixtures. Run a spec with
  its config: release after `npm run build`, launch and policy after
  `ACADEMY_STATIC_BUILD=1 npm run build`. A failed launch run leaves a taken
  run name in `test-results/launch/`; delete it before rerunning.
