Read when the change touches the rules engine (`managym/src`, `managym/state`, `managym/cards`): rules, engine performance, Commands or the policy vocabulary.

- Engine changes that must not alter play (performance work in `managym/src`):
  build `main`'s release extension from a detached worktree with its own
  `CARGO_TARGET_DIR`, unzip the wheel's `.so` into that worktree's `managym/`,
  and play the same seeded random games on both engines by switching
  `PYTHONPATH` (print `managym.__file__` to confirm which loaded). Per game,
  hash `obs.toJSON()` at every decision and step `rng.randrange(len(
  obs.action_space.actions))`; equal digests mean equal offers, taps and
  events. Use the authored setups (`managym.authored_deck_keys` of
  `elemental-world-v2` and `ur-lessons-vs-gw-allies`; pack directory names are
  refused) plus the TLA pool corpus human builds
  (`experiments/data/mtg282/pools-v2/corpus.json`, fetched with `manabot.data
  fetch` when absent; `PlayerConfig(name, pool["human_build"])`), which bring waterbend, Treasure
  and any-color sources the curated benchmark decks lack; 2,400 games took
  about two minutes per engine. A few games end in `PyAgentError` on `main`
  too; the error must match, not be absent. `maturin build` without
  `--release` gives an extension with `debug_assert!` live, about 10x slower;
  unzip it to its own directory, never over `managym/`.
- Native Command QA: use an ordinary seeded game and its current semantic frame;
  submit one legal Command, then another command id with the old revision and
  an absent offer id with the current revision. Native rejection raises
  `managym.AgentError` (not only `ValueError`). Compare both `state_digest()`
  and `semantic_decision_frame_json()` before/after each rejection.
- Engine cost on large boards (`docs/development.md#stress-states`): build
  once with `cargo build --release --features benchmark --example bench_states
  --manifest-path managym/Cargo.toml`, then call
  `managym/target/release/examples/bench_states` directly (all 17 states ran
  in about 11 s on an M-series laptop). Forks carry the payment cache, so
  check that a layer's `work` (`calls`, `cache_hits`) still shows the search
  it claims to time rather than a hit warmed by preparation. Compare two commits by building the
  other one in a `/private/tmp` worktree with its own `CARGO_TARGET_DIR` and
  diffing each row's `work` field; the closing digest also moves whenever
  cards are added, so it is not a behavior check across a merge from main.
  `scripts/bench_states.py` uses the installed extension.
- Engine rules changes (zones, tokens, copies, SBAs): play many games through
  `managym.Env` with `PlayerConfig(name, {card: count}, world=managym.WORLD_SETUP)`
  decks built around the cards involved, and a scripted policy over
  `obs.action_space.actions`. Actions carry no `description`; match
  `action.focus` ids against `env.observation_for_player(env.current_agent_index())`
  card ids to pick a card. Read `observation_for_player(p).agent_cards`
  (`zone`, `is_token`) at every decision. A token in the graveyard during a
  mana ability's color choice is correct: SBAs wait for priority. Academy's
  game end is a "Game Over" dialog with "Rematch".
  Battlefield permanents are `agent_permanents`, with their own ids (the ones
  activation offers focus) and an integer `registry_key`; `Card` rows carry no
  name. For names and effect-set state (`creature types set to …`, P/T, type
  flags), read `capture_text_decision(env).text` from
  `manabot.semantic.text_observation`: its `P<n> (Name)` lines and `A<n> — …`
  offers are what an LLM policy sees, so pick actions by matching those lines.
  `skip_trivial` resolves a lone target itself, so the next offer list may
  already be priority. `GameStateEdit.create_token(key, player)` places
  catalog tokens (`token.clue`, `token.thopter_1_1_c_flying`).
- Policy vocabulary/admission changes (`record_vocabulary.rs`, token kinds,
  `manabot/policy/admission.py`): the consumer is training's catalog policy.
  Check that fresh program keys equal `catalog_tokens()` ∪ `runtime_tokens()`
  with decision memory enabled and disabled. Use `record_vocabulary()` for
  fact and shared-effect name keys and `decision_memory_names()` for memory
  keys. To trace a checkpoint's keys at its writer revision, run
  `uv run python scripts/pinned_pilot.py names --at <revision>`.
  Script a directed `managym.Env` game that reaches the runtime program,
  `encode_policy_batch(space, [obs])` each decision
  and pass it through `manabot.verify.record_coverage._embed` with a tiny
  catalog `ActorCritic`, as `coverage_sweep` does. Find decisions carrying a
  token by scanning encoded buffers for its u32 as adjacent 16-bit halves
  (hi, lo). For Koh's `HaveAbilitiesOf`: Swamps plus Koh against Forests plus
  Giant Spider, Koh cast once, always targeting with its ETB, the villain
  playing randomly, and one Pay-1-life activation per turn. The choice
  is a Modal decision only with two or more cards exiled with Koh (one is
  skipped as forced). 3 of 6 games reached it (8 decisions, about 7 minutes at load ~110).
  With a debug wheel (`uv run --extra play maturin build` without `--release`, about 6 min,
  unzipped to `.runs/<dir>/site`, `PYTHONPATH` pointing there) the
  `TokenWriter::into_rules_tokens` guard panics natively on any unregistered
  program token. From `.runs/<dir>`, run `uv run --project ../.. python -m
  manabot.verify.record_coverage --games 40 --seed 501` to stop at the first
  bad game (about 20 s in debug). From the checkout root, the current directory
  shadows `PYTHONPATH`, so the stale `managym/*.so` loads and the guard is
  silently absent. A sweep that catches `BaseException` per game and keeps
  going ran 200 world games (41k decisions, one decision per `prepare`) in
  about 28 min. MTG-501 found Text `"all"` (`CreatureTypes::All`, a departed
  changeling's LKI) in game 38 of seed 501; `RUST_BACKTRACE=1` names the
  emitter. To name a pair, blake3 every string literal under `managym/` and
  mask the first four little-endian bytes with `0x7fffffff`.
  For the negative, build a mutated release wheel with
  `-o /tmp/<dir>/wheels`, restore the source at once, unzip the wheel into
  `/tmp/<dir>/site` and run with `PYTHONPATH=/tmp/<dir>/site` (print
  `managym.__file__`); admission must then fail at the first such decision.
- "No behavior change" engine claims: `git worktree add --detach /tmp/<x>
  <before>`, build it with `uv run --extra play maturin build --release -i .venv/bin/python -m
  /tmp/<x>/managym/Cargo.toml` (about 4-5 min), drop its `.so` into
  `/tmp/<x>/managym/`, and run one seeded script against each tree
  (`sys.path.insert(0, root)` before `import managym`). Per decision, write a
  hash of both seats' `toJSON()` plus `env.state_digest()`; `cmp` the files.
  `state_digest()` folds in the content digest, so when card definitions
  serialize differently (a `CardPredicate` field change) every game differs
  from the first decision; hash `toJSON()` alone there and compare step counts.
  Use `random.Random(seed).randrange(env.action_count())` for actions.
  To reach the cards a branch edited, list their printed names from the
  `git diff -U0 main...HEAD -- managym/cards/src` hunks (enclosing
  `fn … -> CardDefinition`, first `name: "…".into()`), keep those in
  `content_pool("world")` (back faces and tokens drop out; `PlayerConfig`
  admits lazily, so a bad name only fails at `reset`), and build decks of
  5 of each basic plus 3 copies of 12 sampled cards. To compare what a viewer
  sees per card, step `env.step(0)` until `action_space_type` is `Priority`
  (edits refuse the opening), then `edit_game_state([GameStateEdit.
  move_to_battlefield(0, name)])` and dump `permanent_details_json(0)`;
  instants and sorceries refuse the move.
  `managym.authored_deck_keys(pack)` / `authored_deck_setup(pack, key)` give
  the authored decks. Remove the worktree afterwards. Include the TLA pool
  human builds too: in MTG-320, 138 authored and Azula games matched while 33
  of 120 pool games exposed a regression (Kyoshi Battle Fan's token attach).
  When only `state_digest()` differs, no Python call dumps the canonical
  state; name the decision by `semantic_decision_frame_json()` offer labels
  (divided amounts are kind 8 `Assign N to … (k remaining)` offers). A cold
  `from_replay_json` restore drops `recent_events`; compare the rest.
  When games diverge, replay one to the first differing decision on both
  engines and diff the parsed `toJSON()`; permanents' `attached_to`, `power`
  and the cast action's `focus` names locate the card.
  Catch `BaseException` per game: `PanicException` is not an `Exception`.
  To build the base quickly, `cp -c -R managym/target/release` (APFS clone)
  into the base worktree's `managym/target/` and run the checkout's
  `.venv/bin/maturin build --release` against the base `Cargo.toml`
  directly, so it does not race a concurrent `uv run` sync (about 3 min each
  under load 40). Paired release games run at about 0.15 s per game; 2,000
  per engine took about five minutes in parallel (MTG-685).
  The checkout's `managym/*.so` is often a debug build left by a review or
  compress step: `strings <so> | grep -c "assertion failed"` reads about 77
  for debug and 44 for release. Pairing it against a release base looks like
  a hang on layer-heavy boards (one seed took over two minutes against 0.1 s).
  Build a release wheel of the branch into `.runs/<dir>` for the pairing, and
  keep the debug games as `debug_assert!` coverage.
  To recheck a later compress or cleanup pass, reuse the previous QA's branch
  wheel and trails (`.runs/qa*/branch-site`, `branch-*.jsonl`) as the control
  once `git diff --stat <its build commit> HEAD -- managym/src managym/state
  managym/cards/src` shows only the new pass. Read the seeds from the first
  trail line, because the files are named by offset and the seeds start at
  20000. An incremental HEAD release build plus 1,000 games took about four
  minutes at load 150 (MTG-685). macOS has no `timeout`.
- Owner versus controller without a steal card:
  `GameStateEdit.move_to_battlefield(owner, name, controller=other)` places a
  stolen permanent, and `move_permanent(id, "graveyard")` then puts it in its
  owner's graveyard. Each named card must be in that owner's deck. Name
  offered targets by joining `action.focus` to both seats' permanents
  (`id` and `object_id`) and cards. `decision_context_json(viewer)["instruction"]`
  holds the trigger text Academy shows. MTG-685 QA cast
  Bite Down, Zombify and Macabre Waltz and killed Fiendish Panda with
  `set_damage`. That ran in about 1 s per engine.
  Python action types print as `ActionEnum.PriorityPlayLand` (no int
  constructor); compare `str(a.action_type)`. When a change deliberately alters
  the default action space, play a canonical policy on both engines. That policy
  drops the intended offers, draws `rng` only when two or more choices remain and
  hashes `(chooser, space kind, [(type, focus, ability_index)], turn, step)`.
  The remaining divergence is what the change did not mean to touch (MTG-385:
  324/328 matched, and the rest were the same intended correction).
- Decision memory is opt-in on raw engines: `managym.Env(...)` and
  `VectorEnv(...)` record no viewer decision log unless built with
  `decision_memory=True` (the training wrappers derive it from
  `max_decision_records > 0`). A script, fixture or product path that builds a
  raw engine and reads `decision_memory_json()`, decision-record buffers or the
  LLM text history sees an empty log otherwise, with no error. Grep new raw
  constructions when memory consumers change.
- Buffered slot lifecycle: install the candidate engine wheel in an isolated
  venv and run the [batched slots example](../../docs/engine-python.md#batched-slot-loading-and-snapshots)
  outside the checkout. With its decks and seed 42, stepping only slot 0 with
  `Random(42).randrange(current_action_summaries()[0][0])` ended in 39
  decisions. Use `RecordedVectorEnv` with `games_path` and `statistics_path`
  to verify the winner and final digest are already readable before any load.
  Compare live `rows()` from `CardPerformance` and `Behaviour` with offline
  `reduce` on the completed record to check terminal exposure.
  In an isolated step, action 999 poisons one slot while a legal action
  advances its neighbor. With `journal_path` enabled, submit a load for that
  poisoned slot and one out-of-range slot. Reopen the cursor with
  `read_record` before retrying. Its phase should be `ready`, with both
  pre-call prefixes intact. Correcting the batch should spend the same fresh
  seed as a first successful load.
- For card-program refactors, replay identical seeds and actions against the
  branch base (MTG-543 for MTG-622). Compare both seats' `toJSON()` at each decision. Fingerprint
  the non-string values and collect unique strings once per game. Inspect a
  difference at its JSON path. Copy exceptions expose learning tokens in
  `program`, and generated descriptions reach offers, stack labels and LLM text.
  To inspect every comparison, deserialize each catalog `Compare` as a
  `Condition` and render it with `condition_text`. The card’s `text_box`
  carries its printed wording.
  MTG-622's per-step string lists reached 7 GB. A 300-second child-process
  timeout contained a native step hang on seed 5048 on both engines (MTG-671).
  The base is the merge base with the parent branch (`git merge-base HEAD
  <parent>`), not the parent's tip. Give a base worktree its own fresh
  `CARGO_TARGET_DIR`: reusing another worktree's target dir compiled the base's
  card crates against a cached newer `managym-state` (`no variant named …`).
  416 paired games took about 21 minutes per engine at host load 30–90. To
  read 500+ changed strings, pair each removed string with its closest added
  one (`difflib.get_close_matches`) and count the differing word spans after
  replacing digits; regressions then show as a few phrase pairs.
- Trigger-resolution fixes (what an ability does to its own source or a
  target): play seeded random games with decks built around the card, take
  `DeclineChoice` about half the time at target choices, and count zone
  transitions per step from both seats' `agent_cards` (for example, Eagles
  entering exile not from a graveyard). Run the identical script against the
  base wheel unzipped to `.runs/base-site` with `PYTHONPATH` as the control:
  in MTG-486, 100 games took about 2 s per engine, with 625 self-exiles on base
  and 0 after the fix.
- Deathtouch SBAs (CR 704.5h): use Fynn, the Fangbearer and Bite Down to
  put 1 damage on a Gray Ogre protected by The Walls of Ba Sing Se. After
  Disenchant destroys the Walls, the Ogre must still have 1 damage and
  remain on the battlefield. To isolate fresh deathtouch on a second hit,
  use a creature whose toughness exceeds both hits combined, as in
  `cr_704_5h_deathtouch_record_expires_at_the_sba_check`. When pairing
  runs, hash both seats' `toJSON()` separately from `state_digest()` so a
  change in internal damage history can be distinguished from a changed
  decision.
- Intervening-if triggers that read their triggering object (`Except::Triggering`):
  force the trigger's source, the other permanents and Goblin Firebomb (flash
  artifact, `{7}, {T}, sacrifice: destroy target permanent`) onto the battlefield
  with `scenario_force_battlefield` (each named card must be in that deck), put the
  entering card in hand, play it, then activate Firebomb while the trigger is on
  the stack to destroy the entering object or another one. In paired random games
  against base, the first difference is usually an unfold, where the branch
  offers the entering object as its own target or mana-tap choice (MTG-768:
  134 of 300 games). An unfold ends the comparison for that game.
- Trigger doublers and look-back triggers (CR 603.2d, 603.10a): with automatic
  payment, reach the hero's main-phase priority, then use `scenario_force_battlefield` to put
  Katara, the Fearless and Pretending Poxbearers on the battlefield (plus four
  Plains), force Day of Judgment into hand, cast it and pass until the stack
  is empty at the hero's priority. Count the hero's `is_token` permanents. Read the board
  by `obs.agent.player_index`, because the viewer alternates. Expect 2 tokens, or 4
  with two Poxbearers. Controls: Poxbearers alone (1), and Bolt on Poxbearers
  while Katara survives (2), choosing the target whose `Action.focus` holds
  the permanent's `id`. Semantic offer labels are a bare `ChooseTarget`. In MTG-766, debug
  wheels took about 2 s per seeded random game.
- To exercise inherited triggers, give the hero 14 `Swamp`, 10 of the
  inherited card's land, 12 Koh and 12 of the inherited card. Give the
  opponent 24 `Mountain` and 16 `Gray Ogre`. In MTG-614, 20,000 uniform-random
  `mtg282/pools-v2` games on main ran without a panic. The TLA frontier
  corpus has no Koh. At `ChooseTarget` prefer the hero's own
  non-Koh permanent (`agent_permanents[].characteristics.name`; names via
  `registry_key` joins come back empty for battlefield-only copies), take
  `PriorityActivateAbility` once a turn and never in the random fallback
  (otherwise it pays life every priority), and prefer land/cast/attack.
  Inherited triggers read `Koh, the Face Stealer — <donor event>: …` with
  the donor's slot in `stack_objects[].ability_index` and
  `continuation[].inherited_from` set; their source is
  `stack_objects[].source_permanent_id`, not the description head. Witnesses
  with a distinct second slot or event: Appa (attack, slot 1), Olivia's
  Attendants (`trigger_damage` > 0), South Pole Voyager (resolution count).
  A dev-profile wheel plays 200 such games in 5–50 s per donor. In MTG-614, 100 games per card (Appa, Momo, Zuko, Fire
  Nation Engineer, Wardens) panicked 209/500 on main (`resolution.rs:2907` and
  `:1704`) in about 3 s release, and 0/500 on the branch's debug wheel in
  about 150 s. `GameSnapshot.from_replay_json(env.snapshot().to_replay_json())
  .restore()` with an inherited trigger on the stack should keep
  `state_digest()` through 40 more paired steps.
- Trigger wording (printed cast triggers, delayed, reflexive): seeded
  uniform-random games between TLA pool human builds on base and branch
  wheels, digesting `obs.toJSON()` per decision; then dump the differing seeds
  and diff the JSON field by field. A wording-only change differs only in
  `stack_objects[].description` and `action_space.actions[].description`,
  with equal decision counts. Cast triggers (Cityscape Leveler, cascade) read
  `When you cast this spell`; reflexive ones (`When you do`) read
  `<Name> — <effects>`; only genuinely delayed ones (unearth exile, earthbend
  return) read `delayed ability`. To see a cast trigger on the stack, hold an
  instant (Lightning Bolt plus a Mountain) so priority is not skipped.
- Pending abilities after their target leaves (CR 608.2b): `skip_trivial`
  resolves straight through the state unless the chooser keeps a real
  choice. With Boiling Rock Rioter and three `token.ally` tokens on the
  battlefield and two Gray Ogres in graveyards (`move_to_battlefield` then
  `move_permanent(id, "graveyard")`), activate twice at the same Ogre and
  pass once. The hero then holds priority with one activation pending,
  the spare Ally and the other Ogre keep the offer, and both viewers'
  `stack_objects[].targets` are empty while the LLM text reads
  `targets clause 1: unavailable or expired object`. Scene
  (`managym._managym._scene(env)`) has hashed labels and no word text from
  Python; rely on `scene::tests` for its joins.
- `tests/env/test_skip_forced_decisions.py::test_no_runner_turns_skipping_off`
  greps every `.rs`/`.py` line under `managym/src`, `manabot`, `academy`,
  `scripts` and `experiments` for `skip_trivial=false`/`False`, comments
  included. Describe lockstep or debug paths in prose ("with and without
  `skip_trivial`") rather than writing the assignment in a doc comment.
- Folded offers and the decision APIs without a browser: play seeded games
  between token-heavy decks (`22 Mountain / 30 Raging Goblin / 8 Burst
  Lightning`; `12 Mountain / 10 Island / 14 Dragon Fodder / 8 Geyser Leaper /
  8 Lightning Bolt`) through `Env.decision` / `Env.preview` / `Env.submit`,
  drafting attacks from the *last* declarable copies so plans name creatures
  the engine is not asking. An attacker with empty `can_attack` attacks the
  single default defender (`defender=None`); `PlannedAttack` needs
  `incarnation`. For the deprecated compound surface, use
  `env.compound_offers()` (`structured_offers()` only covers priority and
  raises elsewhere) with `RaggedPolicyDecoder` + `SeededSemanticScorer` and
  `step_structured`. 32 games take about a second. Repeated candidate labels
  are usually real distinctions the observation hides: haste masks differing
  summoning sickness (control since the turn began, CR 302.6), the creature
  activating a waterbend ability is named by the payment, and a spell on the
  stack names its target. To explain one, cast Bolt on an `env.clone_env()` at
  each step and watch when the copy stops sharing a target offer's aliases.
- Manual mana payment (`mana_payment=("manual", "manual")`): a fresh
  `uv venv --python 3.13 .runs/venv`, `uv pip install maturin numpy`, then a
  debug `maturin build -m managym/Cargo.toml -o .runs/wheels` with
  `CARGO_TARGET_DIR=.runs/target` (about a minute warm) installed into that
  venv; run scripts from `.runs/` with `-I` so the checkout's `managym/` (no
  `.so`) does not shadow the wheel. Build constructed positions as
  `scratch/repro_mana_payment.py` does and walk every payment order on
  `env.clone_env()` children until `Priority` with a stack object or game over.
  Space kinds print as `ActionSpaceEnum.Priority` / `PayOrNot` / `Modal`
  (CamelCase): an upper-case comparison never matches and the walk plays the
  whole game. With skipping on, a finished payment can run through forced
  passes into the opponent's turn, so read the payer's result through
  `env.observation_for_player(0)`. For collection, `VectorEnv` with
  `set_observation_layout({"rewards", "terminated", "truncated"} buffers,
  managym.ObservationLayout())`, `reset_all_into_buffers(setup)`, random
  actions from `current_action_summaries()`, `step_isolated_into_buffers`,
  slot errors from `get_last_info()[i]["game_error_class"]`, and
  `load_slots_into_buffers([SlotLoad.fresh(i)])` for finished or errored
  slots (plain `VectorEnv.step` does not reset and raises on a terminal slot).
  Run it in a child process whose parent `sample`s and kills it if no step
  finishes within a minute. The authored `ur-lessons-vs-gw-allies` decks with two
  basics swapped for Tarnished Citadel, Sunbaked Canyon, Fabled Passage and
  Airship Engine Room or Treetop Village, plus Heartbeat of Spring and The
  Great Henge, gave about 30 games a minute at 32 slots in debug.
  Coupled boards from real cards (MTG-508): force Tarnished Citadel ×2 /
  The Great Henge / Sunbaked Canyon + Island beside Raucous Audience and
  Angel of Vitality at 28/27, 22/21 and 25 life, cast Solemn Simulacrum and
  walk every order; Citadel + Airship Engine Room or Sunbaked Canyon +
  Heartbeat of Spring with Sokka is the original report. At 2-3 life the only
  orders kill the payer (`game_over`, legal), not an empty decision. Fixed taps
  that open a bonus choice and grants that end mid-payment have no real card;
  only the Rust fixtures reach them. Under a shared load average near 27 a
  debug run of 150 games took 7 minutes instead of 30 s with a 5.8 s outlier
  step; check `uptime` and rerun before calling a step slow. The slowest real
  step seen (two Heartbeats, Henge, Citadel, Angel, 18 lands) was ~300 ms in
  debug.
  Snapshots from the 0.2.6 wheel are refused with `card_digest mismatch` on
  any later main (card definitions moved); a cross-version replay check needs
  a replay written by the base revision.
- Counterfactual state edits (`GameStateEdit`, `Env.edit_game_state`,
  `RestoreOptions(game_state_edits=)`): play an authored game
  (`authored_deck_setup("elemental-world-v2", "elemental_gr")` vs `_gw`, seed 7,
  80% non-pass random) to a turn-6+ `Priority` with two opposing creatures
  (38 steps), then run each edit on `env.clone_env()` and step 30 random
  actions after it; the original `state_digest()` must not move. Gray Ogre /
  Hill Giant mirrors (seed 11, always attack) reach `DeclareBlocker` by turn 7.
  At `DeclareAttacker`, batch `create_token("token.spirit", seat)` with a
  tapped creature via `move_to_battlefield(seat, name, "hand", tapped=True)`
  and an unready creature via
  `move_to_battlefield(opponent, name, "library", controller=seat, ready=False)`.
  Decline each attack to see the Spirit offered in the remaining prompts.
  The tapped and unready creatures should stay out of those prompts.
  If an Aura is in hand, move it with `attached_to` set to a surviving
  host's `Permanent.id`. Try `zone="graveyard"` and `zone="exile"` at Priority.
  Confirm a batch that requests more copies than the zone holds leaves the
  replay unchanged. Restore the combat batch with `RestoreOptions.determinize`
  in both a scalar fork and `SlotLoad.snapshot`; compare digests before and
  after the same action. With the only copy in the opponent's hidden hand,
  omitting the zone moves it to the board before determinizing, preserving
  hand size by taking a random remaining pre-batch library card. Cold replay
  should reproduce the same digest, with a quiet library-to-hand movement in
  capture. In a batch, take the last library card with a second edit and
  confirm the hand refill yields to that edit.
  To reach a hand-only copy in a real game, give each deck one off-color
  singleton (Lotus Cobra in a Forest-free hero deck and in a mono-Mountain
  villain deck): a land/cast/pass policy reached both Cobras in hand at a
  turn-15 hero Priority at seed 12. `move_to_battlefield(0, "Lotus Cobra")`
  then keeps hand size, drops the library by one and journals `"zone":null`;
  `determinize(0, s, game_state_edits=[move_to_battlefield(1, "Lotus Cobra")])`
  does the same for the villain's hidden hand, while `zone="library"` is
  refused against the original snapshot. To empty a library, compute what is
  left from the decklist minus `agent_cards` and non-token `agent_permanents`
  (battlefield cards are not in `agent_cards`) and move each with
  `zone="library"`; instants cannot move, so the refill lands on one.
  Marked exile from a real card: 12 Plains / 12 Mountain / 12 Charming Prince /
  12 Gray Ogre against Mountains, random mode and target choices, reached a
  Prince-exiled Ogre at a hero Priority at seed 24. `move_permanent` another
  Ogre to exile, then `move_to_battlefield(0, "Gray Ogre", "exile")` takes
  that plain copy and the Prince's copy still returns at end step.
  For Academy, a snapshot replay that ends at the edit shows the edited board
  but no branch note (the note rides the next recorded choice): step 25
  actions past the edit before `to_replay_json()`, then the History panel
  shows **Branch · game state edited**. Only the branch kind reaches the
  browser, never edit ids or destinations.
  For battlefield-adding edits, a hero deck with Pacifism, Lotus Cobra, Leaves
  from the Vine (Saga), Lightning Bolt and Liliana, Dreadhorde General against
  Mountain/Gray Ogre/Hill Giant reached a turn-9 hero `DeclareAttacker` with
  Pacifism in hand at seed 6 (play land, cast, pass; decline other attacks).
  Read new permanents by ids absent before the edit: `controller_id`,
  `is_token`, `is_summoning_sick`, `attached_to`, `counters` (`loyalty`,
  `lore`). A battlefield card's `Card.id` is its `Permanent.object_id`;
  `Permanent.card` is a `Card` object. Mana abilities are never standalone
  Priority offers, so an added Treasure shows up as newly castable spells.
  A random-batch sweep (1–4 edits at 8% of supported decisions, cold
  `from_replay_json` after each accepted batch) ran 200 games in about 15 min
  on the debug wheel, mostly in those replays; 10 games take about 10 s.
  Run these scripts from `.runs/<dir>` as `PYTHONPATH=site:. ../../.venv/bin/python -P x.py`:
  `-I` ignores `PYTHONPATH` and silently loads the checkout's editable `managym`
  (print `managym.__file__`). `managym.token_definitions()` lists token keys
  with their names and printed characteristics. A 30-game sweep took about 22 s.
  For the Academy view, `npm --prefix academy/ui ci` and the static build
  take about a minute; a Playwright script must sit inside `academy/ui` to
  resolve `@playwright/test`.
- Hidden-zone sampling (`determinize`, `materialize_possible_world`, the
  prepared materializer, `RestoreOptions.determinize`): play a seeded game
  where seat 1 (`30 Mountain / 15 Sozin's Comet / 15 Gray Ogre`) takes any
  offer labelled `Foretell …` and otherwise plays lands and passes; seed 3
  reaches two foretold Comets by turn 7. Offer labels come from
  `semantic_decision_frame_json()["offers"]` (index = action); casts are
  verb `cast` with an unnamed label. `possible_world_space_json(0)` is the
  exact reference: its weighted `worlds` give the hand distribution, and the
  library's top card is uniform over what remains. Read seat 1's sampled
  hand with `hand_snapshot(1).cards`, the next draw by passing until that
  hand grows, and face-down permanents (whose names read blank) by
  `registry_key` joined to `agent_cards`. For manifests, seat 1
  (`20 Mountain / 16 Forest / 12 Manifest Dread / 12 Sozin's Comet`) casts
  whatever it can; seed 0 reaches four manifests and a foretold Comet. In
  MTG-512, 3000 debug determinizations per arm took about a minute; the base
  put 0.33 Comets in hand against 1.18 exact. A prepared materializer
  refuses a new batch until the previous batch's envs are released (`del`
  the list and the loop variable). For seed-for-seed claims, hash
  `state_digest()` per seed on roots without hidden slots against a base
  wheel at `.runs/<dir>/base-site`.
- Closed-decklist identity (card `PublicId`/slot allocation, what a viewer
  can infer from ids): give seat 1 `{Forest: 20, X: 20}` with `X` sorting
  before ("Evolving Wilds") and after ("Island") Forest, seat 0 40 Forest,
  `GameSetup(players, decklists="closed")`, and play 40 random seeds per case,
  collecting `observation_for_player(0).opponent_permanents[].object_id` and
  `opponent_cards[].id` for Forests. Subtract the opponent block start
  (`2 + seat-0 deck size`). Open games give lower-half shares of 0.00 / 1.00
  (the leak); closed games should give about 0.50 for both. 160 debug games
  took about 55 s. The checkout's venv has an editable `managym`, so a script run
  with `-I` from `.runs/` still loads the checkout's `managym/` and its `.so`
  and ignores `PYTHONPATH`. Replace that `.so` atomically before you run the script.
  Default `managym academy play` (no `--deck`) uses TLA Trophy pools with
  closed decklists against a non-search opponent. Restarting the server and
  reopening `/?game=<id>` or "Review this game" rebuilds the closed game
  from its record.
- Closed-decklist hypotheses (`Env.known_decklist`, `Env.hypothesize_decklist`).
  Build a debug wheel with `CARGO_TARGET_DIR=.runs/target` into `.runs/qa/wheels`,
  extract it to `.runs/qa/site` and run scripts from `/tmp` with that site on
  `PYTHONPATH`. Play closed `ur-lessons-vs-gw-allies` games with random actions.
  At every step for both seats, assert that each `known_main[name]` stays at
  or below the opponent's true `PlayerConfig.deck.main` count and never
  decreases. `known_sideboard` fills when the UR seat learns (Firebending
  Lesson, Accumulate Wisdom, It'll Quench Ya!). Every 25 steps branch with the
  true deck and with "known cards + Island filler". Check the viewer state
  hash and, when the viewer is choosing, the decision frame. Check that the
  opponent's hand draws only from the proposal (including sideboard cards
  brought into the game), then exercise `flat_mc_scores`, `rollout_pool` and
  `possible_world_space_json` for the seat that supplied the hypothesis.
  Verify that either seat gets an error when proposing a deck on the branch.
  Twenty games took about 50 s in debug. About 10% of roots refuse sampling
  while the opponent is casting or activating. Rust tests in
  `managym/tests/rules/hypothesize_decklist.rs` cover `InfeasibleHypothesis`
  and `SamplingExhausted` with foretell and retained selections.
- For suspended decisions, use `manabot.verify.choice_inputs.encode(obs,
  ObservationSpace())` to check that each offer's `action_focus` records are
  nonnegative up to its focus length. The encoder includes looked-at cards,
  sideboard candidates and stack objects. Compare the same seeded decisions
  on branch and base debug wheels. Record focus IDs, the observation JSON
  with focus removed, and `env.semantic_decision_frame_json()`. At each
  changed focus, check the source's zone and the ability's stack row.
  Run each wheel with `uv run --no-sync python -I` and put the extracted
  site directory first on `sys.path`, followed by the checkout.
- Continuation frames and effect-execution tokens (`agent/effect_execution.rs`,
  `agent/continuation.rs`, `decision_context.rs`): the readers are the policy
  encoder, `capture_decision` → `manabot.semantic.text_observation.render_decision`
  (frames print as `R<n>: …; effect execution: …`) and
  `decision_context_json(viewer)["pending"]`. Academy's server forwards
  `pending`, but the browser only types it (`DecisionContextView.pending`) and
  renders nothing from it, so no browser check reaches it. Random games with
  five-color FDN+TLA decks (`managym.set_cards(["fdn","tla"])`, 3–4 of each
  basic) seeded with Uncharted Voyage reach a resolution frame plus its child
  Surveil frame within about one game in three; a 2-game smoke took 4 s on a
  debug wheel. At each decision encode both viewers with
  `encode_policy_batch(ObservationSpace(), [obs])`, read the capture's frame
  descriptions, and render the text; a debug wheel makes the text/token parity
  `debug_assert!` live. `uv run --extra play maturin build` first re-syncs the
  release project (several minutes) before the debug build; do not run
  another `uv run` while it does. Waiting on a background run, use its PID
  (`kill -0`), never `pgrep -f '<its command>'`, which matches the waiting
  shell itself. Unzip the debug wheel to its own directory and run scripts
  with `PYTHONPATH=<dir>:.` and the venv's python; pytest and `python -c`
  still import the checkout's `managym/` first, so for consumer tests
  replace `managym/_managym.cpython-313-darwin.so` atomically (copy, then
  `mv`) after checking it predates the last Rust commit. Each frame carries
  its own last-known snapshot, so a Voyage → Surveil pause shows two equal
  "Last known …" pending lines by design; a departed token copy reads
  `copy exceptions: [Nonlegendary]; Last copiable form: Ran and Shaw.`
  (about 80 tokens per frame, not ~270). Seeds 440–480 of the sweep decks
  hit it.
- Observation limits (`managym.ObservationLimits`, `ObservationLayout(limits=)`,
  `ObservationConfig.max_*`): crowd a real game rather than a fixture. Play
  30 random steps of the authored `ur-lessons-vs-gw-allies` decks
  (`Env(seed=0)`, `random.Random(3)`), then
  `env.edit_game_state([GameStateEdit.create_token("token.goblin_1_1_r", seat)] * 100)`
  gives 105 permanents in 0.3 s. Read a buffer's row count by encoding under
  `ObservationLimits(<limit>=1)` and parsing `ObservationCapacity`'s
  `… N > 1`. Continuing that game with 70 opposing goblins and a policy
  preferring attack/block offers reached 66 relation rows at turn 34
  (about 8 minutes at load ~90; most turns peak at 15–60, LookAndSelect and
  Priority). Score the board with `evaluate_observation` on a fresh
  `local.py` checkpoint and on the pinned pilot, which must refuse it as
  `agent_permanents 105 > 40`.
- Public fact stream (`managym._managym._enable_public_facts` /
  `_public_groups`, private): extract the debug wheel into its own
  `.runs/qa/<name>-pkg/` and run with `PYTHONPATH=.runs/qa/<name>-pkg:.` so
  the checkout's Python modules load beside that extension. Enable after
  `env.reset`; `clone_env()` and `snapshot().restore()` drop capture, and
  re-enabling starts a fresh stream at the current board. Play the same
  seeded game with `skip_trivial=True` and `False`, stepping index 0 on
  every one-action decision and drawing the RNG only on the others. Compare
  group headers, role and pass columns and offsets, land-play counts, tail
  status and every packed board table per viewer. Dispatch settings can change
  `state_digest()`, so check `is_game_over()` and `winner_index()`. For hidden
  cards, the native `public_facts_passes_ignore_hidden_legality_and_dispatch`
  fixture exchanges passes with a castable instant and a dead card, keeping
  public play fixed. The public stream must match in both cases. The last
  board row is the current position, and one-based roles join their group's
  commit board. `env.reset()` also drops capture. A collector-style
  incremental read resumes at `cursor` when `tail_closed`. Otherwise it
  re-reads from the last group's `first_fact` and replaces that group. At game end,
  its running log must equal one full read, apart from board-relative role
  coordinates. In random-play swaps of hidden cards in a closed decklist,
  differences can be legitimate. The swapped card may be in a public zone, such as
  a discarded card in the graveyard. The game may also be further along: a real
  choice in one game can be an auto-pass in the other, so one log is a strict
  prefix. Check these before reporting a leak. A capture-off parity check against
  the merge base at 24 setups × 2 seeds took about 10 minutes per debug engine.
- To check a card rebuild, add `-v` to the directed `cargo test` command in
  the [card test guide](../../managym/cards/tests/cards/README.md). Look for
  `Fresh managym-engine`, `Fresh managym-test-support` and fresh token and
  untouched set crates. The authoring `cargo check -p managym-cards` builds
  only the catalog and its dependencies. With `--timings`, Cargo writes
  per-unit times to `managym/target/cargo-timings/*.html` in `UNIT_DATA`. Measure an edit only
  after an unedited build in the same target: reverting the previous edit is
  itself an edit, and repeating an earlier edit's exact text reuses its
  artifacts. Use a fresh string per run. To see an edit reach play, build two
  debug wheels (`uv run maturin build` without `--release`, `-o .runs/qa/<name>`)
  before and after, unzip each into its own directory and prepend it to
  `sys.path` under `uv run python -I`. An all-Island/Ancestral Recall deck with a
  policy that casts only onto an empty stack and passes otherwise shows the
  draw count as the drop in both players' `zone_counts[ZoneEnum.LIBRARY]` per
  resolution.
  Action types print CamelCase (`ActionEnum.PriorityCastSpell`); match on
  `str(a.action_type)` substrings. In a warm target the second debug wheel
  takes seconds and compiles only the edited set crate, `managym-cards` and
  `managym`; with `Fixed(3)` changed to `Fixed(4)`, 10 seeds of the
  Island/Recall mirror moved the per-cast library drop from {3, 4} to {4, 5}
  (the higher bucket adds a draw step). To check the registration guard,
  add an empty `src/<new>.rs` and an unmounted `tests/cards/vow.rs`, run
  `--test catalog` after each, and follow its message.
- Comprehensive Rules example ledger (`managym/tests/fixtures/cr_examples.jsonl`,
  guard `rules::cr_examples_ledger`): the guard `include_str!`s the ledger, so
  each mutation relinks `rules_tests` (about a minute after the first build).
  Back the ledger up to `/tmp`, then check one realistic mistake at a time with
  `-E 'test(cr_examples)'`: a typo in a `test` path, `unreviewed` in a reviewed
  section, a `bug` row relabelled `tested`, and deleting a `bug` test's
  `#[ignore = "MTG-…"]` (expects "change this row to `tested`"). Confirm `bug`
  rows still fail with `--run-ignored only`. For the external scenarios ledger,
  run `-E 'test(external_scenarios)'` with a mistyped witness, a swapped or
  duplicated row, an invalid slug, `out-of-scope`, a trailing blank line and
  a bare `#[ignore]` on a witness. Verify the upstream names separately. Fetch
  each distinct `source_file` with `gh api -H 'Accept: application/vnd.github.raw'
  'repos/<repo>/contents/<path>?ref=<pin>'` and look up each `source_test` in
  that file. Run the cited `cards::<set>::<fn>` witnesses
  with `-p managym-cards -E 'test(=<set>::<fn>)'`; nextest names omit the
  `cards::` prefix. New cards: build a debug wheel to
  `.runs/<dir>/wheels`, unzip to `site`, and play biased random games
  (85 % land/cast/activate) between two decks of the new cards, tracking each
  name's zones from both viewers and walking `semantic_decision_frame_json()`
  strings for labels that name them; this caught doubled type words in trigger
  text. Snapshot `catalog_tokens()`/`runtime_tokens()` before a description
  change and compare after the rebuild. Build observations from both seats at
  every step: the debug `TokenWriter` vocabulary check fires only when a row
  projects (MTG-589 found a copy row carrying an activation's spending context
  this way). Filter names through `content_pool("world")["definitions"]`
  (`registry_name`, `eligibility`) to drop back faces; read permanent names
  from `characteristics.name` (`Permanent.name` is often `None`), and compare
  `int(action.action_type)` (the enum is unhashable). Sixty-card decks of 16
  new cards × 3, five of each basic, 80 games took about a minute in debug.
- Turn-history conditions (Werewolf upkeeps, `TurnHistory`, `last_turn_player_id`):
  `.runs/qa/werewolf.py` in MTG-589 played four Innistrad front faces
  (30 Mountain / 14 Forest) against `4 Lightning Bolt / 4 Divination / 30
  Mountain / 18 Island`. The hero casts Werewolves until one lands, then
  both players only play lands until a back face appears, then the villain
  casts everything. Log both viewers' permanents, `turn.last_turn_player_id`
  and `spells_cast_last_turn`, plus the `Last turn` / `Previous turn's`
  lines of `capture_text_decision(env).text`, at each turn's first decision.
  Three of four seeds flipped both ways by turn 9. Seed 0 waited until turn 61
  for two spells in one turn. `capture_text_decision` needs the checkout on the
  path: `PYTHONPATH=<site>:.`.
- Packed observation archives across versions: build `main`'s debug wheel from
  a detached `/tmp` worktree after `cp -c -R managym/target` (an APFS clone
  makes the build incremental: minutes, not a cold build). Unzip each wheel
  into its own `.runs/qa/<site>`. Encode `[opening, env]` with
  `ObservationLayout(policy_history=True)` and `to_bytes()` under main, then
  `ObservationBatch.from_bytes` under the branch. Compare
  `layout.csr_fields[...]` tails, read appended columns as zero and `gather`
  the restored batch.
- Local `rustfmt` 1.9.0 reformats files this branch never touched; after
  `cargo fmt --all`, restore every file outside the change with `git checkout`.
- Catalog kinds, deck admission and meld (`cards/content_pack.rs`, `pool.rs`,
  `state_edit.rs`): read `content_pool(WORLD_SETUP)["definitions"]` `kind` /
  `fixture` / `reason`, admit one-name decklists with `admit_decklists` (Ragnarok
  and fixtures reject as `unsupported`), and build `GameStateEdit.move_to_battlefield`
  for meld results and back faces (rejected at construction as "not a front-face
  card"). To reach a real meld, give the hero Fang, Vanille, Swamps and Forests,
  step `env.step(0)` until a `PRIORITY` space (edits refuse opening and
  suspended choices), then edit Fang, Vanille, three Swamps and three Forests
  from the library onto the battlefield. A hero policy taking the first
  non-pass, non-decline action puts Ragnarok on the battlefield within about 15
  steps (6/6 seeds in MTG-616). The Scryfall fixture refresh and online check
  scripts contact Scryfall; compare pool names against
  `managym/tests/fixtures/scryfall_cards.json` (a name-keyed object) offline instead.
- Activated-ability source targeting (`TargetRequirement.another`, CR 115):
  pair a card without "another" (Diaochan, Artful Beauty) with one that has it
  (Goblin Smuggler). Use `scenario_clear_hand` and `scenario_force_battlefield`
  at the hero's first-main priority. Alone, Diaochan offers its activation and
  destroys itself; the single-target choices are skipped as trivial. Smuggler
  offers no activation. Next to Gray Ogres, read target names from
  `decision_offer_subjects_json(seat)` (`object.label`); offer labels are a
  bare `ChooseTarget`. Diaochan lists itself for both choosers, and Smuggler
  never does. In MTG-296 five such boards ran in
  about 1 s on a debug wheel.
- State triggers (CR 603.8, Emperor Crocodile, Mazemind Tome, Olivia's granted
  trigger): the real-play transient is **Stroke of Midnight** on your own Gray
  Ogre beside a lone Crocodile (destroy, then a Human token in one
  resolution); the Crocodile must be sacrificed, read from
  `decision_context_json(actor)["recent_facts"]` ("Seat N sacrificed …", seats
  one-based). Controls: Stroke the Crocodile, Stroke with a second companion,
  Stroke an opponent's creature. Skycoach Conductor's All Aboard is no witness:
  it is cast from the prepared creature, which is itself a companion. Construct
  with `scenario_clear_hand` / `scenario_force_battlefield` (the card must be
  in that seat's deck) at the active player's main-phase priority. With
  skip-trivial on, the trigger is usually resolved before anyone sees it, so
  check the invariant at every decision from both viewers: a player whose only
  creature is a Crocodile has exactly one `TriggeredAbility` on the stack with
  `source_permanent_id == crocodile.id` (`source_card_registry_key` is an
  integer, not the key string). 80 biased random games of Crocodile, Gray
  Ogre, Savannah Lions, Stroke, Bolt, Tome and Conductor took 85 s in debug;
  replay-JSON snapshot round-trips at trigger-on-stack positions, then 25
  shared random steps, check restore. Priority offer labels are raw enum
  names (`PriorityCastSpell`); name cards through `decision_offer_subjects_json`.
- Build a release extension once before handing over any engine change that
  adds a field to `Revisions`, `DerivedCache`, `GameState` or `Game`: the
  `size_of` ceilings in `managym/src/flow/game.rs` differ by profile, and the
  diff verifier's debug build passed while `maturin build --release` failed
  (MTG-671). Compare engines by unzipping each wheel to its own `.runs/<x>-site`
  and running the shared venv's interpreter from `/tmp` with
  `PYTHONPATH=<site>`; from the checkout, the checkout's `managym/` wins.
  macOS has no `timeout`; bound a possibly hanging run with
  `perl -e 'alarm 280; exec @ARGV' <cmd>`.
- `Env.reset([PlayerConfig, ...])` pays mana manually. For automatic payment,
  pass `GameSetup(players, mana_payment=("auto", "auto"))`.
- Payment search sweeps (MTG-671): seeds 5000–5099 of the two repro deck
  pairs in `/tmp/mtg-671.*/replay-full.py`, plus a Teval-centric deck (3 each
  of Teval, Theorix Metamage, Tolarian Terror, Cemetery Recruitment, Southern
  Air Temple, Felidar Sovereign, The Lion-Turtle, Ovika, Arcane Epiphany,
  Condemn and 5 of each basic), 300 random games per payment mode, about
  12 s per mode on release. Main's Dec 3 release extension hit steps longer than 76 s
  and timed out. Log every step over 0.25 s with its seed, deck pair and step,
  then `sample <pid> 1` the replayed step to name the solver.
- Runtime program tokens reached live (MTG-736): inject at first main with
  `reset_to_first_main` plus `scenario_force_*`, then encode every decision and
  run `prepare`/`evaluate` on a tiny catalog `ActorCritic`. By Invitation Only's
  number is a 14-offer `Modal` whose `mode_index` is the number; the sacrifice
  `LookAndSelect` that follows carries `EntryChoice::Number`. Resolving
  payments (`Decision::Payment`, which serializes `progress.owed`) come from
  "unless" triggers: Painful Quandary or Perforating Artist on the hero's
  battlefield while the villain casts Gray Ogres. Manual-payment `PayOrNot`
  for casts and activations is announced and never writes `owed`. The
  `"cycling"` label needs a decision inside a cycling cost batch (a discard
  replacement). To check which tokens a game emitted, read the fact rows via
  `batch_layout` and select `FACT_CONTINUATION_PROGRAM`. Compare action types
  with `== managym.ActionEnum.PRIORITY_CAST_SPELL`. Use the
  [diff verifier's dev build](../../docs/development.md#verify-a-diff-locally)
  to exercise the debug vocabulary check from Python.
- Cost modifications (`flow/cost_modification.rs`, `CostModification` statics
  and ability `cost_modifications`): list the cards that carry them from the
  wheel itself, `json.loads(managym.card_definitions_json())` entries whose
  JSON contains `CostModification`, `cost_modifications` or `power_up`
  (64 at MTG-757). Pair seeded random games on the branch and its merge base:
  5 of each basic plus 3 copies of 12 sampled cost cards per seat, every fourth
  seed an authored setup, alternating `mana_payment` manual/auto, hashing
  `obs.toJSON()` per decision. 1,200 games per engine took about two minutes
  with two processes each and cast 60 of the 64 cards. Manual payment is the
  sensitive half: an opponent's Kíli the Resourceful made the payment profile
  read turn history, so Voldaren Estate's pay-1-life mana ability turned the
  payment coupled and the branch offered every land toward a {R} spell. A
  diverging game shows up as different `tap_for_mana` offers in
  `env.decision()`; rebuild the board with `scenario_force_battlefield` for
  both seats to isolate the source.
- Play-from-another-zone permissions (`flow/cast_permission.rs`, `play.rs`):
  play random seeded games of one copy each of the permission cards named in
  `.lf/scratch/mtg-726-parity/play_permission_parity.rs` (plus seven of each
  basic) against Gray Ogre/Mountain on a debug wheel, forcing one basic of each
  color onto the battlefield at first main and choosing an offer with a
  non-`None` `Action.play_route` 70% of the time; 200 games take 30 s and
  reach every route code except 9. Code 9 (Quilled Greatwurm's own graveyard
  cast) needs a constructed board: force eight Greatwurms into hand, a Gray
  Ogre and seven Forests onto the battlefield, discard one at cleanup and
  cast it next turn. `GameStateEdit.set_counters` takes the permanent `id`
  from `obs.agent_permanents` (not `scenario_force_battlefield`'s return) and
  snake_case counter names (`plus_one_plus_one`).
- Stack residency during resolution (CR 608.2): play Mazemind Tome / Veteran
  Motorist decks against Gray Ogres with a label-preferring policy over
  `semantic_decision_frame_json()["offers"]` (seat 0 prefers `Activate
  Mazemind Tome`, `Cast …`, `Play …`; semantic labels at a scry are
  `ScryKeep` / `ScryBottom`). At each non-`Priority` decision with an ability
  in `obs.stack_objects`, compare both viewers' stack rows, `snapshot().
  metadata().stack_len`, `snapshot().restore()` digests before and after the
  same choice, and which stack ids are gone at the next `Priority`. A
  `PayOrNot` with abilities on the stack is usually a new activation's
  payment, not a resolution; check `continuation` sources before calling
  it one. Eight games give about 270 such decisions in 7 s on a debug wheel.
  Encode every decision with `managym.encode_observation_batch(views,
  ObservationSpace().layout)` on the debug wheel to exercise the token guards.
- Library reveals, reorders and shuffles (CR 701.20d, 701.24b; Spinner of
  Souls, Fact or Fiction, Curator of Destinies, Riddles in the Dark, Cruel Tutor,
  Campus Guide, Old Thrush, Loyal Tutor): random-play decks mixing them with
  four basics each, `mana_payment=("auto","auto")`, and every 7th decision
  `from_replay_json(snapshot().to_replay_json())`, `restore()` and
  `clone_env()` step the same offer and must match `state_digest()`; the pass
  offer's verb is `pass_priority`. 600 release games take 35 s, 200 debug
  games 6 min. For what viewers see, `edit_game_state` puts Melek, Izzet
  Paragon and three lands on seat 0's battlefield at its first Priority, then
  cast the tutor and try every `select_card` offer on a `clone_env()` and on a
  cold replay of the search position. Read `presentation_facts_json(1)` lines
  of kind `revealed` (call it once before choosing to drain older facts):
  the card already on top adds no Melek reveal, a buried one adds exactly one,
  and no other library card is ever named. Loyal Tutor needs a planeswalker
  in the deck (Vivien Reid) and Plains.
- Copy effects and runtime program tokens (copy rows, LKI, pending token
  copies): build debug wheels of the branch and of its merge base
  (`uv run --no-sync maturin build -i .venv/bin/python -m <tree>/managym/Cargo.toml
  -o .runs/<dir>/wheels-<side>`). Give the base its own `CARGO_TARGET_DIR`.
  Builds took about 3 min each. Unzip each to `.runs/<dir>/<side>-site` and run
  scripts from `.runs/<dir>` with
  `PYTHONPATH=$PWD/<side>-site uv run --project ../.. --no-sync`.
  For a forced board, `reset_to_first_main`, `scenario_force_card_in_hand(actor, host)`,
  six Islands and the target via `scenario_force_battlefield`; read the new
  permanent from `env.observation_for_player(actor)` (`agent_permanents`
  follows whoever decides) and send it away with
  `GameStateEdit.move_permanent(id, "graveyard")`. Call
  `ActorCritic(ObservationSpace(), ModelConfig(hidden_dim=16,
  record_vocabulary="catalog")).prepare(encode_observation_batch([obs], layout))`
  and `SceneSpace().decision_rows(env, obs)` after every step. Mirrorhall Mimic
  copying Stitched Assistant (which then exploits itself) panics on 31a2adc5c3.
  For a sweep, both seats play 9 Island, 8 Swamp, 4 Mirrorhall Mimic, 4 Glasspool
  Mimic, 3 Skull Skaab, 4 Stitched Assistant, 4 Delver of Secrets, 2 Cecil, Dark
  Knight and 2 Gray Ogre with uniform-random actions. On the MTG-746 base, 101 of
  450 games panicked; 150 debug games take about a minute.
  For the training path, copy `manabot/recipes/local.py` into
  `.runs/<dir>/recipes/` with `"match": MatchConfig(hero_deck=DECK,
  villain_deck=DECK)` in the `model_copy` update, and run
  `etude train recipes/<file>.py --experiment <name> --config '{"updates": 6}'`
  with `ETUDE_HOME=$PWD/etude-home` and `OMP_NUM_THREADS=2` (about 1 min on CPU).

- Step progression changes (which steps hold priority): play random seeded
  games with `skip_trivial` both on and off and, at every decision, read
  `int(obs.turn.step)` (`StepEnum` values are unhashable) and whether any
  `obs.agent_permanents`/`opponent_permanents` row is `attacking`. For CR 508.8,
  60 seeds of `Mountain/Savannah Lions/Lightning Bolt` against
  `Plains/Savannah Lions/Razor Rings` take seconds in release and cover both
  empty and real combats.
- Block triggers and effect-added blockers (CR 509.3, `make_creature_block`,
  `make_attacker_blocked`, `create_token_blocking`): no card reaches the
  effect verbs yet, so drive them from a temporary `tests/rules/` file
  (registered in `tests/rules/mod.rs`, deleted before commit) with the printed
  block-trigger cards: Wall of Tears (blocks a creature; the attacker returns
  at end of combat), Tetsuko Umezawa, Pursuer (an opponent's ≤1 creature
  blocks; 1 damage) against Llanowar Elves, and Dorothea, Vengeful Victim.
  Use `five_color_unfunded_setup`, decline the block, then call the verb; the
  trigger sits in `pending_triggers` until the next priority. For regressions,
  seeded random games of those cards (Hill Giant vs Wall of Tears/Llanowar
  Elves, Tetsuko vs Elves) plus the authored setups, hashing `obs.toJSON()`
  against the merge-base extension, reach blockers in ~10% of decisions.
- Prepare spells and their copies in a real game: hero 30 Mountain / 15 Fork /
  15 Goblin Glasswright vs 40 Mountain, `Env(seed=3)`. Name offers from
  `action.focus` through card, permanent and `stack_object_id` names
  (`action.description` is `None`), and default to the pass offer. Hold Craft with Pride
  until five Mountains are in play, so a Fork can answer the copy after the first Fork
  resolves (with less mana, forced passes resolve it unseen). Write
  `env.snapshot().to_replay_json()` there to show the stack in
  `managym academy replay` (via `.venv/bin/python -c 'import managym.cli…'`
  when the console script is absent).
- Prepared designations and phasing (`Modification::Prepared`, `phase_in`,
  `remove_prepared_copy`): both seats play 24 basics (6/5/4/5/4), 4 Teferi's
  Protection and 4 each of Goblin Glasswright, Spellbook Seeker, Studious
  First-Year, Emergency Phytomedic, Pyre Rhymer, Hallway Heckler and Campus
  Composer, casting 70% of the time, alternating manual/auto payment. At each
  decision, for both viewers, a prepared, phased-in permanent has exactly one
  exile card with a `prepared` cast permission whose `source_permanent_id` is
  its `id`; a phased-out or unprepared one has none. Also call `ActorCritic.prepare`,
  `SceneSpace().decision_rows` and `capture_text_decision(env)` on each
  decision: the text agent's closed tables (`effect_phrase`, delayed-event
  codes) reject a new record name or code. On a debug wheel, 300 games (about
  550 prepared phase-ins) took about six minutes with text capture.
- Delayed triggers that watch one object (earthbend's return, CR 400.7,
  603.7c): use the public `Permanent.object_id` and `Card.id` to correlate a
  visible physical card across zones. Check `Permanent.id` separately for a
  fresh battlefield appearance. A land that dies or is exiled returns tapped
  and unanimated only if it stays where the trigger expects it. With
  `skip_trivial`, one `env.step` can include the next untap step, so compare
  `turn.turn_number` before treating an untapped land as a bad return. For the
  second move, use Boiling Rock Rioter to exile the dead land in response to
  the return trigger. The land stays in exile.
- Layer 6 keyword grants and removals (`flow/layers.rs` timestamps, CR 613.7):
  both seats play 9 Island, 6 Forest, 3 Mountain, 4 Colossus Hammer, 4 Rune of
  Flight, 4 Emerald Charm, 3 Goldvein Pick, 4 Wind Drake and 3 Gray Ogre with
  `mana_payment=("auto", "auto")`, choosing a random non-pass offer 85% of the
  time through `capture_text_decision`. At every decision check that both
  viewers report the same `characteristics.keywords.flying` per permanent id,
  that `serialize_observation` keywords agree, and that a Hammer-equipped
  creature flies when every Hammer on it carries a Rune and no Emerald Charm
  was cast that turn.
  A newer Rune-less Hammer on the same creature correctly removes flying, and
  a Rune on its Goldvein Pick correctly restores it. Re-equips
  (`Permanent.timestamp` not `None`) occur in most games. Pair digests of
  `capture_json` against the merge-base wheel. The directed Rust fixtures
  separately cover reversed slot order and temporary copies.
  To show it in Academy, save `env.snapshot().to_replay_json()` at a re-equipped
  Hammer+Rune position and open it with `managym academy replay`; the creature
  shows a "Flying" badge.
- Target provenance (announced slots, clauses, divided amounts, copies,
  counters; `flow/targeting.rs`, `retarget.rs`, `resolution.rs`): build the
  focus pool from the wheel itself, the eligible `content_pool("world")` cards
  whose `card_definitions_json()` entry contains `ClauseTarget`, `division`,
  `"Counter"`, `Except`, `TargetCreaturesDealPowerDamageToLastTarget`,
  `TargetOwner`, `*ByEarlier`/`*ToEarlier`, `DistinctFromEarlier`,
  `CopySpell` or `AllTargets` (61 at MTG-601), plus Solstice Revelations and
  It'll Quench Ya!. Pair release wheels on seeded games, five of each basic
  plus 3 copies of 12 sampled focus cards, 85% land/cast/activate and decline
  half the declinable choices; 2,000 games per engine took about 40 s with two
  processes. Count coverage from the chosen cast/activate action's `focus`
  ids, not `stack_objects`: `skip_trivial` resolves most spells with no
  decision while they are on the stack. Decks over 60 cards hit
  `ObservationCapacity` in `encode_observation_batch`; skip those encodes
  rather than reading them as engine errors. For an encoding pass, use 24 basics
  instead of 25 to keep those decks at 60 cards.
  For resolution casts (CR 608.2g/m), put four Mountains on the battlefield and
  Solstice Revelations in hand with Quench in the caster's library: the free cast
  is a `LookAndSelect` `SelectCard` offer and the lone target, the still-
  resolving Solstice, is skipped as trivial. Quench must end in the graveyard
  with Solstice in the graveyard (or exile after Flashback, with eight
  Mountains).
- Viewer event redaction (`Observation::event_data`): pair seeded random games
  on branch and merge-base release wheels (`uv run maturin build --release` on a
  `git archive` of the base, own `CARGO_TARGET_DIR`). Per decision compare
  `state_digest()`, `toJSON()` without `recent_events`, and the event rows;
  only the intended rows may differ. Check the waiting seat through
  `managym._managym._observation_for_player_with_events`. A chooser who sees
  an opponent's slot is usually controlling that seat (`decision_context_json`
  says "chooses for Seat"). MTG-519: 800 games (random pool decks, authored
  packs) in about a minute per engine. Hot clones keep the batch; a cold
  `from_replay_json` restore starts empty.

- Card capture (`managym/src/flow/card_capture.rs`, `managym/card_capture.py`):
  a record can stop at any decision, so play random games with
  `env.enable_card_capture()` and call `captured_cards(env)` before every step.
  Deal both seats a deck that suspends token entries and fetches from outside:
  Self-Reflection, Sakashima of a Thousand Faces, Gray Ogre, Orb of Dreams,
  Authority of the Consuls, Pop Quiz and Extrapolate the Impossible with a
  Lesson sideboard, and edit six lands onto each battlefield after the opening
  hands (edits are refused until then, so retry). Add authored decks and TLA
  `human_build`s for breadth. 310 games and 80,000 captures took about 100 s
  and 105 MB on a debug build. Record some with `ScalarCapture`, stop them
  early, and compare `walk(record, capture_cards=True).cards()` with the live
  `card_capture_json()`.
