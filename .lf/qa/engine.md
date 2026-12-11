# Engine QA guide

## Debug validation and native builds

- Validate Rust changes in debug mode so every `debug_assert!` runs:
  ```sh
  CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 --ignore-default-filter
  ```
- For an empty or wrong choice-space bug, play seeded random `managym.Env` games with decks of the affected cards (both `ManaPayment` modes, via `GameSetup`) on the fix and on a base wheel under `.runs/`. A clean sweep counts only if the base one fails.
- For an engine-wide change, play the same seeded games on both wheels with
  decks of every changed card and record (rendered text, chosen index, offer
  count) per decision. Equal (index, count) sequences mean only wording moved;
  anything else is a play change to explain, including twins that stop folding.
  `touch` a `git archive` base tree before building it: archive mtimes make Cargo
  reuse newer artifacts, and both wheels run the same engine.
- To reach one interaction on a live board, `Env.edit_game_state` places the
  permanents; pick offers by `capture_text_decision(env).actions[i].description`
  (`Env` action descriptions are `None` for printed abilities). Static grants
  (`Modification::GrantStatic`) and last-known characteristics still render as
  Rust `Debug`, so a struct field change moves observation text.
- For a card batch, play seeded random games with the new cards in both
  `ManaPayment` modes, with at most 60-card decks, and render
  `manabot.semantic.text_observation.capture_text_decision` at every decision:
  card tests never render it, and the renderer fails closed on unread wording.
  Submit each pick with `submit_response`, weight against passing, seat about
  six new cards a deck and play hundreds of games: for ECL's 72, 24 games were
  clean and 800 found four failures.
  For a renderer change, also render each capture with
  `git show <base>:manabot/semantic/text_observation.py` loaded as a module:
  the base must fail where fixed and match byte for byte elsewhere.
- Check Python bindings quickly without linking: `cargo check --manifest-path managym/Cargo.toml -p managym --features python`.
- Rebuild the release Python extension from `managym/` and install the matching `.so` atomically (`mv`) to avoid macOS codesign `SIGKILL`:
  ```sh
  uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels
  ```
- After merging `main` or changing Rust code, verify `uv run --no-sync python -c "import managym; print(managym._managym.__file__)"` points to the checkout's rebuilt `.so` (never rely on `python -I`, which skips repo root and can load an older wheel).

## Conformance, replay, and fixtures

- When `MATCH_STATE_HASH_VERSION`, rules behavior, or a card referenced by the Academy demos or conformance matchups changes (adding unrelated cards leaves these untouched):
  1. Rebuild the native extension.
  2. Run `uv run --extra dev python scripts/refresh_academy_fixtures.py`.
  3. Inspect any drifted case first, then run `./scripts/record-conformance` to re-record the three canonical receipts in place (never add suffixed copies or new `-vN` directories).
     The refresh script skips `trigger-order-w17-token-cards.json`: after a
     hash-version bump, update its `root_digest` and run `test_trigger_order.py`.
  4. Verify with `cargo test --manifest-path managym/Cargo.toml --test conformance_tests --test semantic_conformance_tests`, `uv run --extra dev python scripts/generate_authored_match_receipt.py --check`, and `uv run --extra dev python -m conformance.authored_match_parity verify`.
- Use the [semantic conformance runbook](semantic-conformance.md) for release rules and wire surfaces. Check pending-ability focus, recorded target provenance, and Command replay in directed fixtures before re-recording receipts.
- Always verify recorded `Command` sequences reach the expected decisions before re-recording digests.

## Performance and base-vs-HEAD parity

- Compare uninstrumented release `bench_steps` and `bench_search` (`cargo run --release --locked --manifest-path managym/Cargo.toml --example bench_steps`) against an isolated Loopflow checkout of the base on the same idle host.
- Match Cargo package flags (`-p managym` vs workspace default `fixtures`) so feature unification stays identical across arms, and confirm game digests match byte-for-byte.
- Before trusting local wall time or a local `engine_budget.py compare`, read
  `uptime`: under load, unchanged search code has failed by 50%. Compare
  `/usr/bin/time -l` instructions retired instead.
- To rehearse CI's pairing locally, `git archive <reference>` into
  `.runs/ref`, copy `managym/examples/curated` and both `bench_*.rs` over it,
  build, then `scripts/engine_budget.py sample --candidate … --reference …
  --artifact .runs/budget`.

- For card-data or description changes, seeded games reach few cards. Also
  dump text on both trees: append a temporary `#[test]` to
  `managym/src/agent/ability_description.rs` that writes `effects_description`
  (spells, activations) and `trigger_description` for every
  `default_content_pack().definitions()` row, run it with
  `cargo test -p managym-engine --lib <name>`, diff, and restore the file.

## Card capture

- Run `uv run python -m pytest tests/env/test_card_capture.py` on the rebuilt extension. The fixtures cover tokens that have not yet entered a zone and cards entering from the original sideboard.
- For library shuffles and reordering, add `--lib -E 'test(renewing_a_revealed_library_card)'` to the debug command above. A revealed card that gets a new incarnation must record a Library-to-Library move so `CapturedCards` can validate the history.
- For replay changes, stop a `ScalarCapture` record at an interrupted decision and compare `walk(record, capture_cards=True).cards()` with `captured_cards(env)` at the same decision.

## Viewer event redaction

- Add `--test rules_tests -E 'test(decklist_disclosure)'` to the debug command above. London mulligan redraws and bottoming must retain the move but omit the slot for an opponent who doesn't control that seat.
- For a parity sweep, compare seeded games on branch and base release wheels. Check `state_digest()`, observation JSON with `recent_events` removed, and then the event rows for each seat. The waiting seat's event view is available through `managym._managym._observation_for_player_with_events`.

## Card authoring reference (`docs/engine.md`)

- The snippet test checks JSON shape only. Put changed examples that exist on no
  card into a temporary card at the end of `managym/cards/data/lea.json` and run
  `cargo build -p managym-cards` from `managym/`; the build also validates rows.
  `--test catalog` should then fail only
  `every_admitted_card_is_named_in_its_definition_set_tests`. Restore the file.
- Compare examples that name a card with that card's data: no test does.
