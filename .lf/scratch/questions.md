# MTG-631 decisions and assumptions

Headless kickoff choices (reversible, recorded for review):

1. **Preserve live-source focus IDs and fall back to the live resolving stack row only when the source is not visible (`MTG-359`).**
   - `managym/AGENTS.md` specifies that a live resolution payment focuses the permanent's `object_id` (not its `permanent.id`), and existing observations, heuristics, and conformance receipts rely on `observed_object_id(source)` when the source is visible.
   - Probing `observation_encoder.rs` confirmed `VisibleObjects::reference(object, viewer).object.is_some()` matches `object_coordinates` membership across every visible zone (including sideboard candidates, manifested/face-down permanents, stack spells, and revealed cards). When that check is `None` (sacrificed Food/token, departed manifest, card in a hidden zone, or unplaced token entrant), falling back to the innermost live `FrameCompletion::Ability(stack_id)` / `FrameCompletion::Spell` in `resolution_continuation()` names a live visible stack row in `obs.stack_objects`, and falls back to empty focus `[]` for off-stack frames (e.g. sacrificed mana-ability suffix).
   - Alternative passed over: switching every resolving-ability focus to `stack_object_id` even while the source permanent is still on the battlefield. That would violate `managym/AGENTS.md` and churn existing digests and heuristic lookups.
   - Alternative passed over: adding a synthetic departed-object row to `agent_cards`/`opponent_cards`. Unnecessary now that `879aee0a37` keeps resolving abilities live on the stack until completion.

2. **Keep `ObjectLki` serialization and the canonical state hash contract version unchanged (`MTG-354`).**
   - Code inspection and a live Rust probe on `main` (`61d16faed1`) confirmed `ObjectLki` already carries `battlefield: Arc<BattlefieldFacts>` (`name`, `types`, `subtypes`, `supertypes`, `colors`, `mana_value`, `token`, `face_down`, etc.) and `copiable: Option<Arc<CopiableValues>>`, and `CanonicalMatchState.object_lki` already serializes both.
   - Probe fact: copying Gray Ogre with and without `CopyException::AddSubtypes(["Lesson"])` and moving both to the graveyard already yields `lki0 != lki1`, `hash0 != hash1`, `subtypes = ["Ogre"]` vs `["Ogre", "Lesson"]`, and `source_face` subtypes `Some(["Ogre"])` vs `Some(["Ogre", "Lesson"])`.
   - Two real residual gaps remain and are fixed here: (a) `Game::object_mana_value` (`resolution.rs:5178`) panics with `"retired entry appearance"` via `entry_object` on stale `ObjectId`s (and `target_mana_value` ignores `departed_permanent_lki`); (b) `proposed_event.rs:1515` snapshots departing permanents with `copiable: None` and `retire_permanent` fills `copiable` mid-batch after earlier batch members may have ended Layer-1 copy effects.
   - Alternative passed over: populating `copiable` inside `snapshot_current_permanent` for all trigger sources. That would add `retain_copiable_values` work to non-departing battlefield trigger snapshots; a dedicated `snapshot_departing_permanent` keeps the cost identical to today while capturing pre-batch state cleanly.

3. **Keep `MTG-387` scoped to verification and directed TLA regression coverage (plus the shared `object_mana_value` / `target_mana_value` hardening).**
   - `git blame` confirmed `Observation::stack_target_data` (`observation.rs:2269`) was already changed to `game.state.object(object).ok()?.id.0 as i32` in commit `2ae692ac787`, and every other projection (`Scene::target`, `VisibleObjects::target`, `DecisionContext`, `PolicyHistory`, `DecisionMemory`, `PresentationLines`, `PublicFacts`) handles departed graveyard targets safely.
   - No directed Boiling Rock Rioter regression test exists yet in `managym/cards/tests/cards/tla.rs`; Pass 3 adds it and exercises `Observation`, v11 encoding, Scene projection, and CR 608.2b fizzling together.

4. **Elemental sweep probe fact (`MTG-359`):**
   - A probe of 80 Elemental heuristic + 30% random games (`14,809` observations across all 10 `elemental-world-v2` decks) recorded `bad_space_focus=0, bad_action_focus=0` on `main` (most Elemental `ChooseMode` lines since `2ae692ac787` either focus a live card/permanent or empty focus), while code inspection confirmed `decision.rs:2300-2304`, `observation.rs:2844-2939`, and entry-choice arms still emit unmatched `PublicId`s whenever a sacrificed token / departed manifest / hidden card / token entrant is focused. Pass 1 fixes all of those sites, locks them down with directed sacrificed-Food and departed-source witnesses, and adds the Elemental sweep regression guard.

Plan review (concept-review, before code):

5. **Focus has two meanings after this change; the single-meaning version needs a policy-input decision.**
   - With the fallback, focus reads "the source while the chooser sees it, otherwise the resolving ability's stack row". Scene keeps these apart: a source reference plus a separate `AnswerLabel::Ability` edge to the resolving ability on every such prompt (`scene/execution.rs:26`). v11 would match Scene by listing the ability row beside the source on every resolving decision.
   - That changes focus, observation digests and what frozen checkpoints read for every mid-resolution decision, against `managym/AGENTS.md` ("a resolution payment's focus is the permanent's `object_id`"). It needs a person's approval as a pilot break, so this Task takes the compatible subset. Reversible: focus contents are not a schema.
   - Assumption taken: keep the fallback-only form.

6. **Corrections to choices 1 and 2 above.**
   - Choice 1: the fallback reads `FrameCompletion::Ability` only. A resolving spell is its own visible frame source, so the `FrameCompletion::Spell` arm had no reachable case. The viewer is always `decision_controller(decision.player())`; `suspended_decision_action_space` has no other viewer to offer.
   - Choice 2: `target_mana_value` stays as it is (a departed target is rejected before its mana value is read). `object_mana_value` becomes total and the cascade arm, which already hand-writes the same LKI chain, collapses onto it. The pre-batch `copiable` capture needs a named effect that ends a copy mid-batch before the PR claims a CR 603.10a behavior fix.

7. **Sync onto main.** Keep the root plan, questions, and concept-review pages scoped to MTG-631. The MTG-780 versions remain on main at `ca2349014f67`; its ability coverage changes and sweep report merge unchanged. Neither side changes the catalog or adds checked-in conformance receipts.

8. **Pass 1 focus verification (`54652bccee`, base `149fb7ab0f82ffd41e89b68aa3f6bdcb57f8112a`).**
   - The preceding sync merged the ability sweep and preserved the plan and docs. There were no preceding implementation results.
   - The first Food fixture resolved directly and still saw the token's graveyard successor under the same public ID. Use real priority passes to let state-based actions remove it before the stacked ability resolves. The off-stack mana suffix can ask before those actions. Always test the exact source's visibility rather than finding any current row with its public ID.
   - Five directed debug tests passed in 0.21 s (1m 07s including build), including the Elemental heuristic parity game checked against v11 coordinates for up to 256 decisions. Six existing observation, encoder, Scene and exact-restore tests passed in 0.08 s. `cargo fmt --manifest-path managym/Cargo.toml --all -- --check` and `uv run --no-sync python scripts/public_api.py check` passed.
   - `semantic_conformance_tests` passed `compiled_elemental_tapes_preserve_seeded_replay_and_exact_clone_isolation` in 0.34 s (34.46 s to build), `frozen_ur_vs_gw_5eed` in 0.10 s, and `frozen_sacrifice_162` in 0.11 s. Both frozen digests still match.
   - `uv run --no-sync python scripts/verify_plan.py run --base 149fb7ab0f82ffd41e89b68aa3f6bdcb57f8112a` stopped at setup in 0.04 s because the checkout has neither Maturin nor pytest. The preview also selects all card roots. No verifier receipt. Leave the broad gate to CI and keep the focused target and digest checks in Pass 3.

9. **Pass 2 fixture and build choices (base `332372256db3900f3c6b8b7f2803bc28f33ee292`).**
   - No catalog card currently uses `BecomeCopy` with a source-bound duration. Use a constructed `Effect::BecomeCopy` with `WhileSourceOnBattlefield`, followed by one destruction batch with the duration source first. This drives the real resolution, effect expiry and departed copy paths without adding a card.
   - A quiet token removal leaves the removed generation as the slot's latest. After a live miss, check exact-object LKI before the entrant fallback. No changes to zone identity or token removal are needed.
   - Four new tests failed on the baseline in 40.29 s including build. Three hit `retired entry appearance`. The simultaneous case kept Lesson in battlefield facts but lost it from the copiable values.
   - Seven focused `managym-engine --lib` tests passed on the committed Rust in 0.10 s (59.70 s including build), including a quiet `MovePermanent` on a temporarily copied Spirit. Before that last quiet-token adjustment, nine unchanged `managym-cards --test a_c` cascade tests passed in 0.06 s (39.55 s including build). Pair the countered-cascade check with the new Rioter test in Pass 3.
   - Rust formatting and `uv run --no-sync python scripts/public_api.py check` passed. `uv run --no-sync python scripts/verify_plan.py run --base 332372256db3900f3c6b8b7f2803bc28f33ee292` stopped at setup after 0.24 s again because Maturin and pytest are absent. No verifier receipt. Leave the broad verifier to CI. Builds ran serially with one Cargo job after the shared-host load report.

10. **Sync onto main at `7ecaa35f17`.** Keep the four conflicted scratch files scoped to MTG-631. MTG-711's scratch versions remain in the incoming commit, and its engine, catalog and new evidence merge unchanged. MTG-631 introduces no conformance receipts to retire.

11. **Pass 3 projection boundary (base `ce8b4719ad3514da7b07656af06744357be91570`).** Keep existing target clauses. The stack observation drops the stale card target, v11 keeps a clause with a zero reference, and Scene binds an anonymous node rather than following the card into exile. Since Scene is private to the engine, its fixture projects one pending Rioter activation before and after a directed exile. The card test drives both activations and asserts the real illegal-target outcome. No runtime or public API change is needed.
    - `cargo check --locked -p managym-cards` passed in 7.54 s. The two card roots `tla` and `a_c` passed five focused tests in 8.44 s including build, covering the new Rioter witness, its three existing card tests, and the countered cascade.
    - Nine engine-lib focus, heuristic parity and LKI witnesses passed in the first 41.57 s command. The Scene fixture then passed in 42.79 s including rebuild, after selecting the target binding from the stack node and asserting the layout's blank optional card frame when enabled.
    - Seven focused checks in `rules_tests`, `match_state_hash_tests` and `semantic_conformance_tests` passed in 44.30 s including build. Both existing frozen receipts (`frozen_sacrifice_162` and `frozen_ur_vs_gw_5eed`) still match. Rust formatting and `git diff --check` passed.
    - `uv run --no-sync python scripts/verify_plan.py run --base ce8b4719ad3514da7b07656af06744357be91570` stopped at setup in 0.24 s because Maturin and pytest are absent. There is no verifier receipt. The local public API command cannot import the synced Python code against the checkout's stale extension, which lacks `combat_damage_source`. The API stub, snapshot and protocol files are unchanged. Defer the native Python rebuild and checks, broad verifier and release Engine Budget comparison to CI. No benchmark baseline was changed.

12. **Compress.** Keep the existing raw focus IDs. Once a choice is published,
    use its chooser for all focus reads, including the public choice captured
    in the other seat's decision memory. Each projection can then reuse one
    `VisibleObjects` view across the offers it inspects.
    The final debug nextest run passed all 21 selected tests, including the
    player-control, exposure, nested-cast, Food, Rioter and departed mana-value
    cases and both frozen replay digests. Build 50.11 s, tests 0.562 s.

13. **Publish review.** `lf sync` left the branch cleanly based on `main`
    at `7ecaa35f17`. No engine or card edits were needed. Two focused debug
    nextest runs passed 122 tests, including both frozen replay digests, the
    departed manifest, countered cascade, and all 104 card observability
    tests. The branch's debug QA wheel matches the reviewed engine sources.
    Against that wheel, 75 Python tests passed for the public API, fixed-seat
    observations, named layout, native observation contract, and opponent
    decision memory. `scripts/public_api.py check` and Rust formatting
    also passed. Leave the full suites and release Engine Budget to CI.

14. **Ship-review pass 1 (headless, PR #799 run `47568481830` at `caa00be892`).**
    - `Engine Budget` passed (`steps throughput` 29,188.6/s vs 30,341.1/s ref = -3.8%, matching `main`'s -3.9% from PR #787; `search total` 74.254 s vs 71.554 s = +3.8%; `search worst reply` 1.745 s vs 1.693 s = +3.1%; all 6 digests identical).
    - Filed grouped follow-up Task `MTG-789` (`engine` wave) covering `questions.md` 5 and deferred finding 2 (single-meaning resolving-ability focus + unifying `ChooseTrigger` / `OrderReplacement` raw `action_focus` IDs). Dropped deferred findings 1, 3, and 4.
    - Iterating back to build (Pass 4 in `plan.md`) to repair the four CI failures exposed by run `47568481830`: `lea::cr_707_8a_token_created_as_clone_cannot_acquire_a_second_face_at_entry`, `test_entry_order_bindings_commit_both_copies_together`, `frozen_elemental_163` (exact `final_state_hash` preserved, trace moved on departed-source focus), and `test_restored_retarget_assignment_binds_viewer_frames` (Teach by Example delayed-trigger focus moved in `native-decision-context-v1` `frame_hash`). Keeping empty focus `[]` for unplaced token entrants (recorded as open question Q1 on `ship-review.page.html`).

15. **Pass 4 CI repair (`035522e980`, base `6f912b207c`).**
    - Keep raw focus empty for unplaced tokens. The Clone Legion witness
      still proves that the token cannot acquire a second face. The Scene
      witness still binds two distinct unplaced Voice of All nodes and
      verifies simultaneous entry with both chosen colors.
    - Record a new named receipt within the same corpus. The manifest,
      schema, catalog and Phase matrix did not change, and the prior
      Final Fantasy receipt stays byte-identical. The merge-base and
      candidate trace probes in `.cache/mtg631-pass4/` differ only in the
      action-space digest after command 76. Eyetwitch’s Learn focus moves
      from source ID 11 to stack ability ID 146. The frozen case retains
      all 120 commands, state checkpoints, event boundaries and outcome.
      Staged `semantic_conformance record` regenerated 14 cases with 2,810
      commands and 15 Phase rows. Only the `elemental-163` trace hash moved
      (`39201c07` to `72b0ec49`).
    - Both Retarget orderings retain identical payloads except for the
      keep offer's focus. The raw action-space focus and that offer both
      move from the departed Teach by Example (154) to its delayed trigger
      (377). The retained frame hash moves from `fbc61b26` to `eb558b8d`.
    - `uv run --no-sync python scripts/verify_plan.py run --base
      6f912b207c7ca1a9c0ec6e6237dee25c369fd6ad` passed in 217.971 s.
      The verifier ran 462 debug Rust tests, rebuilt the CPython 3.13 dev
      wheel, and passed 369 Python tests. Receipt at `.cache/verify-plan.json`.
      The catalog check, Rust formatting and `git diff --check` also passed.
      Full CI on the corrected PR head is left to delivery.

16. Keep the Voice of All color-prompt check local to the two unplaced
    token copies. Other entry prompts can focus a visible card.
    The focused Scene test passed both entrant orders and both color orders.

17. **Ship-review pass 2 (headless, PR #799 run `47572018298` at `ff3906f2a4` → advance to delivery).**
    - Zero engine source bytes changed since pass 1 (`git diff 039b306943..HEAD -- managym/src managym/state managym/cards/src` is empty). Pass 4 (`035522e980`) and compress (`f896fd83a1`) repaired all four CI failures; concept review pass 2 (`a558c30a01`) confirmed one focus owner with no blockers; QA pass 2 (`0901129406`) walked the two-activation Boiling Rock Rioter scenario end-to-end and recorded the setup in `.lf/qa/engine.md`.
    - Full CI run `47572018298` on `ff3906f2a4` passed all 19 jobs (`Tests Result`, `Rust Tests`, `Integration (model)`, `Integration (sim)`, `Engine Budget`, etc.). `Engine Budget` passed (`steps throughput` 28,982.3/s vs 29,981.0/s ref = -3.3%, slightly ahead of `main`'s -3.9%; `search total` 74.991 s vs 71.869 s = +4.3%; `search worst reply` 1.757 s vs 1.706 s = +3.0%; all 6 digests identical).
    - `Release packages` run `47572018248` passed `preflight` and 3 of 4 package cells; `package (3.12, ubuntu-latest, x86_64)` failed in 7 s on a transient GitHub API 5xx in `astral-sh/setup-uv`, which delivery's publish/re-run will clear.
    - No new follow-up Tasks needed (`MTG-789` remains unstarted in `engine` wave; remaining notes dropped). Open questions Q1 and Q2 stay on `ship-review.page.html`.

18. **Sync onto `bc31efaaa8` (`origin/main`).** Keep the nine root scratch
    files scoped to MTG-631. The MTG-601 versions remain in the incoming
    commit. Its target-slot and resolution changes combined with this
    branch's viewer focus, departed-source reads and Rioter regression
    without source conflicts.
