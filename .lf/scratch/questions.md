# MTG-780 kickoff decisions & assumptions

- **Headless design choice (selector + derived follow-up starts vs kitchen-sink start state or per-card table):** A deterministic selector that prefers the card's still-wanted abilities, a lean first start with the card in hand, and at most one follow-up start per origin (battlefield, graveyard, hand against an active opponent) derived from the abilities still wanted. Passed over (a) cramming every token/spell/condition into one start (bloats all 1,843 games and cannot satisfy mutually exclusive states like card-in-graveyard vs card-in-hand) and (b) a large per-card constructed-position table (reserved as a narrow Pass-3 fallback).
- **Keeping `GameStateEdit` and `public_api.json` untouched:** Placing `post_counters: Vec<PermanentCounters>` on internal `conformance::bounded::Start` (executed via a second `game.edit_game_state` batch after `Start.edits` resolves permanent names to IDs) avoids widening the published `GameStateEdit` Python/protocol surface while keeping all invariants and `FailureReceipt` serialization intact.
- **Follow-up command budget (`max_commands / 2`):** Base keeps the full `max_commands` (128 in CI/nightly) so fuzzing depth is never reduced; follow-up scenarios run only when rated abilities remain unreached and use `max_commands / 2` (64 in nightly, 0 when `--max-commands 1`), keeping `--max-commands 1` smoke tests and `coverage_watchdog_writes_completed_cases_and_the_stopped_card` working unchanged while holding total nightly runtime far below 60 minutes.
- **Receipts replay their tape (concept review):** every receipt, fuzz included, replays from `action_tape` instead of regenerating choices from `choice_seed`. The selector is code that will keep changing under an unchanged `content_digest`; a serialized `ChoicePolicy` would make old receipts drift without the bug moving. This drops the planned `policy` field, `ChoicePolicy` and `CoverageFocus`; `Start.post_counters` (defaulted, skipped when empty) is the only receipt addition. Assumption taken headless: losing the replay-time check that the uniform choice stream regenerates identically is acceptable, since the sweep's determinism test covers it. Reversible.
- **Three origins instead of seven named scenarios (concept review):** battlefield needs (counters, combat, day/night, meld) compose into one start, so a card plays at most four games instead of eight.
- **Standard sets scope:** Uses the same five Standard sets measured in #785 (`vow,fra,hob,tla,fdn`, reprints included via `ContentPack::cards_printed_in`) alongside `--sets all` for direct apples-to-apples before/after comparison.
- **Replaced leftover MTG-227 scratch files:** `.lf/scratch/plan.md` and `.lf/scratch/questions.md` on `main` contained MTG-227's completed notes; replaced them with MTG-780's kickoff plan and decisions.
- **Sync onto main:** Keep the root questions scoped to MTG-780, alongside its plan. MTG-740's experiment decisions remain in main at `617131ca72`. The incoming search study does not change the ability sweep or its receipts.
- **A support spell may also be the card under test.** Remove matching nonbasic fixture copies from both seats, keeping the explicit copy under test. The first CLI regression run counted two resolutions for Lightning Bolt because the opponent also started with one. Keep the existing 1/1 assertion to catch future collisions.
- **No early support casts.** Put the player's support spells below pass until the card under test is on the battlefield. The neutral tier otherwise spent the extra spells before they could feed the wanted triggers. The insets compete with the main face in Pass 1; the follow-up start owns the remaining alternate face or cast route.
- **Pass while a wanted key is on the stack.** Chimeric Staff stacked the same activation 100 times in the first full probe without giving it a chance to resolve. Ask the sink which queued programs are still wanted and pass priority before making another activation.

- **Sync onto prepare-spell copy fix:** Keep the four root review and planning files scoped to MTG-780. MTG-764's versions remain in main at `53d535a912`, and its engine and consumer changes merge unchanged. Neither side changes the catalog or adds checked-in conformance receipts.

- **Battlefield follow-ups protect the subject unless the wanted trigger needs interaction.** The Felidar Sovereign witness held exactly 40 life but the opponent bounced it in the first main phase. Keep both seats' spell fixtures, but rank other legal targets higher for the battlefield origin unless a wanted trigger needs targeting, damage, death or departure. The active-opponent hand start still aims spells at the subject. A printed life floor above 20 gets ten points of headroom for combat before the first upkeep. An exact comparison does not get a cushion.
- **Stage the earliest missing Saga chapter.** Start one lore counter below the earliest wanted chapter and let ordinary main phases add the counters. A fixed two-counter fixture would skip unresolved Chapters I and II.
- **A wanted back face still starts from the legal front-face route.** Esper Origins must flash back from the graveyard to become a Saga. An Aura like Radiant Grace should start in hand so it can choose its attachment, rather than being quietly placed unattached on the battlefield.

- **Sync onto Earthbend return regressions:** Keep the four conflicted root review and planning files scoped to MTG-780. MTG-228’s versions remain in main at `0ceae02f9d`. Its rules tests and shared QA notes merge unchanged. Neither side changes the catalog or introduces checked-in conformance receipts in this sync.

- **Spend the follow-up on the wanted event.** Keep the first game's richer
  play. When a follow-up only needs a turn boundary, take quiet priority and
  combat choices. When it needs targeting, save a legal opposing spell until
  the source is in play. Use printed trigger predicates to spend matching
  lands rather than add a second start or per-card overrides.

- **Replay checks the next decision only within the original command cap.**
  Recording never checked beyond that cap. Preserve schema-v3 `failing_step`
  values, which keep the last recorded action's index for a pre-action
  failure, so existing receipts still compare without a migration.

- For compression, keep the seeded action ranks and the printed slot order.
  Use the two saved PR scopes to compare the reports before and after the cut.
  The active graph is `code` and the slice changes only the conformance harness
  and its documentation, so the card-batch handoff does not apply.

- **Sync onto Layer 6 keyword timestamps:** Keep the root review pages, tour
  and planning notes scoped to MTG-780. The separate MTG-240 versions remain
  in main at `61d16faed1`, and its engine changes, shared QA notes and
  screenshot merge unchanged. Neither side changes the catalog or checked-in
  conformance receipts.

- **Installed-wheel CI repair:** Wait for History to show the recorded game
  before loading Watch. Keep the strict request-error check. The Academy
  sources are unchanged by this sync, so use the failed head's macOS wheel
  for the local browser proof instead of rebuilding the engine.
