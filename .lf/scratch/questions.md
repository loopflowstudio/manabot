# MTG-767 decisions and assumptions

Headless kickoff choices (reversible, recorded for ship-review):

1. **Keep `Modification::BecomeCreature` alongside `Modification::SetCreatureTypes(vec!["Construct".into()])`.**
   - The Mechanist only targets an artifact token you control (`CardPredicate { token: true, card_type: Some(CardType::Artifact), .. }`), so the target is already an artifact when targeted and at resolution. `BecomeCreature` adds `CardType::Creature` while retaining `Artifact` and any other prior card types (CR 205.1b) without emitting the extra shared-effect `program` tokens that `Modification::AddTypes(vec![CardType::Artifact, CardType::Creature])` attaches.
   - Alternative passed over: switching `BecomeCreature` to `AddTypes(vec![CardType::Artifact, CardType::Creature])` (as `usg.chimeric_staff` does). That only differs if a static effect with an earlier timestamp removes `Artifact` after resolution; the Task brief specifies using `SetCreatureTypes` in `tla.rs`.

2. **Update the Clue test's observation check from `temp_subtypes` to `creature_types`.**
   - Probed `managym/src/flow/layers.rs` and `managym/src/agent/observation.rs`: `SetCreatureTypes` sets `creature_types_set = true` and populates `PermanentData.creature_types = Some(vec!["Construct"])` while intentionally leaving `PermanentData.temp_subtypes` empty (matching `managym/cards/tests/cards/lci.rs:86-87`, `"set, not added"`).
   - Alternative passed over: making `SetCreatureTypes` also push to `added_subtypes` / `temp_subtypes`. That would contradict the established `lci.rs` / `snc.rs` / `emn.rs` contract and change engine layer semantics across all `SetCreatureTypes` cards.

3. **Name the new active conformance and parity receipts `artifact-creature-types` and keep `valakut-other-mountains` frozen.**
   - Follows the exact precedent of `cd80069563` (MTG-768: `valakut-other-mountains`), keeping historical receipts immutable while binding current `ContentPack.content_digest` and match-state hash v42.

4. **Leave `managym/perf/baseline.json` untouched.**
   - Probed `managym/examples/` and `conformance/semantic-kernel-w17-v6/`: `The Mechanist, Aerial Artisan` does not appear in any `bench_search` or `bench_steps` decklist, and those benchmark digests do not hash `ContentPack.content_digest`.

Concept review (plan pass):

5. **`vow.sanguine_statuette` moves with The Mechanist.** Its text ("become a 3/3 Vampire artifact creature") is the same CR 205.1b wording and it used the same `AddSubtypes`. Folding it in costs one line and one test and shares the receipt refresh; leaving it would need a second full refresh later. Because two cards now move, the receipt set is named `artifact-creature-types` for the rule instead of `mechanist-creature-types`. Reversible: drop the vow edit and test to return to the single-card plan.

Implementation used the verifier's optimized dev extension for regeneration,
within the implement step's build scope. The native Rust recorder and the
rebuilt Python extension agreed on the new catalog digest.

The compress pass follows Sanguine Statuette's local `becomes` closure
for The Mechanist. Keeping four ordered modifications gives each ability
one place to declare its target and duration with the same catalog data.

## MTG-740 design choices

Use a three-ply tree, an eight-Command tail, normalized entropy 0.5 and four direct duels. Use the retained opponent policy prior as the likelihood of an observed action so forward belief weights are defined before bottom-up mirror backups. Restrict strength conclusions to the tested frozen checkpoint. The MTG-720 filter and calibrated widths require upstream evidence.

## MTG-740 calibration placement

Keep calibration in the registered owned mini-r2 pool when the worker is occupied. Etude 0.5.3 enforces the USD 15 ceiling with its stored experiment limit. The server requires an explicit records source. The first submission used an empty local records directory after both the server and the experiment’s R2 prefix showed zero runs.

Use the available second slot on the shared L4 for the registered paired CUDA timing. The Mac worker finished the first four-leg block before Etude rejected its table, and the Mac retry is queued behind other studies. Bound the CUDA timing job to one hour. The Etude quote for that window was USD 0.34 under the cumulative USD 15 ceiling. Choose the confirmation placement using admitted timing rows before scoring fresh deals.

Set the shared L4 calibration's per-run maximum to USD 0.50 for the quoted USD 0.34 window. Requesting the entire balance let a rounding change in the launcher's prior cost block admission.

## 2026-12-05 confirmation capacity

Three of 128 confirmation blocks failed on the w64 checkpoint's 512-fact observation capacity. Raising capacity has no supported evaluator path and would change the frozen input contract, so the panel was reported as incomplete and descriptive, with no relaunch (about USD 2.3 and 3.5 hours). If a capacity override is accepted (Task 89f710), rerunning confirmation on a new source would complete the panel.

## MTG-740 sync onto main

Keep the mirror-study tour as the reading order for this branch and retain
main's MTG-767 notes above. Main's card review tour remains in `0fc6299d80`.
Publish the incomplete confirmation as descriptive evidence without rerunning
the frozen study.
