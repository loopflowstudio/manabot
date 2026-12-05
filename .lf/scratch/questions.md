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

MTG-756 uses two split plies, a four-of-sixteen-world probe, the MTG-720 full tree's 114-Command confirmation allocation, and 24 fresh four-leg deals. The preregistration freezes the contrasts and cost matching before scoring.

MTG-756 uses Etude 0.5.3 for admission and the repository lock for execution. For the first width-64 submission, the scoped R2 prefix and the shared launcher's full run list were both empty. The client used an empty local records directory for that verified state, avoiding the unrelated experiments in the named bucket.

MTG-756 resume (2026-12-05 14:30 UTC): calibration `evals-7a3e01cc60e2` and the seed-40931 mirror-backup retry `evals-e865289d38c8-2` are queued behind other experiments on shared mini-r2. When calibration finishes, run `.cache/mtg756/timing.py` on it, pick the S2 world count whose mean-time ratio to loose is inside [0.90, 1.10] (closest, less work on ties), then queue `JACE_PHASE=confirmation JACE_OPPONENT=loose JACE_WORLDS=<n>` from a committed revision. Queue with `--source .cache/mtg756/retry-source` because the full records dir triggers `tournament_conflict` against the failed screen. The local .venv was emptied at 14:10 UTC and rebuilt with `uv sync --locked --extra artifacts --extra evaluation --extra mlx --extra dev`.

MTG-756 review-and-publish treats the timings and four-deal screens as a reviewable report, not a finished strength comparison. Calibration and the diagnostic retry were still queued at review. Leave the decision to iterate at experiment-review and preserve the frozen study settings.

MTG-756 L4 placement (2026-12-05 16:21 UTC). Use the frozen loose-flat opponent for the champion replication as well as width 64. Treat the request for open slots as permission to share existing Colab L4s within the USD 20 ceiling. At `a95282eee5`, Etude 0.5.3 quoted a new rental for each width, with no price until assignment. The third listed Colab machine, `3ae718653764`, was still starting with an unobserved CU rate. Resume with a fresh quote and the live experiment run list. CUDA calibration must supply each width's match before fresh confirmation on the same L4 hardware.

MTG-756 publication review preserves the frozen runs and publishes the incomplete strength report for experiment-review. `etude status --experiment jace_vs_manabot_search` still showed width-64 calibration and the diagnostic retry queued, with no CUDA calibration admitted. No new run was started for publication.

MTG-756 G4 placement (2026-12-05). Use the existing USD 20 experiment limit and the shared `colab-g4-s8` template. Use one Etude worker, one native search thread on the selected S2 and flat arms, and one Torch CPU thread. Allow four hours for calibration and up to sixteen for confirmation. Select each width's world count from its own G4 timing on deals 28–31 before submitting any fresh outcomes. The MLX calibration supplies an independent timing measurement.

MTG-756 fresh G4 confirmation (2026-12-05). Both widths independently selected one-world S2 and 32-world loose flat on host cadbcc95923b. The committed report contains the calibration ratios and freezes. Resume existing Etude IDs evals-f933d05929ba (width 64, five pairings × 24 deals) and evals-80d79eed443f (width 384, one pairing × 24). Each Etude match here is a four-leg deal. For a terminal run use .cache/mtg756/collect.py RUN --archive, check_run.py RUN and confirm.py RUN, all through uv. Publish the verified zip with manabot.data before committing its manifest entry. Use Etude’s run cost and do not terminate the shared G4 while it serves other experiments.

The G4 champion's direct-only 24 deal blocks use a four-hour retry window. The 16-hour window was sized for width 64's five pairings and the priced retry quote said the champion's job dollars did not cover those hours. Wait for a quote on colab-g4-s8-1fbbb017ce74 before retrying. The failed placement on the second G4 produced zero Commands.

MTG-756 recovery (2026-12-05 22:42 UTC). Width 384's correctly placed confirmation is evals-80d79eed443f-2; the unsuffixed attempt played zero games. The launcher mini-heart dropped off the tailnet at 21:27 UTC. By 22:42 both stored G4 endpoints were absent from the Colab provider's assignment list, and neither running attempt delivered a terminal receipt. The published partial zips have 54/120 width-64 blocks and 17/24 width-384 blocks, with exact missing deal indices in the report. Once Etude is reachable, reconcile both run IDs, any later deliveries, rental end states and cumulative spend before launching anything. If replacement hardware is needed, establish the width-specific match there before scoring missing seats. The last verified limit read was approximately USD 18.10 committed of USD 20, including active job commitments; it was not a settled bill.
