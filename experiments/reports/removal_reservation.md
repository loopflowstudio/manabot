# Reserving colored mana for held removal

Does preserving a payment for one held instant recover enough wins to choose plain hold over immediate removal? Compare immediate, MTG-672 plain hold, and the same hold with reservation against the sampled float32 w160l8 checkpoint at update 2000. Match the three arms at zero additional learner decisions and equal completed deals. The strongest confound is the cost of passing development. Restoring a later cast can leave a worse board position and cost the game. Score 160 fresh closed-deck TLA deals in four crossed legs per arm, with matched checkpoint RNG, verified replays, and a local rental cap of USD 0.

**Prediction.** Reservation gains at least 1 percentage point over plain hold, restores at least one documented intended-window cast, and remains below immediate on game score. An upper paired 95% bound below +1 point refutes the predicted gain. A nonnegative point estimate against immediate refutes the predicted ordering.

## Decision and coverage

Use the three selectors against the same MLX opponent. It comes from training seed 40902, run `tla_trophies_colab_500k_v2/w160l8@40902`, raw update 2000. There are no new independent training seeds. The inference concerns this matchup. Use the optimized managym build from `fa10a14087731f95c33461eb52d008405a8385ff` for every arm, including both shared valuation fixes and the first-64 offer limit. MTG-672's original finding remains available in [PR 717](https://github.com/loopflowstudio/manabot/pull/717).

Use the old four training pairs and old held-out pairs only for diagnosis. Freeze the implementation before confirmation. In the same digest-verified, playable TLA holdout order, MTG-672 used pool positions 0–319. Use positions 320–639, adjacent pairs, seeds 41060–41219. Each arm plays 640 games. Compare like deal and leg, verify four distinct legs, equal checkpoint sampling seeds and completed replays in all three arms before computing differences. Give wins, draws, losses and half-point game scores. Use shared 10,000 bootstrap resamples of whole deals (seed 529) for reserve minus hold, reserve minus immediate, and hold minus immediate. Report missing or invalid deals and withhold a decision if the schedule is incomplete.

Prefer reservation only if both lower paired 95% bounds against the alternatives exceed zero, reserve gains at least 1 point over hold, and at least one restored cast passes the replay check below. Require at least 90% of plain hold's end-to-end games per second and report mean and p99 selector wall time and maximum thread CPU time. If plain hold alone clears a positive lower bound against immediate and reserve does not clear its bar, favor plain hold. Otherwise retain immediate. Selecting a production default would also require checking the shared valuation fixes against the shipped heuristic.

## Tactical positions and evidence

- A hold starts with a worthy opposing creature, a closed plain-hold window and a legal cast of that hand copy among the first 64 offers. For a deliberate hold, verify on the same position that immediate would choose the removal and plain hold chooses another action. Record the copy, turn, step, offers and chosen spend. Repeated passes on the same copy do not start independent observations.
- Link a spell or activation to the **actual permanents tapped during its payment**. At a later opposing attackers, blockers, first-strike or end-step window, require a worthy target, the same unspent copy, and no legal cast. On a detached position untap only the still-tapped sources from the intervening payment. Count a mana-caused miss only if this restores the offer. A changed target, a dead target, an expired pool and a copy left in hand are distinct observations.
- For restoration, start at the first common decision where reservation declines a spend. Compare the matched hold and reserve continuations through the next own untap or game end. Record whether hold has a confirmed mana-caused miss and reserve actually casts that copy in an eligible window. Report eligible copies, confirmed misses, casts, restored casts and outcome differences on affected legs alongside all-game outcomes. Treat later unrelated trajectory differences separately.
- Count each refused development play by kind, including Clue and equip activations. At the next own untap (or game end), count abandoned reservations with a refused play, an unused copy and remaining untapped sources. Report the lost opportunity even if the game was won. Link examples of both surplus spending and stranded removal to observed source identities and colors.

The treatment reranks useful offers with the frozen plain-hold selector after excluding a competing spend that would strand the best pending removal. It asks the native payer which sources a spend would use, applies those taps to a detached position, and asks whether the same removal copy still has a legal cast. This allows interchangeable payments. Recompute at each priority. A lost target or open cast window releases the reservation. The treatment defers to plain hold for stack responses, potential lethal attacks, lethal face damage and costs without a fixed visible payment preview. It also defers when mana is already floating, so a pool that expires before the intended window cannot establish a reservation. Report this scope when interpreting tactical coverage.

## Diagnosis on MTG-672 replays

Replaying all 16 plain-hold legs from the four old training deals identified 32 deliberate hold episodes. Seven episodes in six legs had a later eligible window where restoring only sources used by an intervening payment restored the legal cast. Five episodes lost their worthy target. The seven cases establish that spending can strand removal; they do not measure how many games reservation wins or how often the shortage is specifically colored.

On deal 1492900, leg 1, plain hold kept Lightning Strike (copy 34) at expanded replay boundary 213. Fire Sages used Swamp 117 and Mountain 119 at boundary 231 in the second main of turn 9. Both changed from untapped to tapped during payment, matching the production witness. At the opposing turn-10 end step, boundary 280, Lightning Strike had a worthy target and no cast offer. Restoring those two sources brought the offer back. On turn 11 of the same leg a Fire Sages **activation** spent Swamp 117 and Mountains 119 and 159 before another missed Lightning Strike window at declared attackers.

In constructed first-main positions, Gray Ogre and Lightning Strike faced a worthy opposing Ogre. With five available lands and only one red source, reserve passed the Ogre. With a second Mountain it cast the Ogre, spending Forest, Island and Mountain and leaving Forest and Mountain ready. Replacing the second Mountain with Swiftwater Cliffs allowed the same cast and left the flexible red source ready. With Goldvein Pick, the reserve passed equip on Mountain and Forest, paid equip from an Island with surplus sources, and allowed equip on two lands once the opposing target was gone. In a direct check of the Clue activation offer, it allowed the draw from four lands, paying Forest and Island and retaining Mountain and Forest. With only Mountain and Forest it rejected the same offer.

With the opponent at 3 life, the selector kept the native Lightning Strike play while holding Lost Days. Facing lethal from an opposing Ogre at 2 life, it allowed development of a blocker. These checks used the acting player's visible position.

A local Etude rehearsal on old pair 0 (deal 40900) finished all 12 legs across the three arms. Each leg had a verified replay and matching checkpoint seeds across arms. Etude stored 3,078 selector latencies and the tactical rows, including three refused spends. The full-panel reducer rejected this single pair as incomplete. Confirmation starts with pair 160.

## Local execution

The selector functions are private to the MTG-672 scoring revision. Use its optimized extension in this checkout. The original held-out receipts identify the retained Mac binary as `1290110cdb6c2797ff17614660df9090e5f057c92d97ceba984dc182fab53164`. To reproduce on an Apple silicon Mac, build from the frozen tree and extract the extension into the active Python package.

```sh
uv sync --locked --python 3.13 --extra play --extra artifacts --extra reports --extra evaluation --extra mlx
frozen=$(mktemp -d)
git archive fa10a14087731f95c33461eb52d008405a8385ff | tar -x -C "$frozen"
uv run --no-sync maturin build --release --locked --features python \
  --interpreter "$PWD/.venv/bin/python" --manifest-path "$frozen/managym/Cargo.toml" --out "$frozen/wheels"
unzip -jo "$frozen"/wheels/*.whl 'managym/_managym*.so' -d managym

doppler run -p manabot -c prd -- uv run --no-sync python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
export ETUDE_TRACK_DIR="$PWD/.runs/mtg674/confirmation"
export ETUDE_OUTPUT_DIR="$PWD/.runs/mtg674/evidence"
mkdir -p "$ETUDE_OUTPUT_DIR" "$ETUDE_TRACK_DIR"
doppler run -p manabot -c prd -- uv run --no-sync etude eval experiments/removal_reservation.py
```

The game rows retain the checkpoint seed, canonical replay digest and compressed replay blob for each leg. The tactics table links the announced spend to observed taps and to the later restored offer. Match the reserve arm's first refused spend to the hold arm by deal, leg and identical action-prefix hash. Follow the copy in the two replay blobs through the next own untap. The decisions table indexes the competing offers. The cost and latency tables retain elapsed arena time and the selector latency distribution in microseconds. Compute the paired scores with `paired_outcomes(Path(os.environ["ETUDE_TRACK_DIR"]))` from the experiment module.

## Confirmation run

Etude run `removal_reservation/removal-reservation-d74799d311ac` used commit `d3c5d576fe9c3dfe38b275e655161457a372f6a8`. It ran on the local Mac with one Metal worker. Rental cost was USD 0. Local `etude eval` uses no launcher or rented machine.

2026-12-03 — The first invocation stopped before a run was created because the local environment lacked the R2 client. Installing the repository-locked `boto3` let the same invocation read the declared checkpoint.

All 480 matches finished. Each arm completed the four seat/deck crossings on all 160 closed-deck deals, seeds 41060–41219. The native receipts and Etude rows agreed on checkpoint sampling seed, score and replay for all 1,920 games. There were zero failed, missing, truncated or replay-mismatched games. The sampler checked finite legal logits on all 200,769 checkpoint decisions. The arena recorded 239,498 heuristic decisions and zero dropped actions.

| Selector | Wins | Draws | Losses | Game score | Arena games/s | Mean selector µs | p99 selector µs¹ | Max selector CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Immediate | 216 | 0 | 424 | 33.75% | 0.762 | 9.74 | 39 | 0.203 |
| Plain hold | 204 | 0 | 436 | 31.88% | 0.736 | 9.72 | 39 | 0.230 |
| Reservation | 218 | 0 | 422 | 34.06% | 0.739 | 33.39 | 149 | 10.273 |

¹ Wall-time percentiles use the pooled selector calls, binned down to whole microseconds. Arena throughput includes play and replay verification. The separate tactical audit runs after that timer.

Reservation gained 2.19 percentage points over plain hold (paired 95% interval 0.00 to +4.38). It also scored 0.31 points above immediate (−2.34 to +2.97), refuting the predicted ordering on the point estimate. Plain hold scored 1.88 points below immediate (−4.53 to +0.78). Reservation achieved 100.5% of plain hold's game throughput. The frozen decision rule retains immediate for this matchup.

One restored cast occurred on deal 41066, leg 3. At their first divergence, replay boundary 105, plain hold activated Fire Sages in the first main phase of turn 5, tapping Mountains 116, 120 and 126. On the opposing turn-6 end step, Lightning Strike (copy 9) had a worthy target. Restoring the tapped sources brought back its cast offer at boundary 157. Reservation declined the activation and cast the same copy at that end step, at boundary 150, using Mountains 116 and 120. Both arms lost the game.

The published archive contains the Etude store in `confirmation/` and native game and replay receipts in `evidence/`. These commands restore both directories in a fresh checkout.

```sh
doppler run -p manabot -c prd -- uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg674/confirmation.tar.gz
mkdir -p .runs/mtg674
tar -xzf experiments/data/mtg674/confirmation.tar.gz -C .runs/mtg674
```
