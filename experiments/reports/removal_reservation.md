# Reserving colored mana for held removal

## Question

Does preserving a payment for one held instant recover enough wins to choose plain hold over immediate removal? Compare immediate, MTG-672 plain hold, and the same hold with reservation against the sampled float32 w160l8 checkpoint at update 2000. Match the three arms at zero additional learner decisions and equal completed deals. The strongest confound is the cost of passing development. Restoring a later cast can leave a worse board position and cost the game. Score 160 fresh closed-deck TLA deals in four crossed legs per arm, with matched checkpoint RNG, verified replays, and a local rental cap of USD 0.

**Prediction.** Reservation gains at least 1 percentage point over plain hold, restores at least one documented intended-window cast, and remains below immediate on game score. An upper paired 95% bound below +1 point refutes the predicted gain. A nonnegative point estimate against immediate refutes the predicted ordering.

**Short answer.** Reserving mana repairs plain hold's self-inflicted stranding—cutting confirmed mana-caused misses by 82.5% and recovering **+2.19 percentage points** over plain hold (paired 95% CI 0.00 to +4.38)—and reaches parity with immediate removal (**+0.31 points**, −2.34 to +2.97, refuting the predicted ordering on the point estimate). It does not justify replacing immediate removal.

## Method

Each arm plays the same fixed MLX neural opponent from training seed 40902 (`tla_trophies_colab_500k_v2/w160l8@40902`, raw update 2000, sampled float32) across 160 fresh closed-deck TLA deals (holdout positions 320–639, adjacent pairs, deal seeds 41060–41219; disjoint from MTG-672's positions 0–319). Every deal crosses both seats and both decks in four legs, giving 640 games per arm and 1,920 games total, with identical per-leg checkpoint RNG seeds across arms.

All three arms use the same frozen `managym` build (`fa10a14087731f95c33461eb52d008405a8385ff`), which includes MTG-672's two shared valuation fixes and the first-64 offer limit. No rules, card definitions, observation encodings, or search rollouts differ across arms; the neural seat uses policy-only inference with zero added learner decisions.

- **Immediate removal** (incumbent in this comparison): casts removal as soon as a worthy opposing creature is on board using the frozen `v4` valuation.
- **Plain hold** (MTG-672): delays eligible instant-speed removal until opposing attackers, blockers, first-strike damage, or end step, without checking whether subsequent spells or activations spend its mana.
- **Hold with reservation** (candidate): wraps plain hold on empty-stack priority when no mana is floating, no visible attackers threaten lethal, it is not the opponent's end or cleanup step, and at least one worthy held removal has a closed window and a legal cast in the first 64 offers. For any competing spell or activation with an exact native payment preview (excluding lethal face spells and damage activations), it taps the quoted sources on a detached position and refuses the spend if the top pending removal loses its legal cast, then reranks the remaining offers with plain hold.

Whole-deal paired differences use 10,000 shared bootstrap resamples of the 160 whole deals (seed 529), keeping any missing or invalid games in the denominator. Tactical evidence pairs reservation's first refused spend per deal and leg to plain hold on its identical action prefix and follows that exact hand copy through the next own untap or game end. A confirmed mana-caused miss requires an open opposing window with a worthy target, the same unspent copy in hand with no legal cast, and restoration of that legal cast when untapping only the still-tapped permanents actually tapped by an intervening payment.

**Frozen decision rule.** Prefer reservation only if both lower paired 95% bounds exceed zero, reservation gains at least +1 point over plain hold, at least one restored cast passes replay verification, and end-to-end throughput stays at least 90% of plain hold. Favor plain hold if it clears a positive lower bound against immediate while reservation fails. Otherwise retain immediate.

## Results

### Overall score and compute cost

**Reservation recovers plain hold's deficit and finishes essentially tied with immediate removal, at negligible end-to-end arena cost but 3.4× higher per-decision selector latency.** All 1,920 games completed with zero missing, failed, truncated, or replay-mismatched games. Reservation gained **+2.19 points** over plain hold (paired 95% CI 0.00 to +4.38) and finished **+0.31 points** above immediate removal (−2.34 to +2.97), refuting the predicted ordering on the point estimate while staying well inside the ±2.6-point noise floor. Plain hold scored **−1.88 points** below immediate (−4.53 to +0.78). End-to-end throughput for reservation was 2,662 games/hour (100.5% of plain hold's 2,648 games/hour and 97.0% of immediate's 2,744 games/hour), because MLX checkpoint inference dominates wall time; per-decision selector time rose from 9.7 µs to 33.4 µs mean (39 to 149 µs p99, 0.23 to 10.27 ms max thread CPU).

| Removal policy | W–D–L (missing) | Game score (95% CI) | vs Immediate (95% CI) | vs Plain hold (95% CI) | Arena throughput | Selector mean / p99 / max CPU¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Immediate removal | 216–0–424 (0) | 33.75% (30.47–37.03%) | — | +1.88 (−0.78 to +4.53) | 2,744 games/hr (0.762/s) | 9.7 µs / 39 µs / 0.20 ms |
| Plain hold | 204–0–436 (0) | 31.88% (28.59–35.16%) | −1.88 (−4.53 to +0.78) | — | 2,648 games/hr (0.736/s) | 9.7 µs / 39 µs / 0.23 ms |
| Hold with reservation | 218–0–422 (0) | 34.06% (30.94–37.19%) | +0.31 (−2.34 to +2.97) | +2.19 (0.00 to +4.38) | 2,662 games/hr (0.739/s) | 33.4 µs / 149 µs / 10.27 ms |

¹ Wall-time percentiles pool all heuristic calls per arm (75,304 immediate; 81,967 plain hold; 82,227 reservation), binned down to whole microseconds. Arena throughput covers game execution and replay verification; the tactical audit runs after the arena timer.

### Affected legs and restored casts

**Reservation's entire gain comes from the 222 legs where it actually intervened, and 12 of its 14 net wins over plain hold occur on the 142 legs where its first refusal directly restored a stranded cast.** On the 418 unaffected legs where reservation never refused a spend, plain hold and reservation played identical action sequences (0 mismatches) and won 133/418 (31.82%), slightly ahead of immediate's 128/418 (30.62%). On the 222 affected legs (125 deals), plain hold fell to 71/222 (31.98%), trailing immediate (88/222, 39.64%) by **−7.66 points** (deal-clustered 95% CI −14.35 to −0.93). Reservation recovered **+6.31 points** over plain hold (0.00 to +12.83), rising to 85/222 (38.29%; 31 reserve-only wins vs 17 hold-only wins), while still sitting −1.35 points (−7.97 to +5.11) behind immediate on those legs.

Every first refusal in reservation matched plain hold's action prefix identically (222/222). Following that held copy through the next own untap (or game end) isolates restored casts from later trajectory differences:

| Leg subset (first-refusal episode fate) | Legs | Plain hold wins | Reservation wins | Immediate wins | Reserve − Hold (flips) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unaffected legs (no spend refused; identical trajectories) | 418 | 133 (31.8%) | 133 (31.8%) | 128 (30.6%) | 0 (+0 / −0) |
| **All affected legs (125 deals)** | **222** | **71 (32.0%)** | **85 (38.3%)** | **88 (39.6%)** | **+14 (+31 / −17)** |
| ↳ Restored cast (hold single-spend miss; reserve cast in open window) | 142 | 41 (28.9%) | 53 (37.3%) | 58 (40.8%) | +12 (+22 / −10) |
| ↳ Reserve cast in open window; no single-spend miss in hold¹ | 27 | 10 (37.0%) | 10 (37.0%) | 11 (40.7%) | 0 (+2 / −2) |
| ↳ Abandoned reservation (unused at untap/end, ready lands > 0) | 27 | 13 (48.1%) | 11 (40.7%) | 11 (40.7%) | −2 (+2 / −4) |
| ↳ Unused at untap/end with 0 ready lands (spent elsewhere later) | 20 | 5 (25.0%) | 8 (40.0%) | 6 (30.0%) | +3 (+4 / −1) |
| ↳ Reserve cast outside plain hold's open window | 6 | 2 (33.3%) | 3 (50.0%) | 2 (33.3%) | +1 (+1 / −0) |

¹ Includes 18 legs where plain hold reached an open window without a single-spend miss (such as tapping out across two sequential spends, where untapping either spend alone did not restore a 5-mana removal), 4 where the copy left plain hold's hand, 3 where both cast in the open window, and 2 where plain hold's target expired.

On the 142 restored-cast legs (100 deals), reservation beat plain hold by **+8.45 points** (deal-clustered 95% CI +0.71 to +16.30), yet immediate removal still won 58/142 (40.85%). On the 80 non-restored affected legs, reservation and plain hold split nearly evenly (+2 net wins: 32 vs 30), with abandoned reservations costing −2 net wins (11/27 vs 13/27).

By seat order across all 160 deals, reservation gained **+2.81 points** over plain hold on the play (95% CI −0.31 to +6.25; +2.19 vs immediate, −1.88 to +6.25) and **+1.56 points** on the draw (−0.94 to +4.06; −1.56 vs immediate, −5.31 to +1.88); both seat intervals overlap widely.

### All-game tactical denominators, refused plays, surplus spending, and abandoned holds

**Reservation cut confirmed mana-caused misses from 389 to 68 (−82.5%) and lifted open-window removal casts from 401 to 516 (+28.7%).** Almost every miss plain hold suffered was a **total-mana shortage** rather than a color-only shortage: of plain hold's 389 confirmed misses, **383 (98.5%)** left fewer untapped mana sources than the removal's mana value, and only **6 (1.5%)** had enough total untapped sources while lacking the required color (1 of the 142 first-refusal restored casts). Color-aware payment previews mattered primarily on the other side of the trade-off, letting reservation safely allow **125 surplus spends** while keeping the required colors open.

| Tactical metric across 640 games per arm | Immediate removal | Plain hold | Hold with reservation |
| --- | ---: | ---: | ---: |
| Deliberate hold episodes (legs / deals) | 0 | 1,008 (367 / 150) | 688 (372 / 150) |
| Removal casts in plain hold's open windows (legs)¹ | 51 (44) | 401 (267) | 516 (339) |
| Confirmed mana-caused misses (legs / deals) | 0 | 389 (182 / 113) | 68 (58 / 49) |
| ↳ Total-mana shortage vs pure colored-only shortage | — | 383 / 6 | — |
| Target expired before cast or untap (legs) | 0 | 125 (98) | 100 (75) |
| Reservation evaluations: refused / allowed (legs refused) | — | — | 676 / 162 (222) |
| Unused reservations at untap or game end: ready lands > 0 / 0 | — | — | 35 / 32 (57 legs) |

¹ Immediate removal casts most removal on its own main phase while plain hold's window is closed, so only 51 of its casts occur inside plain hold's open windows.

- **Why reservation still had 68 confirmed misses:** Every single one fell outside reservation's deliberate scope: **40** deferred under visible lethal threat, **14** on a non-empty stack, **5** when casting a different open-window removal spell, **3** at the opposing end step, **3** for damage activations, and **3** after allowed surplus spends where a later non-priority action tapped a land (two animated lands attacking—`Swamp` 114 on deal 41095 leg 3 and `Plains` 116 on deal 41103 leg 1—and one optional `Wolfbat` trigger payment tapping `Swamp` 124 on deal 41196 leg 3).
- **Refused development plays by kind:** Reservation refused a spend on **676 decisions** across 222 legs (collapsing repeated refusals of the same copy within a turn cycle to **327 distinct held-copy episodes**, and **1,054 individual refused offers** when multiple competing plays were declined at one priority). Primary declined plays across the 676 decisions (and total refused offers): **369 creatures** (588 offers), **88 non-Clue/non-Equip activations** (97), **67 instants** (86), **53 sorceries** (86), **39 Clue activations** (58 offers across 39 legs), **35 artifacts** (82), **23 enchantments** (55), and **2 Equipment equip activations** (2 offers on 1 leg, both `Glider Staff` on deal 41067 leg 1). On the 222 first refusals per leg, reservation passed 191 times and substituted a cheaper play 31 times (12 creatures, 5 sorceries, 5 enchantments, 4 activations, 3 instants, 1 artifact, 1 non-hand cast). Note that only 113 of the 222 first refusals started from a deliberate hold where immediate would have cast the removal right then; on the other 109, immediate also preferred another play while a closed-window removal sat in hand.
- **Surplus spending and scope deferrals:** Across the **162** reservation evaluations that kept plain hold's chosen spend, **125** were true surplus spends whose exact payment left the held removal legally castable, **32** deferred on announcement-dependent costs lacking an exact payment preview, and **5** deferred on damage activations.
- **Abandoned reservations (lost opportunity regardless of win or loss):** Across all 640 reservation games, **67** reserved copies reached next own untap or game end unused (57 legs, 50 deals). **35** of those ended with untapped lands still sitting ready (**32** at next own untap across 32 legs, **3** at game end across 3 legs; zero of the remaining 32 had untapped non-land mana sources). Reservation lost 21 of those 35 episodes and still won **14** (12 untap, 2 game end)—demonstrating real forfeited tempo even in won games. On the 27 first-refusal legs that ended abandoned with ready lands, reservation won 11/27 vs plain hold's 13/27 (−2 net wins).

### Verified replay examples

- **Stranded removal and restored cast (total-mana shortage; both lost):** On deal 41066, leg 3 (divergence at boundary 105, turn 5 first main), plain hold activated `Fire Sages`, tapping `Mountain` 116 (`{R}`), `Mountain` 120 (`{R}`), and `Mountain` 126 (`{R}`). At the opposing turn-6 end step (boundary 157), `Lightning Strike` (copy 9, `{1}{R}`) had a worthy target and no cast offer; untapping those three Mountains restored the offer. Reservation declined `Fire Sages`, passed, and cast `Lightning Strike` at turn-6 end step (boundary 150) with `Mountain` 116 and `Mountain` 120. Both arms lost the leg.
- **Restored cast flipping a loss to a win via cheaper substitute:** On deal 41087, leg 0 (boundary 125, turn 6 first main), plain hold cast `Water Tribe Captain`, tapping `Mountain` 118 (`{R}`), `Plains` 121 (`{W}`), and `Plains` 130 (`{W}`), stranding `Firebending Lesson` (copy 45, `{R}`) at turn-7 attackers (boundary 161). Reservation declined `Water Tribe Captain`, cast the 1-mana `Earth Kingdom Protectors` with `Plains` 121 instead, kept `Mountain` 118 and `Plains` 130 ready, and cast `Firebending Lesson` at turn-7 end step (boundary 171) using `Mountain` 118—winning a leg that both plain hold and immediate lost.
- **Pure colored-mana shortage and the development confound:** On deal 41160, leg 1 (boundary 324, turn 13 first main), plain hold cast `Aang, Swift Savior`, tapping `Island` 113 (`{U}`), `Island` 117 (`{U}`), and `Plains` 144 (`{W}`). At the opposing turn-14 end step (boundary 385), plain hold still had **three** untapped lands (`Mountain` 115 `{R}`, `Island` 130 `{U}`, `Island` 133 `{U}`)—enough total mana for `Airbending Lesson` (copy 19, `{2}{W}`)—but zero white sources. Reservation declined `Aang, Swift Savior`, kept `Plains` 144 open, and cast `Airbending Lesson` at turn-14 attackers (boundary 364) with `Island` 113, `Island` 117, and `Plains` 144—yet skipping Aang left a weaker board and reservation lost a leg that plain hold and immediate both won.
- **Surplus spending with color-aware allowance:** On deal 41060, leg 0, reservation declined `Wandering Musicians` at turn-8 first main (boundary 184) to protect `Rocky Rebuke` (copy 58, `{1}{G}`), then at turn-8 end step (boundary 202) **allowed** activating `Clue Token` 119 using `Mountain` 111 (`{R}`) and `Mountain` 123 (`{R}`), because `Fire Nation Palace` 115 (`{R}`) and `Forest` 134 (`{G}`) remained ready. Reservation then cast `Rocky Rebuke` at turn-9 end step (boundary 244) using `Fire Nation Palace` 115 and `Forest` 134, while plain hold suffered a confirmed miss—yet passing `Wandering Musicians` still cost reservation the game (plain hold won, reservation lost). Similarly, on deal 41070, leg 3 (boundary 242, turn 9 second main), reservation allowed casting `Guru Pathik` with `Island`s 116, 128, 145 (`{U}`) and `Mountain` 118 (`{R}`), keeping `Mountain` 134 (`{R}`) open for `Firebending Lesson` (copy 38, `{R}`), and won the leg.
- **Abandoned reservations (lost opportunity in both a loss and a win):** On deal 41149, leg 2 (boundary 170, turn 8 first main), reservation declined activating `Ba Sing Se` for `Rocky Rebuke` (copy 63, `{1}{G}`), cast `Watery Grasp`, saw the worthy target expire, and reached next own untap with `Forest` 116 (`{G}`), `Forest` 122 (`{G}`), and `Ba Sing Se` 128 (`{G}`) idle—losing a leg plain hold and immediate won. On deal 41120, leg 3 (boundary 166, turn 7 first main), reservation declined `Merchant of Many Hats` for `Heartless Act` (copy 15, `{1}{B}`), saw the target expire, and untapped with `Plains` 116 (`{W}`) and `Swamp` 123 (`{B}`) unused, illustrating forfeited development even though reservation still won the leg.

## What the results support

- **Plain hold's weakness is real and mostly caused by spending its own mana, not by holding removal per se.** When plain hold never hits a spending conflict (418 legs), it matches reservation identically and sits +1.20 points above immediate. When a spending conflict arises (222 legs), plain hold drops −7.66 points behind immediate; preventing those spends restores 142 casts and recovers +6.31 points (+8.45 points on the restored-cast legs).
- **The mechanism is causal on this matchup, isolated from decks, rules, and search.** Crossing seats and decks on every deal cancels deck strength and play/draw imbalance; fixing the `managym` build, closed-deck rules, and per-leg checkpoint seeds isolates heuristic action selection; and both seats use zero forward search (detached previews check only immediate payment legality).
- **Reserving mana is not enough to make holding removal beat immediate removal.** Even after cutting confirmed misses by 82.5%, reservation only climbs back to statistical parity with immediate (+0.31 points, 95% CI −2.34 to +2.97). The noise floor on 160 deals is roughly ±2.6 points, so these data cannot settle whether reservation is slightly better or slightly worse than immediate—only that any true difference is small.
- **In this TLA pool, total-mana stranding dwarfs pure colored-mana stranding (383 vs 6 misses), while passing board development remains the limiting cost.** Over half of refused spends were creatures (369/676 decisions), and even on the 142 legs where reservation successfully restored a cast, immediate removal still won 58/142 vs reservation's 53/142—because immediate got to both kill the threat *and* spend its remaining mana on curve when appropriate, or avoided carrying dead mana into an expired target.

## Recommendation

**Retain immediate removal.** Do not adopt plain hold or hold-with-reservation as the heuristic selector.

Both the pre-registered decision rule and a direct cost-benefit reading reach the same conclusion:

1. **No clear strength edge over the incumbent.** Reservation ends at +0.31 points over immediate (95% CI −2.34 to +2.97; 218 vs 216 wins) and fails both pre-registered positivity bounds (lower bound 0.00 against plain hold, −2.34 against immediate). Plain hold trails immediate by −1.88 points (−4.53 to +0.78).
2. **Higher compute and code cost for parity.** Reservation adds 3.4× mean selector wall time (33.4 vs 9.7 µs), 3.8× p99 wall time (149 vs 39 µs), 50× worst-case thread CPU (10.27 vs 0.20 ms), 3.0% slower arena throughput than immediate (2,662 vs 2,744 games/hour), and non-trivial detached-clone payment logic. That overhead is hidden here by MLX neural inference but would directly slow fast heuristic-only or rollout workloads.

**What would change this recommendation:** A native Rust implementation (eliminating Python JSON round-trips and full environment clones) that narrows refusals to low-tempo sinks (such as Clue and mana-sink activations rather than curve creatures) *and* demonstrates a positive lower bound over the shipped production heuristic across multiple independent training seeds and stronger checkpoints.

## Caveats

- **One fixed training seed.** All 1,920 games face a single raw checkpoint from one training seed (`w160l8@40902`, update 2000). Whole-deal bootstrapping measures matchup precision against that fixed opponent, not generalization across independent training seeds or stronger late-training checkpoints.
- **Strongest confound — tempo cost of passing development.** Declining a curve creature to protect instant removal can lose the board even when the removal is later cast (deals 41060 leg 0 and 41160 leg 1) or leave idle lands when the target dies (35 abandoned episodes, 14 in won games).
- **Incumbent includes MTG-672's shared valuation fixes.** All three arms run on frozen revision `fa10a14087731f95c33461eb52d008405a8385ff`, which includes MTG-672's two shared valuation fixes and the first-64 offer limit. Promoting any variant to production would require checking against the unpatched shipped heuristic.
- **Deliberate scope exclusions.** Reservation defers on non-empty stacks, floating mana, visible lethal threats, lethal face spells, damage activations, opposing end/cleanup steps, and announcement-dependent costs without exact payment previews (32 evaluations). Those exclusions plus 3 non-priority taps (animated lands attacking or optional trigger payments) account for all 68 remaining misses in reservation.
- **Single-spend miss restoration.** The `confirmed_miss` audit untaps one intervening payment at a time. When plain hold tapped out across two sequential spends in one turn (for example, `Leaves from the Vine` plus `Clue Token` on deal 41093 leg 1), neither single spend alone restored a 5-mana removal, so those cases appear in the 27 non-single-spend open-window casts rather than the 142 single-spend restored casts.
- **Neural inference masks selector overhead.** Arena games/hour is dominated by 200,769 MLX forwards; in heuristic-vs-heuristic or search rollouts, reservation's 3.4× per-decision cost would show up directly.

## Appendix: Run ledger, diagnosis, and reproducibility

### Run ledger and dated changes

| Run | Commit | Run ID | Hardware | Rental cost | Deals (games) | Missing | Status |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| Confirmation | `d3c5d576fe9c3dfe38b275e655161457a372f6a8` | `removal_reservation/removal-reservation-d74799d311ac` | Local Apple silicon Mac (1 Metal worker) | USD 0 | 160 × 3 (1,920) | 0 | Completed |

- **2026-12-03** — The first invocation stopped before a run was created because the local environment lacked the R2 client. Installing the repository-locked `boto3` let the same invocation read the declared checkpoint. Local `etude eval` uses no launcher or rented machine.

### Admission checks, identities, and artifacts

- **Coverage and integrity:** All 480 scheduled matches finished (160 deals × 3 arms × 4 crossed legs = 1,920 games). Native arena receipts and Etude rows matched on checkpoint sampling seed, score, and canonical replay digest for all 1,920 games. Zero failed, missing, truncated, or replay-mismatched games; zero dropped actions; finite legal logits checked on all 200,769 checkpoint decisions; 239,498 heuristic decisions recorded (75,304 immediate, 81,967 plain hold, 82,227 reservation).
- **Opponent checkpoint:** `tla_trophies_colab_500k_v2/w160l8@40902/out/policies/00002000-raw.safetensors` (`sha256`: `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`, 27,688,498 bytes).
- **Playable TLA corpus:** `experiments/data/mtg409/pools-v2/corpus.json` (`sha256`: `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`).
- **Experiment module:** `experiments/removal_reservation.py` (`sha256`: `514fd0ce0d853b50315405ef53db726e5682f05a2d6869a1dd8aeeb08cf005ba`).
- **Frozen `managym` selector build:** commit `fa10a14087731f95c33461eb52d008405a8385ff` (retained Apple silicon binary `sha256`: `1290110cdb6c2797ff17614660df9090e5f057c92d97ceba984dc182fab53164`; MTG-672 reference in [PR 717](https://github.com/loopflowstudio/manabot/pull/717)).
- **Published evidence archive:** `experiments/data/mtg674/confirmation.tar.gz` (`sha256`: `18bf42d61c46ae2aa3dfd636b8411693036f8bd74de722ac09f4d9978387b94d`, 618,122,122 bytes), containing both the Etude store (`confirmation/`) and native arena receipts (`evidence/`).

### Pre-confirmation diagnosis and rehearsal

- **MTG-672 replay diagnosis (exploratory, old 4 training pairs):** Replaying all 16 plain-hold legs identified 32 deliberate hold episodes; 7 episodes across 6 legs had a later eligible window where restoring only sources used by an intervening payment restored the legal cast, and 5 lost their worthy target. On deal 1492900, leg 1, plain hold kept `Lightning Strike` (copy 34) at boundary 213, then cast `Fire Sages` using `Swamp` 117 and `Mountain` 119 at boundary 231 (turn 9 second main), stranding `Lightning Strike` at opposing turn-10 end step (boundary 280); on turn 11 a `Fire Sages` activation tapped `Swamp` 117 and `Mountain`s 119 and 159 before another missed window at declared attackers.
- **Constructed unit checks:** In first-main positions holding `Lightning Strike` against a worthy opposing `Gray Ogre`, reservation declined `Gray Ogre` with one red source among five lands, allowed it with a second `Mountain` or `Swiftwater Cliffs` (keeping red open), declined `Goldvein Pick` equip on `Mountain` + `Forest` while allowing it with a surplus `Island` or once the target died, declined a `Clue` activation on `Mountain` + `Forest` while allowing it on four lands, preserved native `Lightning Strike` lethal at 3 opponent life while holding `Lost Days`, and allowed blocking development when facing lethal at 2 life.
- **Local rehearsal (exploratory, old pair 0 / deal 40900):** Finished all 12 legs across the three arms with verified replays, matching checkpoint seeds, 3,078 selector latencies, and 3 refused spends; rejected by the full-panel reducer as incomplete before confirmation began at pair 160.

### Restoring the archive and reproducing locally

Restore both the Etude store and native arena receipts in a fresh checkout:

```sh
doppler run -p manabot -c prd -- uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg674/confirmation.tar.gz
mkdir -p .runs/mtg674
tar -xzf experiments/data/mtg674/confirmation.tar.gz -C .runs/mtg674
```

Reproduce the confirmation run from the frozen engine revision on an Apple silicon Mac:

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

Recompute the whole-deal paired bootstrap intervals directly from the restored store with `paired_outcomes(Path(os.environ["ETUDE_TRACK_DIR"]))` in `experiments/removal_reservation.py`.
