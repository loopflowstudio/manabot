# Ability coverage sweep report

## Baseline (Pass 1, `c805f25dd7`)

`semantic_conformance coverage --sets all --seed 24301 --max-commands 128 --case-timeout-ms 30000`, debug build, M4 Max:
1,843 cases / 170,964 commands, **0 failures**, `not_run` empty, 108 s wall, 94 MB peak RSS.

Standard rows include reprints (`cards_printed_in`). Computed from the full report with
`.lf/scratch/sweep/per_set.py`; the `fdn` row matches a scoped `--sets fdn` run exactly.

| scope | definitions | resolved/rated | stacked_never_resolved | never_reached | applied |
|---|---|---|---|---|---|
| all | 1911 | 1422/2330 (61.0%) | 3 | 905 | 134/218 |
| vow | 321 | 207/382 (54.2%) | 1 | 174 | 8/31 |
| fra | 285 | 244/386 (63.2%) | 0 | 142 | 34/42 |
| hob | 193 | 161/265 (60.8%) | 0 | 104 | 7/11 |
| tla | 294 | 279/431 (64.7%) | 0 | 152 | 11/21 |
| fdn | 517 | 329/551 (59.7%) | 1 | 221 | 44/65 |
| vow,fra,hob,tla,fdn | 1581 | 1208/1986 (60.8%) | 2 | 776 | 104/170 |

`stacked_never_resolved` (catalog): `rix.fanatical_firebrand` activated 0, `zen.felidar_sovereign` triggered 0
(game-ending resolution attribution, questions.md #4), `vow.lantern_of_the_lost` triggered 0. Triage in Pass 2.

## Pass 2 triage (`c4fd5e3182`, `5c5d90b9b4`)

Standard run `--sets vow,fra,hob,tla,fdn` (debug, 1,524 cases, 90 s, 94 MB): unchanged 1,208/1,986, 0 failures.

### stacked_never_resolved (catalog)

| card | disposition |
|---|---|
| `zen.felidar_sovereign` triggered 0 | **Fixed** (`c4fd5e3182`): `run_payment_frame` exits on game over before completion; coverage now resolves the frame. Test `a_game_ending_instruction_counts_as_a_resolution` (fails without fix). Scoped run: resolved 1/1. |
| `rix.fanatical_firebrand` activated 0 | Correct play: seed 24301 step 9 targets Firebrand itself, then sacrifices it as cost; fizzles (CR 608.2b). Behavior test `rix::fanatical_firebrand_taps_and_sacrifices_itself_for_one_damage`. |
| `vow.lantern_of_the_lost` triggered 0 | Correct play: ETB targets a graveyard card, then Lantern's own activation exiles all graveyards in response; trigger fizzles. Behavior test `vow::graveyard_hate_artifacts_exile_cards`. |

### never_reached (Standard, 776 rows, reprints and back faces included)

Measured with temporary probes (dump each missing row's definition Debug; replay each case to see whether the card under test reaches the battlefield). Clusters from `.lf/scratch/sweep/prereq.py` (rows may hit several; text match is whole-card, so "friendly creature" is an upper bound):

| cluster | rows | Pass 3 fixture it motivates |
|---|---|---|
| no prerequisite matched ("other": conditions, late chapters/ultimates, combat damage, back faces) | 422 | — |
| needs a creature you control (Equip, sacrifice/tap another, target creature you control) | ≤177 | ready vanilla creature on player 0's battlefield |
| cast trigger ("whenever you cast …") | 78 | a cheap second spell in player 0's hand |
| loyalty (mostly ultimates; lower loyalty abilities resolve on 12/13 walkers) | 36 | — (game length) |
| Equip | 34 | (same creature fixture) |
| artifact/enchantment target | 24 | opponent artifact + enchantment |
| life gained this turn | 18 | — |
| graveyard activation | 18 | — |
| spell on the stack (counter/copy) | 15 | — (random opponent rarely casts) |
| raid | 9 | (creature fixture enables attacking) |
| kicker | 4 | — |

Of the 389 cards with no ability reached at all: 335 reach the battlefield (median step 7 of ~93), 40 stay in hand (35 are instants/sorceries needing a target or spell), 14 leave hand otherwise.
All 26 self-ETB triggers on cards that reached the battlefield were checked by text: each has an unmet condition (raid, kicker, intervening-if, no friendly creature/Equipment/Pirate/Dwarf target, no opponent artifact/enchantment or spell). No engine defect.
Planeswalker example `fra.ajani_resolute`: loyalty 2, the random policy passed twice and Gray Ogre attacked it to death — correct.

Cards with no behavior test naming them: 11, of which 6 are back faces whose front face is tested (Kindly Ancestor, Distracting Geist, Gutter Skulker, Mischievous Catgeist, Wolfkin Outcast, Wedding Crasher). New tests for the other five (Weaver of Blossoms' nightbound face got `vow::weaver_of_blossoms_taps_for_two_mana_at_night` in Pass 4):
`vow::graf_reaver_exploits_to_destroy_a_planeswalker`, `vow::apprentice_sharpshooter_trains_beside_a_bigger_attacker`,
`hob::the_mountain_kings_return_chapter_two_reanimates_a_small_creature`, `hob::great_gilded_boat_recruits_when_you_attack` — all pass. No real bug found, so no Task filed.

Not yet done: a per-row check of the 646 cards that some test names. Naming isn't proof the specific ability is exercised; `all.rs` lists names wholesale.

## Pass 3: start-state fixtures

`start_for` adds a ready Hill Giant to player 0's battlefield (friendly-creature cluster ≤177, Equip 34, raid 9) and Waterbending Scroll and Honor of the Pure to the opponent's (artifact/enchantment target, 24).
Colossus Hammer was tried first as the artifact, but the opponent's land-heavy deck reached Equip {8} and made Gray Ogre 12/12. Waterbending Scroll replaces it.
Giant Growth was also added as a second spell in player 0's hand for the 78 cast-trigger rows. It was measured and dropped: cast triggers went from 1/78 to 5/78 and the total from 1,568 to 1,577, within the noise from reshuffled random play (below). Cast triggers need the creature to land before a noncreature spell, and the random policy rarely plays in that order.

Full catalog, debug, M4 Max, final start state: 1,843 cases, **0 failures**, `not_run` empty, 88 s wall, 55 MB peak RSS. Krenko alone: 0.86 s.

| scope | resolved/rated before (Pass 1) | after (Pass 3) | never_reached before → after |
|---|---|---|---|
| all | 1422/2330 (61.0%) | 1568/2330 (67.3%) | 905 → 758 |
| vow | 207/382 (54.2%) | 239/382 (62.6%) | 174 → 142 |
| fra | 244/386 (63.2%) | 259/386 (67.1%) | 142 → 127 |
| hob | 161/265 (60.8%) | 186/265 (70.2%) | 104 → 79 |
| tla | 279/431 (64.7%) | 304/431 (70.5%) | 152 → 127 |
| fdn | 329/551 (59.7%) | 371/551 (67.3%) | 221 → 178 |
| vow,fra,hob,tla,fdn | 1208/1986 (60.8%) | 1330/1986 (67.0%) | 776 → 653 |

Standard Pass 2 `never_reached` rows now resolved, by cluster (`.lf/scratch/sweep/fixture_gain.py`): Equip 30/34, artifact/enchantment target 17/24, friendly creature 87/177, loyalty 16/36, raid 3/9, cast trigger 1/78, other 79/422.
Churn: across the catalog, 238 rows went never_reached → resolved and 92 went resolved → never_reached. Any start-state change reseeds every random choice, so individual rows move both ways; the net gain and the cluster gains are the signal.

`stacked_never_resolved` (catalog) is now Firebrand, Lantern (both Pass 2), `sth.fling` and `m21.heartfire_immolator`; Felidar resolves. Fling and Immolator were traced through their seed-24301 games and are the Firebrand pattern: Fling targets Hill Giant and sacrifices it as its additional cost; Immolator targets itself, then sacrifices itself. Both fizzle correctly (CR 601.2c chooses targets before 601.2h pays costs; 608.2b). `iko.weaponize_the_monsters` did the same thing in an intermediate start state. Existing tests cover resolution: `sth::cr_707_10_fling_copy_uses_the_original_sacrifice`, `iko::weaponize_keeps_its_exact_damage_source_after_removal`.

## MTG-780 Pass 1

First-start selector and fixtures at `5e27f4a392` (pass base `463c321b7d`).
No follow-up starts yet. Debug `semantic_conformance coverage --sets all
--seed 24301 --max-commands 128 --case-timeout-ms 30000` played 1,843 cases
and 229,775 commands in **72.87 s** wall, **51.6 MiB** peak RSS, with
**0 execution failures** and empty `not_run`. Raw logs and reports are in
`managym/target/semantic-conformance/mtg-780-pass1/`.

Scoped counts use the catalog set keys and `managym/cards/src/reprints.tsv`.
All four canary rows and all five `jou` rows match the full report exactly.

| scope | #785 resolved/rated | Pass 1 resolved/rated | stacked only | never reached | applied |
|---|---:|---:|---:|---:|---:|
| all | 1,568/2,330 (67.3%) | 1,827/2,330 (78.4%) | 28 | 475 | 149/218 |
| vow | 239/382 (62.6%) | 276/382 (72.3%) | 8 | 98 | 12/31 |
| fra | 259/386 (67.1%) | 312/386 (80.8%) | 6 | 68 | 33/42 |
| hob | 186/265 (70.2%) | 202/265 (76.2%) | 1 | 62 | 8/11 |
| tla | 304/431 (70.5%) | 345/431 (80.0%) | 6 | 80 | 13/21 |
| fdn | 371/551 (67.3%) | 455/551 (82.6%) | 5 | 91 | 50/65 |
| vow,fra,hob,tla,fdn | 1,330/1,986 (67.0%) | 1,562/1,986 (78.7%) | 25 | 399 | 116/170 |

The first probe reached 1,820/2,330, but Chimeric Staff put 100 activations
on the stack without resolving one. Passing while a wanted program is
already stacked made the Staff and Lantern of the Lost resolve without
changing rules. The final first-start bundle adds 259 resolved rows overall.
This measures the fixtures and selector together, not the marginal effect of
each fixture. Keep that audit with the remaining families in Pass 3.

Read `all.json` for the remaining stacks and misses. The largest never-reached
kinds are triggered (269), activated (118) and static (35). Felidar Sovereign
is still never reached. The first game does not stage its 40-life upkeep
condition or supply graveyard, alternate-face or high-counter starts.

### Pass 1 checks

- Debug engine conformance unit filter (`conformance::`), 14 passed in 1.21 s
  after a 38.97 s build. Includes tape replay, both watchdogs, wanted mana
  attribution and the priority regression.
- Debug sink tests (`flow::ability_coverage::tests::`), 4 passed in 0.02 s.
- Debug `semantic_conformance_tests` coverage CLI filter, 3 passed in 1.30 s
  after a 34.93 s build. Includes the unchanged 1/1 Lightning Bolt assertion,
  same-scope determinism and cross-scope row equality.
- Four-card canary, `--sets jou` and two-case paired `fuzz` smoke passed in
  0.22 s, 0.23 s and 0.14 s respectively. Firebrand and both Lantern abilities
  resolved in the canary.
- `uv run --no-sync python scripts/verify_plan.py run --base 463c321b7d8a0af73242503ffee6a35b7363bc25`
  stopped before checking after 0.17 s because this checkout's uv environment
  lacks `maturin` and `pytest`. No verifier receipt. The broad route, including
  the native Python build and all card roots, remains for CI.

## MTG-780 Pass 2

Origin-based follow-ups at `f548586564` (pass base `3a5e6f7d79`). The full
debug CLI sweep at seed 24301, cap 128 and timeout 30,000 ms completed 1,843
cases and 249,511 commands in **79.24 s** wall and **51.7 MiB** peak RSS, with
**zero failures** and no `stopped_at` or `not_run` cards. Raw reports and timing
are under `managym/target/semantic-conformance/mtg-780-pass2/`. All 16 rows of
the `jou`, four-card canary and origin witness reports match their full-sweep
rows exactly. The scoped CLI test also repeats the same report without timing.

| scope | Pass 1 resolved/rated | Pass 2 resolved/rated | stacked only | never reached | applied |
|---|---:|---:|---:|---:|---:|
| all | 1,827/2,330 (78.4%) | 2,045/2,330 (87.8%) | 11 | 274 | 154/218 |
| vow | 276/382 (72.3%) | 321/382 (84.0%) | 3 | 58 | 16/31 |
| fra | 312/386 (80.8%) | 342/386 (88.6%) | 0 | 44 | 34/42 |
| hob | 202/265 (76.2%) | 232/265 (87.5%) | 1 | 32 | 8/11 |
| tla | 345/431 (80.0%) | 390/431 (90.5%) | 2 | 39 | 13/21 |
| fdn | 455/551 (82.6%) | 493/551 (89.5%) | 2 | 56 | 50/65 |
| vow,fra,hob,tla,fdn | 1,562/1,986 (78.7%) | 1,749/1,986 (88.1%) | 8 | 229 | 121/170 |

The follow-ups add 218 resolved rows overall and 187 in the five-set Standard
scope without losing any resolved Pass 1 rows. Vivien Reid's ultimate, Felidar
Sovereign's upkeep win, Sinner's Judgment's upkeep trigger, and Chittering
Host's meld result now resolve. The initial full probe's two receipts exposed
fixture errors. Esper Origins must flash back to enter transformed, and
Radiant Grace must be cast to choose an Aura host. Both scoped cases and the
full sweep pass with the legal origins.

Next, audit the 184 never-reached triggers, 42 activations and 35 statics
(no gain for the static family in this pass), plus the 11 stacks that did not
resolve. The scoped witnesses already distinguish two different residuals:
Esper Maduin reaches chapters I and II but misses III under the current cap,
while Radiant Restraints applies its static and still lists an unreached spell
even though it enters by transformation. Inspect exact programs before
changing fixtures, and keep the published rating rules fixed.

### Pass 2 checks

- Debug engine `conformance::` unit filter, 16 passed in 1.25 s after a
  38.71 s build. Covers post-counter serialization and placement, planeswalker,
  life-threshold, Disturb, Flashback and counterspell witnesses, and the
  one-command watchdog and tape replay.
- Debug `semantic_conformance_tests` coverage CLI filter, 3 passed in 1.30 s
  after a 34.85 s build. Both PR coverage canaries, the four-card origin
  witness and two-case paired fuzz smoke passed.
- Workspace Rust formatting and `git diff --check` passed.
- `uv run --no-sync python scripts/verify_plan.py run --base 3a5e6f7d796214e65af34d3bf56eda43affca0d3`
  stopped in 0.16 s at the missing `maturin` and `pytest` prerequisites. No
  verifier receipt. The broader route is deferred to CI.
