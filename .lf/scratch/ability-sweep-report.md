# Ability coverage sweep report

## MTG-780 publication check

After syncing onto `0ceae02f9df`, the debug binary at `1c86a443a52`
completed the default full sweep in **77.86 s wall**, with **51.7 MiB peak
RSS** and **zero failures** across **1,843 cards and 245,005 commands**.
The report matches Pass 4 except for `elapsed_ms`, including the per-set
counts below. Fresh Journey into Nyx and four-card canary runs match the
full report row for row, as do the saved QA scope and resume reports.
All **40** debug conformance tests and the PR fuzz run (32 cases and 7,207
commands) passed. Broader CI checks and Linux nightly timing were not run
locally.

## MTG-780 Pass 5 — stuck-game replay

- On base `0112300370`, the new `stuck_game_replays_after_the_last_recorded_action`
  test failed with `stuck.json no longer reproduces: game has no active action space`
  (54.36 s wall including build).
- At `e893d290db`, `cargo nextest run` with the `ci` profile, filtered to
  `conformance::bounded::tests::` and
  `conformance::coverage::tests::coverage_receipts_replay_even_with_different_choices`,
  passed all 8 selected tests in 1.115 s (63.70 s including build). Both stuck
  variants round-trip a one-action schema-v3 receipt and reproduce without
  taking another action. Existing timeout messages are unchanged.
- `cargo fmt --manifest-path managym/Cargo.toml --all -- --check` and
  `git diff --check` passed.
- `uv run --no-sync python scripts/verify_plan.py run --base 01123003702b084e91465b585618576974b4ae05`
  stopped at preflight in 0.18 s because the checkout lacks `maturin` and
  `pytest`. No verifier receipt. Broader checks remain deferred to CI.

## MTG-780 Pass 4 — final verification

At `2b60e5427d` (Pass 4 start), the full debug sweep at seed 24301 with a
128-command cap and a 30,000 ms step/setup watchdog completed **1,843 cases
and 245,005 commands with zero failures**, no `stopped_at` and empty `not_run`.
The M4 Max run reported **80.98 s** for the sweep and **51.7 MiB** peak RSS.
The timed Cargo invocation took 119.74 s wall including 38.07 s of build time.
The entire JSON matches Pass 3 except for `elapsed_ms`. All five `--sets jou`
rows and all four `--cards` regression canary rows match the full report,
including their exact stack and resolution counts.

| Scope | Definitions | #785 resolved/rated | Final resolved/rated | Stacked only | Never reached | Applied |
|---|---:|---:|---:|---:|---:|---:|
| all | 1,911 | 1,568/2,330 (67.3%) | 2,134/2,330 (91.6%) | 2 | 194 | 151/218 |
| vow | 321 | 239/382 (62.6%) | 331/382 (86.6%) | 0 | 51 | 13/31 |
| fra | 285 | 259/386 (67.1%) | 354/386 (91.7%) | 1 | 31 | 34/42 |
| hob | 193 | 186/265 (70.2%) | 248/265 (93.6%) | 0 | 17 | 8/11 |
| tla | 294 | 304/431 (70.5%) | 396/431 (91.9%) | 0 | 35 | 13/21 |
| fdn | 517 | 371/551 (67.3%) | 521/551 (94.6%) | 1 | 29 | 50/65 |
| vow,fra,hob,tla,fdn | 1,581 | 1,330/1,986 (67.0%) | 1,821/1,986 (91.7%) | 2 | 163 | 118/170 |

The five-set comparison row uses the same scope as #785. It is a
deduplicated union including reprints, not a claim about current Standard
legality. The sweep clears the 90% bar in both aggregate scopes. VOW alone
remains below 90%. Raw reports and logs are under
`managym/target/semantic-conformance/mtg-780-pass4/`, with the #785 baseline
in `managym/target/semantic-conformance/baseline.json`.

### Remaining gaps

| `never_reached` | Rows | What still needs to happen in play |
|---|---:|---|
| Triggered | 131 | Ordinary turns and generic fixtures do not guarantee another Shrine entering (Crescent Island Temple), several permanents changing control before end step (Agent of Treachery), a prepared spell cast (Codie), or a host dying with an Aura attached (Angelic Destiny). The largest trigger families are entry, beginning of step, cast and death. |
| Activated | 41 | Includes 35 battlefield, five graveyard and one hand activation. Some need resources the starts do not stage, such as ten untapped Elves for Lathril or a legendary card to discard that shares a name with a controlled legendary permanent for Key to the Side Door. Others compete for a loyalty activation or a back-face window. |
| Static | 9 | The grant itself can exist without the recipient using it. Examples include Kiora's granted loyalty activation, Catlike Curiosity's combat-damage trigger and the mana granted by Honest Work. |
| Spell and inset | 13 | Four spells, four Omens, four prepared spells and one Adventure. Some need a narrow target or the right cast route while the relevant window is open. The rated Radiant Restraints spell slot has no cast route in the sweep because Radiant Grace transforms into it. The rating is unchanged. |

Kaito's ultimate and Koth's Plains trigger are the two `stacked_never_resolved`
rows. Both resolved in Pass 3's 192-command diagnostic. The cap also changes
the follow-up budget, so this does not identify the exact shorter-game window
that missed either resolution. No engine or card defect was reproduced.

### Final checks

- `conformance::` engine unit filter: 16 passed in 1.25 s. Includes exact
  action-tape replay, both watchdogs, and wanted-ability origin witnesses.
- `semantic_conformance_tests`: all 23 passed in 3.60 s (41.82 s including
  build). Includes frozen replay evidence, metamorphic checks and the CLI's
  determinism and scope assertions.
- `--sets jou` and the four-card PR canary passed in 0.24 s and 0.21 s wall.
  All five rated canary abilities resolved.
- Paired `fuzz` smoke: two cases and 64 commands in 0.06 s. PR settings
  (`--cases 32 --max-commands 512`): 32 cases and 7,207 commands in 5.97 s.
- Workspace `cargo fmt --all --check` and `git diff --check` passed.
- `uv run --no-sync python scripts/verify_plan.py run --base 2b60e5427d66714eea734e54684ad43e44cd1c8f`
  selected no local checks for the docs-only pass (0.16 s). The broader
  branch verifier, including its Python and card-root checks, remains
  deferred to CI. This checkout still lacks `maturin` and `pytest`.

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

## MTG-780 Pass 3

The Pass 2 audit matched all 285 unresolved rated rows to their exact printed
Rust programs, including back faces and meld results. The largest trigger
families were enters-the-battlefield (61), beginning-of-step (25) and casts
(22). The 35 static misses included 24 printed Ward abilities. The exact
coordinates and program dump are under
`managym/target/semantic-conformance/mtg-780-pass3/`.

The first probe changed when the sweep uses the fixtures it already has.
After the first start, a matching land play outranks pass, the opponent
saves its targeted instants for the card under test, and battlefield cases
pass through unrelated combat and priority choices to reach more turn steps.
In that probe 26 of 28 missed land-entry triggers and all 24 missed printed
Ward abilities resolved. The lands and targeted spells were already present
in Pass 2. This identifies a timing and selection gap in those families,
without treating the Pass 1 bundle as an isolated measurement of each card
fixture.

Hand follow-ups also make the prerequisite move for raid, lifegain before
entry and discard-this. A friendly targeting trigger can start directly on
the battlefield with a spell to aim at it. The focused Stormchaser Drake
witness failed from hand and passes from the battlefield. Its existing card
test confirms the rules and the friendly-versus-opposing distinction.

At `a9f7f3d5ad` (pass base `6a6029289d`), the default debug sweep completed
1,843 cases and 245,005 commands in **79.92 s** wall and **51.7 MiB** peak RSS.
It had **zero failures**, no `stopped_at`, and an empty `not_run`.

| scope | Pass 2 resolved/rated | Pass 3 resolved/rated | stacked only | never reached | applied |
|---|---:|---:|---:|---:|---:|
| all | 2,045/2,330 (87.8%) | 2,134/2,330 (91.6%) | 2 | 194 | 151/218 |
| vow | 321/382 (84.0%) | 331/382 (86.6%) | 0 | 51 | 13/31 |
| fra | 342/386 (88.6%) | 354/386 (91.7%) | 1 | 31 | 34/42 |
| hob | 232/265 (87.5%) | 248/265 (93.6%) | 0 | 17 | 8/11 |
| tla | 390/431 (90.5%) | 396/431 (91.9%) | 0 | 35 | 13/21 |
| fdn | 493/551 (89.5%) | 521/551 (94.6%) | 1 | 29 | 50/65 |
| vow,fra,hob,tla,fdn | 1,749/1,986 (88.1%) | 1,821/1,986 (91.7%) | 2 | 163 | 118/170 |

Pass 3 gains 98 resolutions and loses nine from Pass 2 (eight triggers and
the Soulcipher Board activation). No Pass 1 resolutions are lost. Resolved
coverage of statics grows by 26. Application coverage drops by three at
this seed (one gain and four losses) and stays separate from the resolved rate.

The two remaining stacks are Kaito, Cunning Infiltrator's ultimate and Koth
of the Homestead's Plains trigger. Both resolve in a scoped run with a
192-command cap instead of 128. That run changes the first and follow-up
budgets, so it shows the programs can resolve without establishing which
window the shorter sweep missed. No engine or card bug was reproduced.
Most remaining misses are triggers (131) and activations (41). The prior
misses still outstanding include 24 entry triggers (specialized entrants or
conditions, e.g. other Shrines), 20 beginning-of-step triggers and 18 cast
triggers (e.g. a prepared spell or a spell cast from exile). The nine static
misses are grants such as loyalty abilities, attachment triggers and mana.

### Pass 3 checks

- Debug `conformance::` unit filter, all 16 passed in 1.34 s (54.87 s with
  build). The origin test adds witnesses for landfall, Ward, raid, discard,
  friendly targeting and lifegain before entry.
- Debug `semantic_conformance_tests` coverage CLI filter, all three passed
  in 1.31 s (39.52 s with build). All 15 rows in `--sets jou`, the four-card
  canary and the six-card trigger witness match the full report exactly.
  The two-case fuzz smoke passed, and both formatting and diff checks passed.
- `uv run --no-sync python scripts/verify_plan.py run --base 6a6029289dfaa6d1b7f58ad3fb28176bd4a134ea`
  stopped in 0.60 s because the checkout lacks `maturin` and `pytest`.
  The broader verifier has no receipt and is deferred to CI.
