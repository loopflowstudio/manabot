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

Cards with no behavior test naming them: 11, of which 6 are back faces whose front face is tested (Kindly Ancestor, Distracting Geist, Gutter Skulker, Mischievous Catgeist, Wolfkin Outcast, Wedding Crasher). New tests for the other five except Weaver of Blossoms' nightbound face:
`vow::graf_reaver_exploits_to_destroy_a_planeswalker`, `vow::apprentice_sharpshooter_trains_beside_a_bigger_attacker`,
`hob::the_mountain_kings_return_chapter_two_reanimates_a_small_creature`, `hob::great_gilded_boat_recruits_when_you_attack` — all pass. No real bug found, so no Task filed.

Not yet done: a per-row check of the 646 cards that some test names. Naming isn't proof the specific ability is exercised; `all.rs` lists names wholesale.
