# Does narrowing the early self-play pool improve four-set strength?

E3 tests two independent ways to start self-play with fewer matchups. One
starts with FDN and adds VOW, FRA, then TLA. The other starts with the most
common color-pair guild and adds nearby guilds in the complete-deck Color+Macro
representation. Guild membership uses color alone. This experiment does not
separate aggro, midrange, and control within a guild.

All four arms train from scratch on the same `tla-v3` model (`w384l8`, bf16),
optimizer and rate schedule for 600 updates at seeds 40901 and 40902. The
control draws uniformly over the four sets and uses all guilds from the first
update. The other arms ramp either sets, guilds, or both. Every game stays
within a set. The ramps start after updates 100, 200, and 300 and take ten
updates to settle. The combined arm multiplies the two ramps' weights so
adding a set doesn't also make that set disproportionately likely to play
the newly added guilds. From update 310 all arms draw the same deck population.

## What we expect to see

We expect a narrow start to help early held-out strength more than endpoint
strength. Guild expansion should have the better shot at a four-set gain
because it gives the policy a simpler set of matchups without withholding
cards from entire formats. Expanding sets and guilds together may start too
narrow to help. Prior matchup curricula (MTG-175) and warm-up work (MTG-122)
did not establish a win. The single-seed FRA/VOW expansion showed that useful
four-set play was possible, but did not have a matched joint control. E1's
joint and uniform-expanding arms are the same schedule controls on an older
engine, so compare directions rather than pooling scores across E1 and E3.

Equal updates don't guarantee equal game counts, decisions, or GPU-hours.
Report those beside strength and compare each effect with the spread between
training seeds. The main score is paired four-set strength against native-v4
at u600, with 160 crossed deals per set and seed. Use whole-deal differences
within each set and seed for intervals on the two main effects and their
interaction. Report u200/u400 and the u600 cross-arm and cross-seed matches
separately at 32 deals. A deal counts only if all four legs score.
The [stored-score readout](../README.md#automated-2x2-curriculum-experiment)
shows coverage against the target, paired native-v4 effects, and the
seed-to-seed spread without rerunning any games.

## Cost and status

No scored runs yet. The study cap is $25. Training commits at most $16
for eight runs packed on shared Colab G4 capacity, above the 750 CU floor.
After training settles, the full 192-job bf16 held-out slate on rented L40S
would commit at most $14.40. Drop the u200 ladder first, then u400 if needed
to stay within the cap. No local or controller-host evaluation beyond a
bounded CPU fixture.
