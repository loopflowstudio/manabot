# What explicit card frames buy Scene on TLA

**Keep card frames opt-in.** The expanded layout beat the earlier Scene
layout at u200 on held-out TLA (54.3%, 95% CI 50.8–58.2), but that edge
faded at u400 (51.0% [47.7, 54.1]). At a matched active-time budget it
scored 43.4% [40.0, 47.3]. The early lead did not translate into better
play for the time spent, or into stronger zero-shot play on FDN.

Card frames put rules-derived stats on each visible card occurrence.
The expanded layout can also project remaining sideboard inventory for a
seat with a disclosed decklist when its disclosed main deck or a visible
object can access cards from outside the game. Active offers, selections
and public reveals have their own nodes. The comparison tests this layout
as a bundle. It does not isolate which fields the policy used.

## What changed on held-out TLA

The earlier layout (v1) and expanded layout (v2) each trained two fresh
w64l2 packed-GRU seeds with CUDA BF16, 16 streams and 16-row execution
chunks. Each run had its own L4. The main panel has 64 deck-disjoint deals
per seed and matchup, crossing both seats and deck assignments. The
own-u50 progress check uses 16 deals. Intervals resample whole deals
with shared deal indices across the seeds.

| First policy vs opponent | Seed 60903 (95% CI) | Seed 60904 (95% CI) | Pooled (95% CI) |
| --- | ---: | ---: | ---: |
| v2 u200 vs v1 u200 | 52.7% [48.4, 57.0] | 55.9% [50.4, 60.9] | 54.3% [50.8, 58.2] |
| v2 u400 vs v1 u400 | 53.5% [48.4, 58.6] | 48.4% [43.8, 53.1] | 51.0% [47.7, 54.1] |
| v2 u350 vs v1 u400, equal time | 43.0% [38.3, 48.0] | 43.8% [39.1, 48.4] | 43.4% [40.0, 47.3] |
| v2 u400 vs v11 u400 | 52.3% [48.0, 56.6] | 55.9% [50.8, 60.9] | 54.1% [50.8, 57.4] |
| v1 u400 vs v11 u400 | 55.1% [50.0, 60.5] | 53.9% [48.8, 59.4] | 54.5% [50.8, 58.4] |
| v2 u400 vs native-v4 | 17.2% [12.9, 21.9] | 18.4% [14.1, 23.0] | 17.8% [14.3, 21.5] |
| v1 u400 vs native-v4 | 16.8% [12.5, 21.1] | 16.4% [11.7, 21.5] | 16.6% [12.7, 20.9] |
| v2 u400 vs own u50 | 79.7% [65.6, 92.2] | 82.8% [71.9, 92.2] | 81.2% [73.4, 89.1] |

The larger observation did not prevent learning. Both v2 seeds improved
against their own early checkpoint and both layouts scored around 54%
against retained v11. Neither layout came close to the native heuristic.
The early head-to-head signal does not show whether the extra fields
improved specific plays, such as choices involving sideboard access.

## Paying for the extra information

| Seed | v1 active s at u400 | v2 active s at u400 | v2/v1 | v2 unused s at matched time |
| --- | ---: | ---: | ---: | ---: |
| 60903 | 3,302.03 | 3,483.77 | 1.0550× | 187.54 |
| 60904 | 3,366.90 | 3,543.97 | 1.0526× | 200.01 |

Warm active time rose from 3.179 to 3.254 ms per retained row in one seed
and from 3.182 to 3.346 in the other. Observation encoding and collection
preparation were both slower with v2. V2 also retained more rows by u400
in both seeds. With saves every 50 updates, the latest v2 checkpoint
inside each v1 budget was u350. The unused time means the fixed-budget
loss measures the available checkpoints, not what v2 would do at the
exact same second.

All four runs finished with no unreadable training games. All 3,200 games
in the main TLA readout scored and passed Command replay. Etude estimated
USD 0.41 committed for the rentals. The final bill was pending and scoring
used local CPU. With frames off, the tested object value buffers matched
the earlier writer byte for byte. Decision metadata and program tokens
added 104 bytes per 16-decision packet. CPU wall-time cost was unresolved.

## Zero-shot FDN

| First policy vs opponent | Pooled u200 (95% CI) | Pooled u400 (95% CI) |
| --- | ---: | ---: |
| v2 vs v1 | 48.8% [45.3, 52.3] | 49.0% [45.5, 52.1] |
| v2 vs native-v4 | 19.3% [15.6, 23.2] | 22.5% [17.8, 27.1] |
| v1 vs native-v4 | 20.7% [17.0, 24.4] | 23.8% [19.7, 28.1] |

Of the 262 distinct FDN main-deck card names, 257 were absent from the TLA
training main decks. Nine normalized program-word keys were missing from
all eight saved vocabularies, so the ordinary reader used zero embeddings
for them. Both layouts lost to the heuristic, and neither head-to-head
interval distinguishes the layouts. All 3,072 FDN games passed Command
replay. This is transfer with the saved vocabulary, not a test with
fully covered card text.

Revisit frames if matched-time gains survive denser checkpointing on
both TLA and another set. Pair that test with decisions that actually
use the added fields, so a stronger score can be tied to what the model
learned. The [experiment declaration](../tla_scene_object_stats.py) retains
the TLA schedule and checkpoint selection.
