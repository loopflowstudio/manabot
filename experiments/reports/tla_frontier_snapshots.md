# Heavy snapshot replay trailed fresh TLA trophy self-play

Replaying promising positions and branching on different moves produced
policies that improved, but none kept up with ordinary `tau-x2` self-play
in head-to-head games. Even starting from an already trained critic
didn't reverse that result. The short-horizon warm start came close
against the heuristic, which would have told a different story on its own.

## What replay was supposed to buy

Prioritized level replay (PLR) picks saved positions where the critic's
prediction was off. Vine-RLOO then compares four continuations from a
position to estimate the value of the opening actions. The idea was to
spend more of each update on consequential decisions without having
to play every game up to that position again.

Two fresh `w64` runs and one warm start used 80% snapshot starts with
20-decision continuations. Another warm start used 65% snapshot starts
and played its branches to the end. The warm starts shared an update-400
`tau-x2` checkpoint with critic explained variance around 0.93. The
comparison used stored ordinary self-play checkpoints on the same trophy
split. There was no contemporaneous retrain.

## The gap was clearest head-to-head

All held-out points use 32 deals, crossing both decks and both seats for
128 policy-only games per seed and checkpoint. Fresh head-to-head points
pair both snapshot seeds with both control seeds (512 games per point).

| Snapshot arm | Final score vs heuristic | Matched control vs heuristic | Mean head-to-head vs control |
| --- | ---: | ---: | ---: |
| From scratch, 20 decisions (update 400) | 68.4% | 72.7% | 44.9% over 2,048 games |
| Warm start, 20 decisions (effective update 800) | 81.3% | 82.4% | 45.1% over 512 games |
| Warm start, to terminal (effective update 800) | 73.4% | 82.4% | 46.7% over 512 games |

From scratch, the heuristic score rose from 5.5% to 68.4%, and the policy
scored 55.9–60.5% against itself at half as many updates across the
measured points. It still trailed `tau-x2` at every matched update from 100
to 400. The short warm start nearly caught the heuristic baseline and
looked much stronger than the terminal warm start by that measure. Against
`tau-x2`, both lost at all four milestones. Each warm-start variant used
one training seed, so their modest head-to-head difference is directional.

## What the branches taught the critic

| Warm-start diagnostic after 400 more updates | 20 decisions | To terminal |
| --- | ---: | ---: |
| Terminal branches per update | 0–1 / 608 | 184 / 184 |
| Completed groups per update | ~152 | ~45 |
| Critic explained variance | 0.924 | 0.932 |
| Critic prediction standard deviation | 0.560 | 0.645 |
| Attack gap shift, opposing 9/9 | −4.27 | −3.98 |
| Attack gap shift, friendly 9/9 | +5.63 | +6.03 |
| Block gap | 1.18 | −0.50 |

Twenty surfaced decisions is only about 1.5–2 turns in these games. Almost
every short branch depended on the critic's prediction, a shaky target
early in fresh training. Starting with a trained critic made those short
branches more useful against the heuristic, and it bought about 3.3× as
many groups per update as full rollouts. The terminal arm retained a wider
spread of value predictions and slightly higher explained variance. Both
still responded to edits to the combat board. Because the fraction of
snapshot starts changed along with horizon, neither difference isolates
the effect of horizon alone.

Across the four completed runs there were no failed branches or discarded
groups. The likely bottleneck was the training signal. Heavy replay
displaced fresh full-game experience, and sibling branches had independent
library shuffles. Their outcomes could differ because of draws as well as
the action being tested.

## What would make replay worth another look

Keep fresh self-play as the default. A cheap retry would start from the
trained critic, cut the replay share to 15–30% and share library-shuffle
randomness across siblings. Then compare horizons without changing the
start mix, or train the snapshot actor only on the root decision. Look for
matched-update head-to-head gains before paying for a larger study.

The four completed Colab L4 runs cost about $3.62. Launcher estimates total
about $7.01 including evaluation and a stopped RunPod arm. Delivery alone
took about 3.5 hours on the final CPU rental, which cost about $3.25.
[Retained self-play control](tla_trophies_floor.md)
