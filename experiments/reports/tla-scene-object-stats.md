# Explicit Scene card frames on TLA

Do explicit card frames improve playing strength on TLA decks absent from
training, including some cards absent from training main decks? I predict the
two v2 seeds will average at least 55% against their matched v1 seeds at update
400, and each v2 seed will finish within 1.05× its v1 seed's active L4 training
time. A lower score or a higher time ratio refutes the joint prediction. The
paid cap is USD 15. For each equal-time comparison, take the smaller of the
two active u400 times as the budget and use each arm's latest raw checkpoint
at or below that budget. Report the remaining seconds in each arm.

[The experiment](../tla_scene_object_stats.py) pairs seeds 60903 and 60904
across the current Scene layout and the writer at `50dd3c8fa9`. Both arms
train fresh 64-wide, four-head, two-block GRU Scene policies with the same
frontier learning settings, CUDA BF16, 16 streams, and 16-row execution
chunks. Each training run uses a single RunPod L4 and exports every 50
updates. The CUDA smoke checks train-mode collection and learner parity at
absolute tolerance 0.002 before and after a fused Adam step. Its u10
checkpoint must reopen and replay all four legs of the first held-out deal
before the four medium runs launch.

The frozen panel takes the first 64 qualifying `pools-v2` held-out pairs in
corpus order. It omits indices 5, 6, 8, 15, 26, 27, 30, 35, 38, and 49 within
indices 0–73 because at least one native deck identity appears in the 134-deck
training roster. Every pair retains its original game seed and crosses both
deck assignments and both seats. Score v2 against v1 and both arms against
the matched retained v11 u400 and `native-v4` on all 64 deals. Score each v2
u400 against its own u50 on the first 16. Draws count as half a point. Report
per-seed and pooled scores with 95% intervals from 2,000 whole-deal resamples
using seed 60992001 and the same deal indices across seed pairs. Count
invalid and replay-failed games separately, and withhold the primary score
if either seed lacks a complete replay-verified panel.
