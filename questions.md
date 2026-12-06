# MTG-785 assumptions and reversible choices

1. **Experiment and report paths:** Named `experiments/tla_scene_allocation.py`, `experiments/reports/tla_scene_allocation.md`, and `tests/eval/test_tla_scene_allocation.py` to match existing Scene experiment naming (`tla_scene_encoder_2x2.py`, `tla_scene_timing.py`, `tla_scene_object_stats.py`). Reversible before first Etude launch.
2. **Budget and placement.** USD 20 is the whole ceiling. Split it as training ≤ USD 16 (7 × USD 2.28) and scoring ≥ USD 4, with each job's `max_hours` derived from the remaining lease minus startup and a 3.5 h scoring reserve (≈ 12.7 h if queued at 21:00 UTC). Alternative passed over: keep 15 h × USD 2.85 and rent a second G4 for scoring. That leaves USD 0.05 for scoring, which would need the ceiling raised. Same-machine timing still requires the actual placement receipts; raising the ceiling or accepting a split across G4s needs a decision before spending.
3. **`program_depth` validation on non-Transformer encoders:** Require `program_depth >= 1` and reject `program_depth != 2` when `encoder != "transformer"` so GRU callers cannot silently pass an ignored depth. Legacy checkpoints without `program_depth` or `mlp_mult` backfill `(2, None)` when absent from both `architecture` and `agent_hypers`.
4. **Standing control.** Use the standing recipe with the requested execution overrides. Set the optional combat probe cadence to zero across all arms. This preserves a common instrumentation cost and avoids reading v11 layout columns from a Scene at update five.
5. **Evaluation.** Keep the requested 64 TLA deal indices. Use the frozen filtered FDN ordering, explicit BF16, CUDA, a 300-second limit per leg and two replay workers. Inspect the resolved pairing and keep incomplete deals unscored.
6. **Parity.** Reuse the existing assertion on reduced observations at each actual paid shape. The setup duration and full-grid resource use are estimates until measured on the G4.
7. **FDN selection.** Use the equal-time TLA checkpoint hashes for two or three Scene finalists and v11. Record the selection separately from the frozen TLA scoring source so FDN can be scheduled after TLA without invalidating existing results.
8. **Legacy continuation.** Keep the historical effective shape’s training-input hash stable. Store new keys explicitly in portable policy receipts and retain the complete training state for any future u4000 continuation.
9. **Slice boundary.** Finish model admission, continuation and CPU parity first. The experiment declaration and its production setup gate are the next pass. Use the existing 16-row native fixture rather than a full local rollout to compare the exact d=32 and d=64 arm shapes.
10. **Stack sync.** Keep MTG-785's plan as the active scratch plan. Link the incoming MTG-737 evidence in its report and ledger without importing that study's separate scoring queue.
11. **Live placement.** The dry quote rejected the launch at the template machine limit. Keep the named-machine condition rather than queueing opportunistically into the second G4. Recompute the lease window from a new placement receipt. No jobs were queued and no cost was incurred.
12. **Placement updated.** The fresh direction and live quote admit the seven free slots on the second G4 as one cohort. Use 11.9 hours from that machine's lease, keep the $20 stored limit, and verify actual placement separately.
13. **Publication sync from MTG-737.** Keep this sweep's active plan and concept review. Use the target's shared QA, ship-review and tour slots, which this sweep has not used. The parent study's prior scratch notes remain in `31333ef7a9`. Keep one parity gate and read the incoming packed schedule there, with the sweep's custom depth and board FFN intact.
14. **Engine baseline.** Restore the target's engine tree and adjacent engine-only docs, tests, and QA artifacts. The earlier merge `0ed189388e` had dropped upstream rules coverage, including the Layer 6 keyword ordering fix. MTG-785 has no engine delta or replacement conformance receipts.
15. **Failed CUDA gates.** Leave the four passing jobs on their original leases and retain any delivered milestones. Do not loosen the gate, retry the three failed jobs, or use the survivors as a substitute for the seven-arm TLA ranking. The next decision is whether a verified regrouping repair and a budgeted replacement cohort are possible, or whether to read the surviving arms as an explicitly partial screen.

16. **Built review.** Preserve all seven original run identities and read the four survivors as a possible partial cohort only. Treat the CPU scalar-projection discrepancy as a local diagnosis. The Blackwell discrepancy has a different failing row and optimizer step. Reuse the existing scoring selector if a partial readout is chosen. Settled spend, the repair source and any new quote determine whether a replacement fits. No replacement or partial scoring was launched during review.

17. **Partial scoring selected.** The four original run addresses and their
    paid source now live in
    [the scoring selection](../../experiments/tla_scene_allocation_scoring.json).
    Do not retry from the repaired checkout or combine its future runs with the
    paid cohort. It has a different card world and training-input catalog.
    Run the selected stage through the launcher. The selection declares only
    scoring jobs. The scorer uses the original callbacks and checks their
    source, native-v4 and the loaded card world before any games. Leave the
    pinned runs untouched.
    The original w256l8-p4 prediction and both isolated depth contrasts are
    unavailable. The Blackwell error needs a separate, same-source attribution.

18. **Replacement identity and cap.** Allocate fresh `-critic-fix` job names
    under the same study and seed because Etude will not admit the old addresses
    as fresh learners. Budget USD 1.65 per arm across four attempts, USD 0.50
    for the shared-slot parity probe, and USD 4.00 for scoring. Start with a
    10-hour training quote and shorten if the live placement costs more per slot.

19. **RunPod replacement window.** Use 3.9 hours as the first cohort quote on
    `rp-pro6000-s8`. Do not treat provider availability as an existing shared
    slot. Keep the USD 0.50 probe cap and USD 4 scoring reserve. No `mini-r2`
    scoring is selected. If it is needed, split it one checkpoint per `EvalJob`.

20. **Replacement startup.** The separate parity probe is skipped. Retain its
    checks in each arm's setup, and use the already committed replacement
    declaration as the paid source. Keep the 3.9-hour window if the new quote
    still fits the seven slot caps and USD 4 scoring reserve.
21. **Freeze once for the cohort.** The first Etude source-preparation lease
    expired while fetching origin history per arm. The retry shared one
    verified `SourcePosition` for the unchanged revision across all seven
    requests. It did not change the job definitions or run addresses.

22. **Gate tolerance (reverses 15, needs approval).** Review at `5d965edb85`
    recommends bounding the regrouped BF16 critic at `1e-2` instead of `2e-3`,
    keeping `2e-3` for same-grouping agreement and for regrouped legal
    log-probabilities, and giving v11 the same regrouped check. Evidence: every
    shape that failed the Blackwell gate on one source passed on the other, and
    CPU BF16 at initial weights is already 0.0028–0.0037 from float32 in five of
    six shapes. Alternative passed over: keep tracing the board path for a site
    to move to float32. No paid launch should rely on the new bound before a
    person agrees.
23. **Screen length and ceiling (open).** A seven-arm u800 cohort quoted
    USD 11.16 and fits under USD 20 with the scoring reserve only if settled
    spend is below USD 4.84. Best guess: run to u400 with saves every 50
    updates. Raising the ceiling to USD 25 keeps u800 and needs a person.

24. **Sync onto main.** Keep the active allocation plan and review as ignored
    local notes under main's scratch policy. Keep main's independent printing
    encoder and Scene-only recipe, with the allocation dimensions and parity
    gate carried forward. Historical run identities and receipts are unchanged.

25. **Use a grouped window after the current attempts close.** The 06:57 UTC
    deadline was per attempt, not per cohort. The existing six learners
    re-entered setup on the same rental, with no positive raw checkpoint at
    07:00 UTC. Leave them running. The candidate uses a three-hour ceiling
    and caps derived from the seven-way share at USD 2.75/hour plus startup,
    so shortening the window also lowers the declared budget. Etude refused
    the three-hour quote with about USD 13.95 still committed. Requote after
    settlement, retaining USD 4 for scoring. The USD 20 ceiling and the
    approval gate in assumption 22 are unchanged.

26. **Read the live six-arm cohort (reverses 15, needs agreement).** Review at
    `3da93c6ca9` found the six `-critic-fix@40902` learners resuming across
    attempts and on pace for u100 by about 08:25 UTC on December 6, billed at
    the grouped share. Best guess: score those six from `efec347c4326` plus a
    roster pin and report a partial screen without w384l8-p2-m4. Alternative
    passed over: the seven-arm `-u400` rerun, which needs about USD 13 against
    about USD 10.5 left, reaches u150–u360 in three hours, and repeats six
    live arms. Assumption 23's USD 25 ceiling question applies only to that
    rerun.
27. **Seventh arm (open).** Buy w384l8-p2-m4 alone only if w384l8-p6-m4 is
    competitive in the six-arm table. It would use the new critic bound, so
    it also waits on assumption 22.

28. **Wait for durable roster evidence.** Keep the scoring pin unchanged
    until the replacement runs close and the positive raw milestones are
    visible in R2. Launcher update counters alone are not scoreable
    checkpoints. Assumption 26 still governs a partial screen.


29. **Approved grouped u800 cohort (supersedes 22–28).** Use 11.5 hours,
    the shorter approved window, to preserve about USD 8.50 for scoring after
    prior commitments and the seven USD 4.62 caps. Keep all arms past u100
    and keep the 4,000-step learning schedule unchanged. The new primary
    scores only the seven fresh addresses. The earlier six u100 checkpoints
    can supply a separate native-v4-only readout on their own source, if
    `mini-r2` can run it without paid capacity or delaying the u800 launch.
30. **Skip the archived `mini-r2` u100 early readout (reversible, review at `b2c0eef278`).**
    Pass 12 confirmed the archived CUDA-only scorer cannot run as-is on
    `mini-r2`. Because all seven `-u800@40902` runs are already live on the
    newer `90b35f24dd` card world with no u100 pruning, authoring a separate
    CPU/float32 scorer rooted at `efec347c4326` for six of seven arms
    (`w384l8-p2-m4` missing) cannot prune any run or share match keys with the
    u800 trajectory. Best guess: skip it and rely on the real u800
    `trajectory-native` stage on closure; reversible if a quick preview before
    05:00 UTC Dec 7 is still wanted.
31. **Score with 4 parallel CUDA workers on `rp-l40s-s6` (reversible before first TLA match, review at `b2c0eef278`).**
    A single `workers=1` `EvalJob` (3.5 h, USD 4.00) fails a solo
    `--rent rp-pro6000-s8` quote (`3.75 × USD 2.69 = USD 10.09 > USD 4.00`
    and `> ~USD 8.50` remaining) and wastes 7/8 of an 8-slot Blackwell.
    Removing `workers=1` lets Etude 0.5.3's `_lanes` spawn 4 parallel CUDA
    workers (`max(1, min(4, cpus // 3))`), and targeting `--rent rp-l40s-s6`
    (~USD 1.09/h live, USD 1.50/h cap, 12 vCPUs, 48 GB VRAM, SM 8.9 CUDA BF16
    FlashAttention) with `max_hours=2.0, max_usd=Decimal("3.40")` is priced
    to cover one stage at a time. Actual runtime, settled spend and the next
    reservation determine whether all four stages fit the ~USD 8.50 reserve.
    Keep the scoring source fixed once the first TLA match plays.
32. **Use the paid engine for all four stages (reversible before first match).**
    Apply the scorer changes from `9b49effb62` on the `90b35f24ddd8` base.
    Do not score on the synced `9fe7ef5458` engine, which changes TLA/FDN card
    definitions and Scene projection. Reopen at least one checkpoint per
    policy family against the paid card digest before the first quote. Keep
    the branch synced to main for the eventual report and code review only.
