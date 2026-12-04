# Deck-builder RL reward comparison

Exploratory MTG-349 experiment: compare frozen-player opening-value rewards with complete-game rewards, initially after imitation and now from a random builder. This is a local prototype run, not a replicated playing-strength claim or evidence about the original frozen player's training world.

## Random-start rerun, 2026-11-14

Jack Heart: "I do think we should launch one experiment, which is just redo what we just did but with no initialization".

Both arms use the same randomly initialized width-64, two-layer, four-head name-embedding SequentialBuilder (Torch seed 0); neither loads imitation weights. The imitation KL term is disabled (coefficient 0). This differs from the preceding imitation-initialized runs' coefficient 0.01. Everything else in the learning rule remains the existing prototype: 16 pools × four sampled builds/update, leave-one-out reward baseline, batch advantage normalization, Adam 1e-4, gradient clipping 1, exactly 40 picks and greedy evaluation. Dropout remains disabled during both rollout and gradient evaluation, as in the previous run.

Training uses the same 776 TLA trophy pools and 100-list reward field. Final-deck evaluation uses the same 90 pools and separate 34-list opponent field, ten games/pool, with the existing pool-keyed deal, seat and opponent schedule. The game player is unchanged and frozen. Each arm uses seed 0, but training schedules are not identical between arms because their differing reward-sample counts advance the shared schedule RNG differently; evaluation schedules are paired.

Game arm: 64 updates, one complete game/build (4,096 scheduled training games). Value arm: 960 updates, eight opening-value samples/build (491,520 scheduled reward samples). The value reward is read at the hero's first own published decision; reaching that point can require opponent actions. Retain both update-count and measured CPU/wall axes; these are different exposure budgets, not equal-cost endpoints.

Both run on mini-heart.local in ~/src/manabot.mtg-349-score/out/rl-scratch-20261114 with two reward workers/arm and single-threaded numerical libraries. Prior evaluations remain running. The laptop is heavily occupied; same-host arms make their measured CPU times more useful than comparing laptop time with mini time. No rental or paid service was launched. Execution identities and exact commands are retained in launch.json there and scratch/random-start-launch.json here; scripts/native/checkpoints/data are hashed in that receipt, and the four original prototype scripts are copied under source/ for retention. Source checkout base a289fe066b9128639238574c8b83f6da528aa8df; prototype scripts are uncommitted, so this is not a committed Etude experiment identity.

After each arm trains successfully, its shell continues into actual-game evaluation. Game checkpoints: 0, 64, 16, 32, 48. Value checkpoints: 960, 64, 256, 16, 32, 128, 512. The shared random baseline is scored once in the game-arm schedule. Every evaluation also records opening value on the scheduled deals. No after-training win rate is available at launch.

Game failures use the existing ledger (25% threshold over 1,000 attempts with 1,000-attempt warmup). The separately filed cbb005 tracks abrupt worker death bypassing ordinary game-error accounting; this rerun enables Python fault handling but does not claim that defect is fixed or silently restart a broken pool.

Launch verified: both arms wrote their update-0000 checkpoint; value arm completed update 1 with 64 rewarded builds, zero failed samples, mean opening value -0.25121. Game-arm first reward batch remained in progress on the initial read. Both initial checkpoint tensors will be checked for equality before interpreting results.
