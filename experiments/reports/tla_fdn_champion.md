**Exploratory.** Train one stabilized w384l8 candidate for 2,000 updates and measure whether it improves on the frozen joint and TLA champions on each set’s held-out trophy deals.

Each seat independently draws TLA or FDN with equal probability, then draws uniformly from that set’s playable training pools (7,859 TLA and 14,899 FDN). This gives each same-set matchup 25% of games in expectation and cross-set games the remaining 50%. Seed 65501 trains from fresh weights with the joint `fdn-tla@40902` u800 policy as teacher. Its policy weight fades linearly from 0.2 over 400 updates and its value weight is zero. Raw checkpoints are saved every 100 updates.

At u400 (end of kickstarting) and u1000 (half the target), play 32 held-out deals per set against native-v4, the joint u800 teacher, the TLA w160l8 u2000 champion and the candidate at half its current updates. At u2000, use 160 deals per set against the same four opponents. Each deal crosses decks and seats in four policy-only games. The holdouts contain 873 TLA pools and 1,655 FDN pools. Report FDN and TLA separately, with uncertainty clustered by deal. One training seed measures this checkpoint’s play and leaves run-to-run variability unknown.

Training uses Colab under a cumulative ceiling of 250 CU ($25 at the launcher’s $0.10/CU), including retries. Use `colab-g4-s4` or `colab-l4-4x-s2` as capacity and the remaining budget permit. Resume the same learner across Colab windows, counting each attempt against that limit. Evaluations run on the owned `mini-r2` pool. If the budget runs out, report the last completed milestone and its actual update.

Set the shared limit with `uv run etude limit set tla_fdn_champion --max-usd 25`. Select `--job w384l8 --seed 65501` for the Colab training launch and `--stage evaluate --pool mini-r2` for the evaluation launch.

## Run record

2026-12-02 18:20 UTC — Etude admitted `tla_fdn_champion/w384l8@65501` from `0625cde56f225a8bd3a97f8d9c982ea4aceffcf9` to the `colab-l4-4x-s2` queue with a 16-hour window. The revision includes the per-seat sampler from PR #707. Two earlier launch requests ended before training started. The L4 was busy and Colab returned HTTP 503 for the G4.

The first 1,024 settled training games included 253 TLA/TLA, 244 FDN/FDN and 527 cross-set matchups. Three hit the 96-permanent limit. Replaying their recorded Commands reproduced the same observation error at the same decision in each case. The original receipts are lines 448, 949 and 988 of `out/game-attempts/0000.jsonl` in the Etude run. They correspond to seeds 75825, 76394 and 76529 and required 112, 104 and 125 permanent rows respectively. The champion and its teacher use the trophy recipe’s 96-row limit. [MTG-548](https://github.com/loopflowstudio/manabot/pull/665) covers permanent capacity.

2026-12-03 01:55 UTC — Training reached update 259 after 7.5 hours, using about 8.9 CU so far. The L4 runs at 103 training seconds per update, so the 16-hour window ends near update 560. Reaching update 2,000 will require about three more `--resume` windows, or roughly 70 CU in total, within the 250 CU limit.

2026-12-03 04:15 UTC — Report blocked: `tla_fdn_champion/w384l8@65501` (commit `0625cde56f225a8bd3a97f8d9c982ea4aceffcf9`, attempt 1 of 6 on `colab-l4-4x-s2-6cbfb10af1ab`, deadline `2026-12-03 10:20 UTC`) is still running at update 334 of 2,000 (`14,359,528` learner transitions, `9.85 h`, `~105 s/update`, estimated `~11.6 CU` / `~$1.16` shared across 2 runs). No milestone (`u400`, `u1000`) or endpoint (`u2000`) checkpoints exist yet, attempt 1 outputs have not been delivered, and no `mini-r2` evaluation runs have started. Complete training through u2000 (or budget stop) and run the held-out FDN and TLA evaluations in `experiment-run` before writing the report.
