# Assumptions & Passed-Over Choices (e76818 kickoff)

1. **`w384l8-g4` checkpoint variant & update (`00001600-raw.safetensors`):**
   - `g4_champion_credit/champion-u4000@65501` saved checkpoints every 100 updates and stopped at `u1,692`, so `out/policies/00001600-raw.safetensors` is the latest saved policy checkpoint. We chose `-raw` over `-ema` to match `w64`, `w384l8`, and `g4_champion_credit`'s own Etude evals (which all evaluate `-raw.safetensors`). Passed over evaluating `-ema` separately.

2. **Compiled vs. eager CUDA decided by a 1-deal Pass 1 probe (`>= 15%` speed gate):**
   - Rather than blindly committing to compiled CUDA (untested on Inductor/CUDA after MTG-759, with a known `recompile_limit=8` risk on optional branches) or blindly skipping compiled CUDA (potentially leaving ~1.5–2× search throughput on the table), Pass 1 runs a cheap (~$0.35) 6-shard, 1-deal head-to-head probe across all three deployments and commits the winning mode for Passes 2–3. We also warm `B>=2` outside the decision clock when `compiled=True` so cold compilation doesn't corrupt decision 0 latency or trip `CHOICE_SECONDS = 120`.

3. **Placing `compiled: bool = False` on `SearchDeployment` + `Stage` instead of `SearchExecution`:**
   - Keeps `SearchDeal` serialization and existing eager match keys untouched while reusing `environment.config["execution"]["compiled"]` and `timing_issue()`'s existing compilation-mode guard.

4. **Confirmation panel size (`208..239`, 32 fresh unexposed deals, with a 24-deal budget safeguard on `2.0 s` only):**
   - `208..239` is the full contiguous unexposed slice inside `CONFIRM` (avoiding MTG-739's `240..271` and MTG-794's `280..379`) and preserves `RESERVE = 380..435` for future promotion studies.
   - Passed over running a full 64-deal confirmation (`208..239` + `380..411`) across all three deployments because 64 deals at `2.0 s/dec` alone would exceed the remaining ~$16.97 of `search_ladder`'s USD 20.00 cap. If post-Pass-2 remaining cap is `< $8.00`, trimming only the `2.0 s` confirm batch to `208..231` (24 deals, 96 legs) keeps every deployment and rung confirmed strictly under USD 20.00.

5. **Scoping `mirror_tree` to a `0.5 s` `vs raw` screen check on `w64` and `w384l8`:**
   - MTG-738 and MTG-794 already showed `flat_mirror` beating `mirror_tree` on `w384`. Including a 1-shard `mirror_tree@0.5s vs raw` screen on `w64` and `w384l8` refreshes the `("w384l8", 0.5, "mirror_tree")` `FROZEN` entry at `beta = 0.02` and checks whether `w64` + `beta = 0.02` changes the verdict without spending slots on `0.1 s`/`2.0 s` tree rungs or a blind direct duel.

# ml-review plan pass (2026-12-06)

6. **Deployment name `w384l8-g4`, not `w384l8-champion` (permanent once Pass 1 runs):**
   - The deployment name is baked into Etude tournament names, which are frozen evidence. `w384l8` already comes from `tla_fdn_champion` and the current report calls it "the champion deployment", so `w384l8-champion` would give two "champion w384l8" deployments. Chose the source-experiment qualifier (`g4_champion_credit`). Change it before the Pass 1 commit if another name is wanted; afterwards it stays.

7. **A rung is a mean-latency band; the p95 clause leaves `Timing.meets`:**
   - This changes a method rule recorded by MTG-738 (`p95 <= 1.25 x target`). Flat mirror's forced-decision skips make p95/mean about 2.5, so no flat budget can pass it; `calibrate` already stops on mean alone. p95 stays a reported column. Passed over: timing only searched decisions (changes what "seconds per decision" means across every earlier report) and keeping the clause (every calibrated rung prints `missed`).

8. **Screen leases packed by tier instead of by deployment:**
   - Same lease count and cost; makes screen co-tenant load match confirmation load. Passed over per-deployment batches (2A/2B/2C as first written).

9. **The 2.0 s screen (Batch 2D, ~USD 3.50) is kept:**
   - `calibrate` needs all 16 screen deals and `FROZEN` holds only measured screens. Passed over: extrapolating the 2.0 s budget from the 0.1 s and 0.5 s points and letting confirmation measure it, which would free enough to run the heavy confirmation at 32 deals but freezes an unmeasured budget. If the cap forces a choice, this is the cheapest thing to give up.

10. **Use an explicit study source when Etude selects the saved remote server.** After unsetting `ETUDE_SERVER_URL` and `ETUDE_SERVER_KEY`, the installed 0.5.3 client still selects the saved launcher and rejects source inference (`a server launch needs --source`). Supply `--source r2://manabot/jobs/search_ladder` for study state and keep the launcher storage at `r2://manabot/jobs` for the pinned cross-experiment checkpoint grants. This changes no stage or worker scoring identity.
