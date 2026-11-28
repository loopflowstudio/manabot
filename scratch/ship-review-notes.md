# Ship-review notes (MTG-506, 2026-11-27)

## Verbatim reply

Steer `944caa4d-4e2c-4542-a78d-c81a0d10825f` (`comment:0b2a547d-0301-4389-99bc-99f9c4869c0c`), Jack Heart:

> (1) `scratch/ship-review.html` § 1 · Maintained experiment migration to native-v3: 1a (2) `scratch/ship-review.html` § 2 · Compact vector decision records: 2a (3) `scratch/ship-review.html` § 3 · Academy Watch native-seat import (F1): 3b (4) `scratch/ship-review.html` § 4 · Pre-existing ScalarCapture seat-policy gap (F3): 4a

## Reading of the reply

- **1a** — Keep all stored `native-v2` experiment files frozen in MTG-506; adopt new `native-v3` tournament names in the next evaluation campaign.
- **2a** — Keep compact vector decision annotations and reconstruct viewer frames on demand from verified records.
- **3b** — Implement native-seat import in Academy Watch inside MTG-506 (return to `build` for Pass 7; do not file a separate Task).
- **4a** — Drop the pre-existing `ScalarCapture` seat-policy gap for now.

## Follow-up direction (2026-11-28, verbatim)

Jack Heart:

> i feel like i ave to keep saying yeah lets use bf16 . these optimization tasks should be focusedon how weactualyl want to run high throughu evals

> yeah write it down for now i guess, although i will say the rule is less bf16 ALWAYS and more generically that we need to make sure we are stacking wins, and wins need to be on by default

Recorded in `.lf/wave/infrastructure/MEMORY.md` under `## Stacking performance wins (MTG-506, 2026-11-28)`.

> ets land this task and file followup tasks for the optimizaiton work

## Outcome

- Move MTG-506 on to `deliver` with `auto` on (Pass 8 choice-capture API kept, pre-existing Pass 8 QA warts dropped, prior `1a`/`2a`/`4a` standing, `3b` completed in Passes 7–8).
- Follow-up optimization Tasks filed in `infrastructure` wave.

## Headless decision pass (2026-11-28)

Advance to delivery. Pass 8 and the subsequent compression preserved both
choosing seats, acting-viewer History, and the expanded stop coordinate
(checkpoint action 20 stops at Academy decision 35). Keep the opt-in
committed-choice API. The pre-existing SQLite lock hint and identical-build
divergence message are outside the delivered behavior, and neither warrants
a Task. The optimization follow-ups already exist as MTG-513 and MTG-514.

Engine Budget at `e0be48a1e8` retained all digests and the same step count.
The release throughput panel predates Pass 8. MTG-497 has merged with Etude
SDK 0.5.0, and GitHub reports conflicts on #643. Delivery needs to sync main,
carry forward its SDK and precision changes, and verify the synchronized
head. No additional feature build is needed.
