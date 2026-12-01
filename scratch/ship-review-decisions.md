# Ship Review Decisions (2026-12-01)

## Verbatim reply from Jack Heart

> (1) `scratch/ship-review.html` § 1. Coupled payment search scaling on dynamic/sacrifice mana boards (bloom-tender-coupled): Drop (2) `scratch/ship-review.html` § 2. Rename Effect::return_to_battlefield to put_onto_battlefield across callers: Fix here (3) `scratch/ship-review.html` § 3. CR 701.17c face-down exile mill tracking: Drop (4) `scratch/ship-review.html` § 4. AddManaPerColor scopes by predicate rather than ObjectSelector: Drop (5) `scratch/ship-review.html` § 5. RepeatWhile has no CR 104.4b mandatory-loop draw bound: Drop (6) `scratch/ship-review.html` § 6. Three separate shapes for 'share' predicates/conditions: Drop

> then you can ship

## Reading

- `f1` (coupled payment search scaling on `bloom-tender-coupled`): Drop.
- `f2` (rename `Effect::return_to_battlefield` to `Effect::put_onto_battlefield` across callers): Fix here.
- `f3` (CR 701.17c face-down exile mill tracking): Drop.
- `f4` (`AddManaPerColor` scope): Drop.
- `f5` (`RepeatWhile` mandatory-loop draw bound): Drop.
- `f6` (three shapes for "share"): Drop.
- Outcome: fix `f2` here, commit and push, then advance to `deliver`.
