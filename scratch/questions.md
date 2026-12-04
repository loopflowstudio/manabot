# Open questions

## 1. Where "whose" lives — resolved

Settled by Jack Heart (2026-12-03): keep `controlled_by` / `owned_by` on the
`TargetSpec` clause; pass 5 moves triggers and `Scope` onto the same form.
Ship-review need not re-ask. Background:

The brief says "with a CardPredicate for owner and controller". The concept
review (2026-12-03) recommended clause-level `TargetSpec.controlled_by` /
`owned_by` instead; the plan builds that (design choice 1). Alternatives:
fields on `CardPredicate` with a threaded `ObjectOwnership` perspective, or
that plus retiring `Matching.controlled_by` / `Scope` control variants in this
Task. Placement fixes the learning-token layout of every targeted ability, so
changing it after merge costs a second declared pilot break.

## 2. Pass boundary

Migrate the engine and cards together. The engine's test build links the
card catalog, so removing the enum and migrating the catalog in successive
passes would leave the first pass unable to compile.

## 3. Player Auras from the VOW sync

Use the same clause-level player selector for targeting and Aura attachment.
The Aura keeps its existing attachment protection check when entering or
already attached.

## 4. Branch descriptions and admission queries

Keep each branch together in the formatter so combined phrases such as
"spell or permanent" survive. The formatter uses branch-level queries for
the eligible kinds and reads the target count for wording. The legality
queries apply the same kind rules to the candidate's observed or live data.

## 5. Candidate lifetime

Casting and retargeting can borrow the board while scanning candidates. Callers
that need a list across a choice collect the legal offers. The directed
order test uses overlapping branches across every supported domain.

## 6. Pass order after the composed-values sync

Finish pass 7 first because the sync already integrated its evaluator. Run
passes 5 and 6 on that base and refresh the pinned pilot once, after the
vocabulary changes.

## 7. Shared ownership and Play

`ObjectOwnership` holds the two clause-level actors. Targeting, trigger
subjects, battlefield scopes and their matching exclusions share it. The
scope keeps explicit variants for selectors that depend on a chosen or
targeted player or combat damage.

The Play cast gate assumption failed. `GameSession` publishes a plain cast
offer for Snakeskin Veil and rejects candidate answers. One-step Play
requires changes to offer publication and Command binding. The plan records
the affected authority and the observed prompt.

Refresh this Task's active conformance receipts for its final vocabulary.
The receipts already on main retain their recorded revisions.

## 8. Pass 6 after the second concept review (2026-12-04)

Headless choice, for ship-review: delete the compound gate's clause-shape
condition here, rename `ObjectOwnership` to `Whose` before the vocabulary
ships, and defer one-step cast in Play as its own Game Task. The deferral
revisits the 2026-12-03 direction that put the Play cast gate in this Task;
that direction rested on the gate driving Play, which it does not. Details
under `## Deferred findings` in `scratch/plan.md`.

The compound projection already binds stack spells and abilities by exact
identity. We reused the decision context's stack labels and render IDs for
their candidates. The cases use Snakeskin Veil, Counterspell, Bolt Bend and
Zombify to exercise the existing cast and target Commands.

## 9. VOW sync

Wash Away keeps its cast-origin restriction on the spell target clause. The
heuristic treats unknown cast origin as possible, and the rules engine checks
origin when offering or rechecking the target. The catalog uses the current
Task's receipt filenames for the refreshed evidence. Main's VOW receipts
retain their recorded revision.

## 6. Ship-review dispositions (Jack Heart, 2026-12-04)

Findings answered on the ship-review page: (1) pass 5 one spelling of "whose" — Fix here; (2) pass 6 Academy one-step cast gate — Fix here; (3) pass 7 source power in target bounds, now after MTG-622 merged — Fix here; (4) five open Tasks using the retired enum spelling — Drop. Questions 1 (pass order) and 2 (draft PR timing) not yet answered.
Answered 2026-12-04 ("a a"): (1a) sync main first, then passes 7, 5, 6; (2a) publish a draft PR now so CI timing covers passes 1–4.
