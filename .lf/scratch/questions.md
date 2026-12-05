# MTG-601 kickoff decisions & assumptions

- **Replaced leftover MTG-780 scratch files:** `.lf/scratch/plan.md` and `.lf/scratch/questions.md` on `main` contained MTG-780's completed notes; replaced them with MTG-601's plan and decisions.
- **MTG-259 root cause is already fixed on `main`, so we witness rather than re-fix:** Both retained failures (seed 32857 / line 1349 and seed 33434 / line 2273) happened at `fe83a6b068` when `Solstice Revelations` offered `It'll Quench Ya!` via `CastDuringResolution` and popped itself off the stack (`run_frame`) before calling `begin_resolution_cast`. Commits `662e9ce96c` and `879aee0a37` already fixed the shared `CastDuringResolution` authority via `cast_caller` (CR 608.2g/m). We add directed witnesses in `tla.rs` and `target_authority_tests.rs` and leave frozen evidence under `experiments/data/mtg213/gpu-v10-20261105/` untouched.
- **Preserving `host_legal` in `require_target_relations` (`resolution.rs:1557-1561`):** Verified against official Wizards rulings for *Fiery Annihilation* (`AttachedToEarlier`) and *Witness the Future* (`OwnedByEarlier`): when the host creature or target player becomes illegal (e.g. hexproof), the dependent Equipment or graveyard-card targets also become illegal and the spell fizzles. Keep `host_legal` and lock both with directed witnesses.
- **Academy narration surface excluded (MTG-444):** `managym/src/flow/presentation_lines.rs` and `academy/ui` stay untouched per the task brief.

## Concept review

- **Challenged constraint — zero `catalog_tokens` / `content_digest` drift vs one divided-amount representation:** Biogenic Upgrade alone uses the share path (`PrintedCharacteristics.division`, `target_shares`, `PendingChoice::DivideAmongTargets`, `slot.share`, `EffectValue::TargetShare`); three cards use `TargetRequirement.division`. Assumption taken: fold the share path into the division path in this Task if the pinned pilot, `public_api.py check` and Engine Budget digests hold with the card re-authored; otherwise keep both and leave the break for a person. Reversible until the deletion lands; removing `EffectValue::TargetShare` and the card-level `division` field is the irreversible part for stored token vocabularies.
- **Fight effect keeps `split_last`:** the guard pins "two requirements, second exactly one" rather than rewriting to `active_requirement + 1`.

## Implementation

- **Pass 1 used directed debug checks.** The diff-verifier preview at `b58bd818a4` expanded to all 17 card roots and additional Rust and Python suites. The implement pass excludes whole-package tests, so no all-root run or passing verifier receipt was attempted. The original scope and directed results are in the plan.

- **Sync onto `7ecaa35f17`:** Keep the four MTG-601 scratch files as the live plan, decisions, and concept review. The incoming versions document other Tasks and remain in the main parent. The FIN rules and its conformance receipts merge unchanged.

- **Retain spell-level division:** Neither a green pinned game nor a matching public API snapshot proves an identical catalog. A dev build with the re-authored Biogenic Upgrade changed both its token row and the content digest before any share code was removed. Restored the card and the user docs to their shipped representation. Engine Budget remains with CI.

- **Compress pass:** Keep separate ordinary, Flashback, and exile witnesses in the TLA card tests. Use a constructed play grant to cast Solstice Revelations from exile through the normal cast action. The retained pilot logs supply the historical seed and combat step.
