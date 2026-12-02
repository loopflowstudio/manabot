# MTG-609 open choices

Taken headlessly from the concept reviews' recommendations; see `scratch/plan.md` Decisions.

## Irreversible once shipped (need a person at ship-review)

1. **One published `ModelConfig.explicit_joins` field** instead of three flags.
2. **`ContinuationFrame.effect_execution_reference_positions`** on the published
   `managym` stub and every new capture. Alternative: wait for a release that
   can add a reference `TokenKind`.
3. **`ContinuationFrame.asks` / `relations.asks`** name and codes, append-only
   once shipped. Concept review 9af08999e recommends 0 inactive, 1 asking,
   2 asking for a printed mode of this frame (written only when the join holds),
   which replaces built codes 2 for a spell mode and 3 for a trigger mode.
   Taken in pass 5.
3b. **`facts.program_role`** (0 not program, 1 source program, 2 clause start,
   3 execution, 4 reference slot) replaces the unreleased `facts.is_reference`
   flag. Name and codes are irreversible. Alternative: keep the flag and append later.
3c. **`ContinuationFrame.reads_own_program` / `relations.reads_own_program`**
   (omitted from JSON when false), so empty composed programs ("up to" with
   zero modes) are distinguishable.
3d. **`ContinuationFrame.program_clause_positions`** (omitted when empty).
   This carries the writer's zero-based clause-start positions through viewer
   captures and uses the same clause order as target selection. Unwrapped
   programs use the first targeting effect as their shared clause start.

3e. **`actions.reads_own_program`** (appended column from `action_space.focus`)
   states an activation offer's miss (concept review `fb4df61dd` Q3a).
   Alternative: offers read the printed slice whenever the index is in range.
3f. **Stacked spell frames miss rather than name a profile** (Q1a): writing
   `spell_profile` on stacked frames would change a released column's meaning.
3f'. **Superseded by review `2a4aaa275` Q1a (pass 9):** stacked spell frames
   write `spell_profile` and hold for printed Adventure/Omen/back faces; the
   legacy reading masks it on stacked spell frames. Once captures carry it the
   column's meaning cannot be narrowed. Alternatives: an appended relations
   column, or keep the miss (3f).
3g. **Fresh default after the cost measurement.** The TLA control exceeded
    the preparation target on Torch and MLX. The 32-token Omen probe also
    showed a large change in frame context with a nonzero fact output weight.
    See the measured conditions in `scratch/plan.md`.

## Reversible, taken as recommended

4. References resolve through kind-10 rows on the host. `facts.program_role`
   carries the reference marker.
5. Archive header records per-table column counts so 0.3.1 archives keep loading
   (alternative: archives bound to their writing revision).
6. Pre-`asks` captures read the all-frames mean under the flag, documented
   (alternative: refuse by capture revision).
7. Programs add to their frame only, not also the player row.
8. New structural columns are host-only readings (no width change for default models).
9. Nonlinear residual `parent_projection` MLP.
10. `ModelConfig()` selects the installed catalog. Explicitly passing
    `world=None` keeps the legacy identity-embedding model available through
    0.3.x. The saved-config reader still treats an omitted flag as legacy.
11. The packed reader schedules acyclic forward parent references. The game
    and JSON capture reader still require parent-first frames. Preparation
    emits a decision-frame array only when a batch has a frame-owned question.
12. Decision context = all-rows mean **plus** the asking frame's context
    (concept review Q1a). The asking frame alone was built in `1bdc02428`
    and drops non-ancestor stack frames.
13. Frames whose text is not printed (multiple modes, inline or granted) read
    slice 0 and join clauses to their own program positions (Q2a). Passed over
    carrying printed origin through the engine.
14. Q5: an "up to" trigger with no chosen modes reads as owning an empty text
    once the engine states the miss, not as the whole modal rule.
15. Inline trigger frames report a miss independently of whether their
    source program was already projected. Pass 6 gives targeted inline
    occurrences the retained effect list in their viewer frames during
    placement and on the stack. The trigger's rules state keeps its original
    program marker.
16. Every inline trigger frame carries its retained effects (Q2a), so an empty
    program with `reads_own_program` always means "does nothing".
17. Superseded by review `0cad647cc` finding 5 (pass 10): new retained spell
    and inline program rows are written only for explicit-join readers, so
    legacy policies keep their original inputs and `max_facts` accounting.
    Alternative passed over: legacy preparation drops them (capacity still
    changes).
18. Activation equality supplies the printed ability with the offer's
    spending context before comparing. Fabled Passage exposed that layers
    attach this payment metadata even to an unchanged, cost-free ability.
    The priced cost, effects and granted or inherited origin still
    participate in equality.
19. Cast offers use the same miss column when their effective spell rules
    differ from the announced printed profile. A standalone viewer JSON
    restore has no offer witness and uses slice zero for cast and activation
    offers. Packed captures retain the witness.
20. Catalog keys with identical expanded token sequences share a slice
    row. This keeps the cached table bounded by distinct programs.
21. Activation hold-or-miss ignores the whole mana cost (review `2a4aaa275`
    Q2a), reversing "cost included" from `fb4df61dd`. Alternative: keep the
    miss and rely on the restored ability number alone.
22. Missed offers and missed stack rows read their `ability`/`mode` numbers
    (Q3). Alternative: per-offer programs (fact rows for every model).
23. A stacked back-face spell keeps its existing public definition of the
    showing face. Its catalog coordinate shares the printed slice used by
    the announcement from the front definition. Stack selector masking
    reads the bound slice row, so a capture with retained program tokens
    still keeps its selectors when it predates the miss flag.
24. Review `0cad647cc` ship-review questions, taken as recommended in pass 10:
    exact recovery uses packed captures and viewer JSON stays canonical (Q1a;
    alternative: a bound JSON policy sidecar); the 0.3.x path preserves saved
    policy inputs and capacity (Q2a); the fresh default flips only if the TLA
    control meets <5% preparation on the merge revision (Q3a; else Q3b,
    ship with cost documented, goes to ship-review).
25. Stack frames name their stack object with `stack_object_id`, carried as
    the one-based `relations.stack` join. Clause references take
    `program_role` code 5 and use `program_clause_reference_positions`.
    These names and codes are append-only once shipped.

26. The packed `retained_programs` table carries new spell and inline source
    programs for the join reader. Legacy and join policies can share one batch,
    so a writer-wide layout option cannot satisfy both readers. The frame's
    `program_requires_joins` marker preserves routing through a JSON restore.
    The packed table and marker are additional shipping choices.

27. Pass 11 (review `051c622a3`): continuation targets that are abilities
    write the stack identity on the join route only; the legacy projection keeps
    the source permanent. Alternative: change both (moves saved predictions).

28. Use the existing `relations.stack` column on target rows and add optional
    `ClauseTarget.stack_object_id` to preserve that association in viewer
    captures. Header rows still bind the stack entry represented by the frame.
    Keep the legacy source reference on the target row. The optional capture
    field is a published contract to review with the other join fields.

29. Object clause operands pool eligible targets. A player clause operand
    uses the first eligible player, in resolution order. The operand keeps
    role 5 and its selector token identifies which rule it follows.

30. Review `ebe08cd60` (pass 12): text renders an ability target by
    `ClauseTarget.stack_object_id`'s stack alias, falling back to the source
    reference for witnessless captures. Alternative passed over: derive the
    alias from the permanent and ability index (ambiguous for two activations).
31. Stack association completeness moves into native `stack_associations`
    so JSON recovery, packed preparation and text share one admission.
    Alternative passed over: fill missing frame IDs by position (ambiguous
    under valid reorders).
32. Use the same ability alias in the stack summary and continuation
    relations. Check completeness on packed header joins as well, since a
    packed archive can be opened without its original viewer JSON.

33. Review `253193dac` finding 4 (exact-capture provenance) is held for
    ship review (Q1a/1b) instead of pass 13: it adds a published capture
    field. Alternative passed over: build it in pass 13 as recommended,
    which commits the field before the capture contract is reviewed.
    Findings 1–3 go to pass 13.

34. Store the retarget operand by execution token position. The same legacy
    slot can denote two activations from one source in one occurrence. Each
    token's packed fact row owns its stack join while the kind-10 row keeps
    the source. Adding exact slots would change saved policies' token values
    and relation counts. Include the optional position map and packed column
    in the capture contract at ship review.
35. The resolving ability owns its printed coordinate or retained program at
    the root scope. Child scopes receive context through their parent join.
    Keep the legacy per-scope facts for the programs saved models already see.

36. Review `440caf0ff`: the Omen profile authority (a removed or zeroed
    `spell_profile` silently reads the front spell) joins Q33 at ship review
    with the completeness promise; both are one capture-provenance field
    decision. Alternative passed over: build it in pass 14, committing the
    field before review. Pass 14 takes only the spell-resolution link, which
    reuses `ContinuationFrame.stack_object_id` on the resolution root rather
    than adding a field. Alternative passed over: copy the spell program onto
    the root (second owner, double fact budget).

37. Pass 15 compares `origin/main` on the isolated Fabled Passage position.
    The joined and legacy controls give the same readout gaps with or without
    the other five positions, so one row suffices. The baseline uses the same
    program tokens and references in its frame layout. It sets `world="world"`
    explicitly because the baseline's default has no semantic program catalog.

38. Review `8ef4a9110`: findings 1 (ability header source), 2 (text
    execution-only links) and 4 (MLX bf16 readout over tolerance) go to
    pass 16; 3 and 5 stay at ship review (Q1, Q2). Source binding uses the
    stack's existing source join. Alternative passed over: infer occurrence
    from definition, source or row position (loses two activations of one
    permanent).

39. Pass 16 compares supplied object joins and uses the existing definition
    check for a departed source. The capture-completeness promise remains Q1.
    In MLX, float32 starts at the relation reduction and ends where context
    joins the object and action streams. The eight parity cases pass with
    the current checkpoint and tolerance contracts.

40. Review `167a9710f` finding 1 (exact stack-target ownership: frame and
    viewer stack targets can disagree; execution operand source unchecked) is
    held for ship review under the plan's stop rule rather than built as pass
    17. Every pass since 12 has closed one cross-record gap and the next review
    found another; they are one question of what an exact capture promises
    (Q1). Alternative passed over: pass 17 builds the check, which the review
    marks as this work and which is about one pass.

41. The compression pass preserves the pass 16 capture contract and fresh
    default. It shares the existing stack ownership checks across readers.
    The exact-target and timing decisions remain at ship review (Q1 and Q2).
