# Open questions (MTG-695)

1. **Should an arm forked from a learner milestone read columns added after its
   parent?** Assumed **no**: the fork is the parent's model, as for a policy
   start (concept review recommendation). This departs from the Task text asking
   for freshly initialized new columns/bins. Alternatives: widen for learner
   files only (previous plan), or widen as a separate Task for both kinds of
   start.
2. **May the learner milestone carry the policy's full lookup buffers
   (~11.5 MB program table at local size) so one binder serves both starts?**
   Assumed **yes**. On-disk format: hard to change once parents are published.
   Alternative: ~215 KB subset that forces current card programs on a fork.
3. **Does a learner fork keep a published policy's exact-deck binding?** Assumed
   **yes** for a recorded milestone. `validate_checkpoint_world` compares naming
   vocabulary and content among the non-schema fields. A fork from `world=None`
   can read an additive input prefix, and catalog drift that changes the binding
   stays subject to the same refusal as its sibling policy. Earlier milestones
   still use their original readings and buffer checks.
4. **Must any parent with record-less learner milestones (written between
   `7b115505f` and this change, unreleased) fork with warm Adam?** Assumed
   **no** (concept review recommendation): refuse them and point at the
   sibling raw policy with `warmup_updates`. If yes, keep the exact-match path
   tagged `# compatibility: remove in 0.4.0`.
