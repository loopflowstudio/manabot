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

5. **(Review of `4c5dfaf13`) Has a parent been launched from `main` since
   `7b115505f` whose earlier record-less milestones must fork warm?** Now more
   likely: `f522d5796` made milestones default. Assumed **no** (refuse, land
   before next launch); yes restores the exact-match path with a removal marker.
   Q3 cost note: buffers add ~5% to a 250 MB recipe-size milestone.

6. The compression pass keeps the milestone format and the fork semantics
   chosen above. Both backends construct the learner from the admitted raw
   policy and initialize EMA from it, so restore installs only the parent's
   recorded EMA and Adam state.

7. Publication uses GitHub's `main` as the PR base. The local `main` used
   by `lf sync` also carried unpublished ML research workflow changes. The
   Task branch restores those paths to the GitHub base to keep them out of
   the PR diff.
