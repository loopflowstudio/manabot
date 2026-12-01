# Open choices made without review (MTG-554 kickoff)

- A repeated snapshot points at its owner as `(frame, ordinal)` and the
  first occurrence stays byte-identical. Alternative: an observation-wide
  snapshot id written on first use as well (cleaner identity, changes every
  existing last-known stream).
- The pending token copy writer (`TokenSource::Copy`) gets the same compact
  form as departed copies, beyond the Task's `ObjectLki` wording.
- Repeated frames write no "Last known" summary line (Academy flattens
  summaries into one pending list; reversed after concept review).
- Irreversible once trained: `last known in frame` becomes a checkpoint
  token (review option 1a). Alternative 1b, an observation-wide id on owner
  and repeats, breaks every single-frame LKI stream.
- A single-faced copy of a DFC keeps the full definition (review option 2a)
  rather than a new `cannot transform` token (2b).
- The reproducers are rebuilt as constructed positions in card tests. The R2
  receipts at commit c61dad81c (branch
  `jack/mtg-540-fdn-vs-fdntla-kickstarted-self-play-800-updates`, not on
  main) were not replayed during kickoff; token counts in the plan are
  estimates from the Task's figures.

# Post-implementation review (f1d062d97), taken headless

- Fallback copies emit only pending extra exceptions (review Q1a).
  Alternative 1b: apply extras to a cloned definition and emit no
  `copy exceptions` on fallback.
- Meld-result rows compact like other rows (Q2a). Alternative 2b: keep
  copies of melded permanents on the full-definition path.
- Ship `last known in frame` with byte-identical owners for 0.3.x (Q3a,
  same irreversible choice as kickoff 1a); the 0.4.0 LKI table stays deferred.

# Compress

- Decision context requests text while building frames. Capture adds text to
  its frames after hashing the policy observation, preserving its identity.
