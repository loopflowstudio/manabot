# Open questions (MTG-539)

- Read high-level play as mythic 17Lands ladder games for the primary sample
  and actual pro matches through archived feature coverage. No public
  action-level pro corpus surfaced in the survey.
- Use lethal turns as the first family. Earlier turning points need a
  different test of what constitutes the right play.
- Retain unresolved cards and mechanics verbatim as gaps. Survey engine edit
  opportunities without adding new state injection in this Task.
- Use the standalone Claude CLI for written coverage. The Doppler projects
  checked in planning lacked an OpenRouter key.
- Stack on MTG-535 for the one `Position` and `prove` implementation. A
  permanent identifies a card by name or a token by catalog key. A repeated
  token display name is an ambiguity because the source omits the variant.
- Cut the turn at the earliest provable hero decision (full turn first,
  then ascending) under one per-candidate budget; latest-first cutting
  tested only trailing attacker toggles (concept review, 1dc7dd9f6).
  Earlier choices go in `Position.prelude`; record the tested move. Divide
  the remaining proof nodes among untried cuts so an expensive full turn
  leaves room for a later tactic. Draw-sensitive controls confirm seven
  more deals from the same remaining budget.
- `ingest verify` delegates to suite `validate()`/`review()` and adds the
  all-response diagnostic (forced | refuted | incomplete) beside it. Basic lands
  preserve the opponent's hidden hand size. Fixed refuting-block scripts
  remain deferred because their offers can differ across continuations.
- Use a single `--source mixed` choice to combine the seed archives and
  bounded replay prefix. Include registered main decks in candidate rows
  and count sideboards in the decklist survey.
- Treat written excerpts as partial evidence. An exact excerpt supports
  attribution, while a source can still omit the lethal action or entry
  state. Skip an unavailable archive document and preserve file bytes and
  replies for offline reruns of available documents.
- Use both fresh cached wall times for scale estimates. Withdraw the earlier
  full-turn Earthbending Lesson verdict because its two animated permanents
  entered as their printed non-creature types.
- Keep MTG-539's scratch notes and reading order when syncing MTG-535.
  The suite's win-or-lose replan (`9b89636e5`) leaves the shared tactics
  implementation in place. Its direction is recorded in `scratch/direction.md`.
- Concept review 88808e48f, headless picks for pass 5: reorder completion
  offers and refuse refuted lines (1a); parameterize `validate` by deck
  format and apply the random ceiling at emission (2a); flag non-mana
  opponent activations as a gap (3a). Alternatives are in
  [the concept review](concept-review.html).
- Carry `limited_set` from replay rows into position files so offline
  verification can choose the source's format. Older files use TLA.
- Rank blocker agreement before final-life agreement when both are
  unavailable on a single proved line. The archive omits block pairs, so the
  reconstructed defense can differ even when every recorded blocker appears.
- For a spell with a variable count of creature targets, try X near the
  number of untapped opposing creatures absent from the recorded blocks.
  Trying positive X in native order reached a refutation at X=1 on
  `tla_4ff5667293092119_t6`. Playing the recorded land and trying payment
  without tapping attackers first let X=2 complete.
- Advancing lands on every turn moved Plains ahead of Jet's Brainwashing
  on `tla_a1d7587bc439f21e_t6`. The resulting Flat MC verification grew to
  about 14 GB RSS during a native coupled mana payment search and was stopped.
  Restrict land-first ordering to turns still casting a variable-target spell.
- Concept review of a900750e6, headless picks for pass 6: remove
  `Position.limited_set` and add `ingest verify --set` (1a, irreversible
  once published, so it needs review); keep self-targeting traps without
  filtering them and report what they test (2a); run the all-responses
  check on deal 0 only and document that (3a); fix f1-f3 in this Task and
  file the f4 OOM separately (4b).
- Pass 6 tried opposing targets and descending positive X in native
  cast/land order. On `tla_4ff5667293092119_t6` it exhausted 50,000 search
  nodes before any completion. Keep the variable creature target ordering for
  that class of offers. Collect up to 12 distinct completions and spend up
  to 512 more search nodes after the first win.
- Concept review of 33091326a, headless picks for pass 7: keep `Position`
  format-neutral with `ingest verify --set` (1a; irreversible once published,
  alternative 1b adds a validated format field, left for ship review); fix
  f1 response-check reservation, f2 tactical-key completion dedup and f3
  deal-0 `adversary_incomplete` stop here (2a; 2b/2c defer f2 or all);
  keep Limited-only formats (3a; 3b widens now with no Constructed source).
- MTG-535 sync at `185a43a0a`: keep the ingestion plan and reading order.
  Reconstructed lines record both seats under the win-only schema. Use the
  shared two-sided proof even when a source reconstruction needs hidden
  basic-land fillers or additional deals. Authored suite validation keeps
  empty villain hands, uniform libraries, and one proved deal.
- Pass 7 keeps the first legal realization of each timed choice sequence.
  A terminal pass stays in the key because there is no next decision to
  establish that it remained in the same step.
  The response allowance uses the remaining cut count and leaves an
  estimate of seven first-deal proofs for confirmation when draws are
  possible. Confirmation deals can take different numbers of nodes.
- Concept review of c3128982b, headless picks for pass 8: fix f1-f4 here
  (2a). This includes a villain-deviation walk in the shared `prove()` and
  removes the duplicate response check outright (3a). Keep 1a for ship
  review. f5 (mana OOM) and f6 (choice/shell cleanup) stay deferred.
- MTG-535 sync at `ce6198b8c`: keep MTG-539's plan, questions, and reading
  order. The incoming 40-position launch suite provides authored controls
  for the shared proof. See its [calibration report](../experiments/reports/tactics_win_or_lose_calibration.md).
- Concept review of 854d0b982, headless picks for pass 9: replace the
  draw probe with `Proof.library_accessed` recorded inside `prove()` (2a;
  2b widens a separate library probe, 2c always proves eight deals); fix
  f1-f3 here (3a). 1a stays open for ship review. f4 (mana OOM) and f5
  (choice/shell cleanup) stay deferred.
- MTG-535 sync at `9f64f24ec`: keep the ingestion plan and reading order.
  The incoming catalog adds ten first printings and the first non-TLA
  admitted position. MTG-535 retains ownership of the full-suite expansion.
- Pass 9 keeps `heuristic_solved` a boolean. It is true when the suite's
  heuristic solver wins on every proved deal.
- Concept review of e4a4e08f9, headless picks at realign: publish without
  Rust and file the exact `Env.library_access_count()` engine Task (2a;
  2b adds it here, 2c always proves eight deals). The three small
  `verification.py` edges join the post-merge cleanup PR. 1a stays open
  for ship review.
