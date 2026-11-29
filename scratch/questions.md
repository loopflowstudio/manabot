# Questions and assumptions (MTG-510)

Made without anyone to ask; each is reversible.

- **Ledger counts names, not physical cards.** The brief says "proven opponent
  card identities"; read as names. Per-`CardId` seen bits would tell the
  viewer whether two sightings were the same copy.
- **Roster membership of in-game opponent cards is re-derived on the branch**
  so a deck with X only in the sideboard stays valid when the visible X is
  really the main copy. Simpler alternative: preserve true membership.
- **The ledger is not in `state_digest`** (treated as sampling history, like
  `library_order_pins`), so Engine Budget digests do not move.
- **`hypothesize_decklist` returns a new `Env`**, following
  `materialize_sampled_hand`, not an in-place mutation like `determinize`.
- **`InfeasibleHypothesis` and `SamplingExhausted` subclass `managym.AgentError`**
  (concept review Q1, recommended; was `ValueError`). Irreversible once
  published in 0.2.x.
- **Python gets a typed `KnownDecklist` record** and
  `hypothesize_decklist(known, deck, seed)` (review Q2; alternative: JSON
  string + `viewer` arg). Irreversible once published.
- **`hypothesize_decklist` admits terminal and opponent-acting roots** (review
  Q3); the decision-frame postcondition applies only when the viewer chooses.
- **Infeasibility is counting plus exact matching when commitments constrain**
  (review Q4; alternative: counting only, rare cases surface as
  `SamplingExhausted`).
- **Library-only opponent search now resamples the opponent's hand on open
  games too**: an existing leak, fixed by pinning the searched library.
- **The ledger is not observed** by the policy, LLM text or learning tokens in
  this Task. If it should be, that is a policy-input column change and its own Task.
- **Open games:** `known_main` is still only what was seen; `complete: true`
  is the signal to use the disclosed list.
- **Off-turn branches always advance the decision revision** (review2 #1);
  open-game `determinize` changes the same way. Alternative: keep conditional
  bump (leaks one bit of the hidden hand).
- **Opponent mid-cast `PendingChoice` refuses** in `hypothesize_decklist` and
  `determinize` (review2 #2; alternative: viewer-acting + terminal roots only).
- **Open-game hypotheses run the full scrub** (review2 #4).
- **`KnownDecklist.source_observation` stays opaque in Python** (review2 #5;
  alternative: typed `revision` property, addable later).
- **Rust deck counts use `usize`**, matching `Deck` and roster lengths.
  Python still receives ordinary integers.
- **Temporary inspections enter the ledger when the rules loop publishes the
  decision.** Public reveals enter immediately, including reveals that resolve
  entirely between published decisions.
- A whole-zone hand selection pins the hand while that selection is pending.
  The viewer already sees all its objects through the same permission as a
  whole-zone library selection.
- **Unseen opponent hand discards mid-batch refuse sampling** (review3 Q1a)
  in both `hypothesize_decklist` and `determinize`; `DiscardReplacements` is
  deleted. Alternative 1b: refuse only in hypotheses and keep the open-game
  replacement constraint.
- Direct Python determinization uses the typed sampler error. Existing public
  Rust determinization signatures continue to return `AgentError`.
- Exact-world construction and materialization at the Env boundary apply the
  same refusal as determinization after removing the hidden replacement matcher.
  An unevaluated discard retains its hand slot, and the rules evaluate its
  replacements when play resumes.
- **Opponent mid-`SearchDistinctNames` with chosen cards refuses sampling**
  (review4 Q1a). Alternative 1b: model `selected` as distinct-name constrained
  slots in `hidden_commitments`, feasibility and `PossibleWorldSpace`.
- **A pending face-down entry stays hidden from everyone until it enters**
  (review5 Q1a, narrowed by review6): pin only `pending_public_entries()`;
  the owner's own unseen library top is not pinned either. Alternative:
  show it to `entry.controller` early in observation and `KnownDecklist`.
- **Paused hidden moves that are evaluated, non-face-down, from Exile or
  with `inspected_library_departure` refuse sampling** (review6 Q1a);
  top-departure manifests stay sampleable with exact rank slots.
  Alternative 1b: persist prefix bounds and rebind exile movers.
- After pass 8, further findings confined to paused replacement batches are
  deferred as bug Tasks rather than another loop pass.
- **Captures use the existing `known_to` bit for exact printing knowledge.**
  A face-down permanent's public alias survives a backing redraw. A second
  serialized bit for public identity would duplicate what the alias already
  supplies.
- Cross-roster manifest cycles exchange the physical cards whose new printings
  belong to the other roster. Other cards keep their roster positions.
