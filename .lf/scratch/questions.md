# MTG-787 open questions and assumptions

## Settled direction (2026-12-05)

- Vision B is the target ([explore.page.html](explore.page.html)).
- Build both B1 and B2 in `E0`, hoping B2 works as well as B1.
- Archetype factoring first (closed-decklist predictor, offline or from RL); a
  simple fixed schedule before any automated learning-progress gating.

## Assumptions taken headless at design (reversible)

1. **Archetype code is a deterministic soft bottleneck, not a marginalized
   latent.** Keeps the Rao-Blackwell loss and IWAE bound exact and the cost
   flat. If labels turn out mushy (near-uniform weights on complete decks), a
   sharper code (temperature, Gumbel) is the next lever before a true mixture.
2. **Generalize `OpponentDeckHypothesizer` in place** with a member axis whose
   single-format case serializes to the historical layout, instead of a second
   model class. The parity test on a pinned `identity` is what makes this safe.
3. **No new `docs/curriculum-and-archetypes.md`.** The model gets a section in
   `docs/belief-and-memory.md` when it lands; the ladder lives in the plan and
   follow-up Task briefs. The Task's "design doc" deliverable is read as this
   plan plus that section. Say so if a standalone doc is wanted.
4. **No acceptance threshold for B2 vs B1.** The earlier draft's "within 0.01
   nats/draw" is dropped; the call is made from the table.
5. **`flat` is literally today's model** on the union axis, so the first number
   exists before any model change.
6. **Held-out set is `TLA` first, then rotated** for `flat` and the two best
   arms, inside the USD 3 cap.
7. **Live multi-format co-training is Slice 6**, not this PR. Offline `E0` must
   show a gain first.

## Open threads

1. **Seat pairing default for multi-set self-play** (`b3846c`): assumed
   matched-format (`same_group_prob = 1.0`). `uniform-4set@40902` is the
   independent-draw reference at `u400`.
2. **`E2` target set:** assumed `TLA`; `FDN` is the simpler alternative.
3. **Card-role columns in `DeckStats`** (removal, tricks, card draw, ramp):
   only if B2 trails B1 and the catalog can supply them soundly.
4. **Compute for `E1–E3`** with the H-100 scheduler
   (`session_fbc7465573144668badf89cd5aa442f9`): unanswered. `E0` fits under
   the small-run allowance and does not wait on it.
5. **Unverified at design time** (first checks in Slice 1): the four-set union
   format builds with programs for every card; `card_definitions_json()`
   carries pips, types and mana value per definition key.
