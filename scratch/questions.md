# Open questions (MTG-622)

- **MTG-543 Pass 12 should be dropped.** This Task now merges
  `LayerValue`/`LayerCount` into `EffectValue` (concept review Q2, option a,
  taken headless). MTG-543's plan still queues Pass 12 for the same merge;
  someone needs to steer MTG-543 off it before either lands. Reversible until
  one of them ships.
- **Review Q1 (taken: a)** — conditions and cost reductions converted here,
  not in a follow-up. Alternative: costs here, conditions later (second round
  of token retirements).
- **Review Q3 (taken: `ObjectSelector::Affected`)** — layer-only selector for
  the affected object. Alternative: keep that read outside `EffectValue`.
- **Write-docs question: `PlayerQuantity::CardsInHand` vs `ObjectSelector::Zone(ZoneType::Hand)` + opponent-hand selector?**
  Hand size is a public per-player count, while `ObjectSelector::Zone` is a
  hidden-zone card selector for the resolving player's own cards. Using
  `PlayerQuantity::CardsInHand` would cover `CardsInHand`, `CardsInHandAtLeast`,
  and `OpponentHasMoreCardsInHand` across all contexts without introducing an
  opponent-hand `ObjectSelector`. Decide at the start of Pass 1 (and update
  `docs/engine.md` if `CardsInHand` joins `PlayerQuantity`).
