# Open questions (MTG-622)

- **Coordinate the value algebra work in MTG-543 Pass 12.** This Task merges
  `LayerValue`/`LayerCount` into `EffectValue` (concept review Q2, option a,
  taken headless). The parent plan at `330e73322:scratch/plan.md` still queues
  the same merge among its other Pass 12 work. Coordinate ownership before
  either task lands.
- **Sync choice.** Keep MTG-622's plan, questions and concept review at the
  shared scratch paths. The MTG-543 versions are available at `330e73322`.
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
