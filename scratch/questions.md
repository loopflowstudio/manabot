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
