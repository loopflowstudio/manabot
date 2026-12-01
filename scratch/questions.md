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
- **Hand size.** Pass 1 chose `PlayerQuantity::CardsInHand` for the public
  per-player count. `You`, `EachOpponent`, and resolution targets use the same
  quantity without widening access to hidden card selectors.
- **Filtered moved counts.** Pass 1 chose `Matching` to filter the live
  successors. The unfiltered `Moved.count()` keeps its committed-move count.
  Pass 2 migrates the remaining `Objects.predicate` callers before deletion.
- **Evaluation environments.** Resolution and static prices share
  `GameValueEnv` with an optional frame. Layers have a separate environment
  over the intermediate board.
- **White Lotus Tile.** Its live helper includes noncreature permanents with
  creature types. Preserve this behavior when replacing the helper with
  `Aggregate::MostCommon`.
