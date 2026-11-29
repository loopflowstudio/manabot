# Questions

- Taken in a headless run, for review: concept-review options 1a (manifests
  drain from the shuffled pool when F == 0, shifting manifest-only seeds) and
  2a (fix constrained library bias, `fill_slots` pinning and
  `shuffle_known_library`'s missing manifests here rather than in separate
  Tasks). Alternatives and reasons are in `plan.md` "For review".
- Concept-review question 3 (outside-Rust consumers pinning seeded deals with
  hidden manifests or several foretold slots): none found; `bench_search`
  uses the Allies decks, with no foretell or manifest cards.
- Concept review at `00d099f2a2`, question 1: took 1a (fix the missing
  pinned-library exclusion in `shuffle_known_library` here, not in a
  separate Task). Question 2: took 2a (inline, no shared helper).
- Compression kept the RNG draw order of the implemented samplers, including
  deals with face-down cards. The placement sequence shared by search and
  known-library shuffles now lives in `sample_hidden_zones`.
