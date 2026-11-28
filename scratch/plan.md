# MTG-512: sampled hidden-slot deals match the exact measure

## Outcome

A deal sampled for a viewer who cannot see some of the opponent's face-down
cards (search determinization, possible-world materialization, known-library
shuffles) is a uniform draw from the compatible labeled deals that
`PossibleWorldSpace` counts: `Π C(n_i,k_i) · P(m,F) · P(r−F,D)`, and the
constrained `selection_hidden_weight`. Deals with no hidden foretold, other
face-down exile or manifest slot sample exactly as before, seed for seed.

## Findings (verified against 655e9daa2f)

1. **Prefix-removal bias (the brief).** `refill_hidden_exile_slots`
   (`src/flow/cast_permission.rs:361`) takes the shuffled pool's first
   bearers via `retain`, so surviving bearers sit behind the taken ones.
   Hand (`flow/search.rs:218`) and other face-down slots get non-bearers too
   often (B in hand 2/3 vs 1/2 on `{F,F,B}`). The library vector's end is
   its top (`library_from_top` iterates `.rev()`), so bearers land on **top**
   and are drawn *sooner* (2/3 vs 1/2) — the old plan had the direction
   backwards. A deterministic repair is impossible (6 shuffles onto 4 equal
   deals); the fix spends rng.
2. **Constrained path has the same bias.** `prepare_selection_hidden_slots`
   (`src/flow/selection_sampling.rs:~795`) `retain`s each allocated name's
   first copies and appends the unshuffled leftover as library. On
   `{A1,A2,B}` with one hidden slot taking an A, the survivor is on top of
   library 2/3 instead of 1/2 (concept review, by hand).
3. **`fill_slots` pins cards to their own slot.** A chosen card already in a
   slot of its kind keeps that slot, so two distinguishable foretold slots
   (different `after_turn`) never swap their cards (100% vs 50%); with
   three, F2 never reaches slot 0. Breaks the `P(m,F)` ordered fill and
   viewer-equivalence. `exchange_face_down_exile` and the grant loop already
   handle simultaneous permutations, so a direct zip is correct.
4. **`shuffle_known_library` pool omits hidden manifests.** It pools
   `Library ∪ hidden_face_down_exile` (`src/flow/knowledge.rs:237`) and never
   redeals manifests, while `unseen_objects` includes
   `hidden_manifests(owner, viewer)` (an opponent controlling the owner's
   manifest, CR 708.5).
5. `draw_manifests` (`selection_sampling.rs:248`) predicts the refill's
   bearer picks and draws with `choose_multiple` + O(N·M) `retain` — a
   workaround for finding 1 that goes away with it.

## Design (from the concept review; recommended direction taken)

One typed deal replaces the unmarked pool-prefix protocol:

```rust
pub(crate) struct HiddenSlotDeal {
    foretold: Vec<ObjectId>,        // ordered, one per hidden foretold slot
    face_down_exile: Vec<ObjectId>, // ordered, one per other face-down slot
    manifests: Vec<ObjectId>,       // ordered, one per hidden manifest
}
```

- `draw_hidden_slots(owner, viewer, &mut pool, rng) -> Option<HiddenSlotDeal>`
  (unconstrained): check `bearers >= F` and `pool.len() >= F+D+M` before
  touching pool or rng (return `None`); if `F > 0`, take the first `F`
  bearers then `pool.shuffle(rng)`; drain `D` face-down, then `M` manifests.
  `pool` is left holding only the uniformly ordered hand + library.
- `draw_constrained_hidden_slots` replaces `prepare_selection_hidden_slots`:
  sample the allocation, take foretold/unrestricted cards, then
  `pool.shuffle(rng)` guarded by `F+D+M > 0`; return the deal (no repacking
  onto `pool`).
- `apply_hidden_slots(owner, viewer, deal, &mut pool, &mut hand, &mut reserved)`
  commits atomically: manifest printing permutation and rebinding (what
  `fill_manifest_slots` does) first, then zip slots with `deal.foretold` /
  `deal.face_down_exile` directly, `exchange_face_down_exile`, rebind grants.
- All three callers — `determinize_zones`, `materialize_validated`
  (`src/possible_worlds.rs`) and `shuffle_known_library` — call one drawer
  and `apply_hidden_slots`. `shuffle_known_library` adds
  `hidden_manifests(owner, viewer)` to its pool (keep the fast path when
  none, canonical `(retained_base().0, slot)` sort otherwise).

**For review (reversible, internal rng stream only):**
- Unified fix of findings 1–5 in this Task (review option 2a) rather than
  splitting finding 4 into its own Task. Passed over the split because all
  three callers share one drawer only once the pools agree.
- With `F == 0, M > 0`, manifests drain from the already-shuffled pool
  (option 1a), shifting manifest-only seeds; passed over keeping
  `choose_multiple` because no test pins those seeds and it preserves the
  workaround.
- Passed over: staging `pool[0..F]` before the refill (old plan — keeps the
  unmarked prefix and the manifest-before-refill ordering dependency), and
  reshuffling inside `refill_hidden_exile_slots`.

## What goes

`fill_slots`, `refill_hidden_exile_slots`' bearer scan (the function becomes
part of `apply_hidden_slots` or is deleted), `draw_manifests`' set-aside
scan and `choose_multiple`, `prepare_selection_hidden_slots`' repacking, and
the duplicated 4-step sequence in the three callers. Doc comments that say
"first foretell-bearing cards" (`search.rs:126-130`,
`possible_worlds.rs:1126`, `cast_permission.rs:16,351`) follow.

## Acceptance

Tests beside `foretold_and_manifest_slots_fill_without_prefix_bias`
(`src/flow/resolution_tests.rs:5420`), built from `emptied_root`/`named`,
each computing its expectation by enumerating compatible labeled deals in
the test, each seen failing on the base commit first:

- `{F,F,B}`, 1 foretold, 1 hand, 1 library: `determinize` over 400 seeds puts
  B in hand at 1/2 ± 0.08 (2/3 before).
- `{F,F,F,B,B}`, 2 foretold, 1 hand, 2 library: B-in-hand and
  bearer-on-top-of-library shares match enumeration.
- same root via `materialize_index`: top-of-library bearer share matches
  enumeration (3/4 before for the Ogre-in-hand world).
- constrained: `{A1,A2,B}` with one hidden slot allocated an A: survivor on
  top of library at 1/2 (2/3 before).
- two foretold slots with distinct `after_turn`: each card reaches each slot
  at 1/2, and viewer-equivalent roots with swapped initial slots give the
  same seeded deals.
- stolen manifest (opponent controls owner's manifest): `shuffle_known_library`
  redeals it from the same pool.

```
cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 \
  -E 'test(foretold) | test(foretell) | test(manifest) | test(hidden_selection) | test(determinize) | test(possible_worlds) | test(sampled)'
```

passes in debug with existing tests unedited unless one pinned a seeded deal
with a hidden foretold/face-down/manifest slot (none known).

## Consumers and evidence

- Rust only; no wire, observation, action-space or Python API change.
- `bench_search` plays the curated Allies decks (`examples/bench_search.rs`),
  which hold no foretell or manifest cards, so its digest should not move;
  if `Engine Budget` reports a move, adopt with
  `scripts/engine_budget.py record --reason`.
- Retained evidence is not regenerated; no sampler version label exists.
- Rebuild the extension, then `uv run python -m pytest tests/belief -q`.

## Exclusions

Closed-decklist sampling; possible-world weights (the reference).

## Passes

1. `8669fff7e` — shared hidden-slot sampling and application across the three callers, with seven enumeration-based regressions.

All seven regressions failed on `533d879f72`. Across 400 seeds, the old
non-bearer hand share was 67.75% versus 50% on the three-card pool and
90.25% versus 66.67% with two foretold slots. Exact and constrained
materialization put a bearer on top 77% and 67.75% of the time respectively
against 50% in each enumeration. The old first grant kept its original card
in 100% of draws, as did the hidden stolen manifest. The mixed fixture
filled unrestricted exile with the remaining bearer 12.5% instead of 25%.

The focused debug nextest run passed all 60 cases, including the seven
regressions, exact worlds, prepared materialization, determinization and
decklist disclosure. After rebuilding the CPython 3.13 extension, the
Python belief suite and the versioned policy-search receipt check had
98 passes and four skips that require the optional MLX backend.
Engine Budget runs in CI.

2. **Next:** `shuffle_known_library` (`managym/src/flow/knowledge.rs:220`)
   takes the pinned-library boundary the other two callers use. Concept
   review at `00d099f2a2` (verified by reading the code): it pools every
   Library object, so a pinned object outside `library_facts` (a pending
   face-up battlefield mover, or a known captured binding in Library) can be
   dealt to a hidden manifest (`replace_manifest_backings` overwrites its
   printing) or to face-down exile (it leaves Library). The face-down exile
   half predates this branch; pass 1 added the manifest half. Fix: filter
   `commitments.pinned_library_objects(self, owner)` out of `pool` before
   `reserve_library_facts`; after `apply_hidden_slots`, extend `pool` with
   pinned objects not already in `reserved` and shuffle only if any. No rng
   change when nothing is pinned. Keep the block inline, matching
   `search.rs:~201` and `possible_worlds.rs:~628` (review option 2a; a shared
   helper such as `finish_library_deal` was passed over to keep the diff
   local). Add a regression beside
   `sampled_known_library_redeals_a_manifest_the_owner_cannot_see`: stolen
   manifest plus a pinned library object outside `library_facts`; the pinned
   object stays in Library with its printing across seeds. See it fail first,
   then rerun the focused nextest filter above plus `test(known_library)`.

## Deferred findings

None.

## Done when

Sampled hand, face-down, manifest and library-order frequencies match
exhaustive enumeration on both samplers and the constrained path, foretold
slots permute freely, and every deal without hidden slots keeps its seed.
