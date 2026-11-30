# MTG-544 Plan: 10 FDN Special Guests (SPG) Cards & FDN Play Booster Pool

## 1. Cohort Audit & Ledger Reconciliation

All 10 missing Foundations Special Guests (`SPG`, collector numbers `74`–`83`, released `2024-11-15`) were audited directly against Scryfall Oracle text/rulings, `managym/state/src/`, `managym/src/flow/`, and `managym/cards/src/`.

- **Ledger status**: `.lf/wave/coverage/research/standard-2026-11/sets/fdn.jsonl` intentionally excludes SPG cards (per `fdn.md`). `.lf/wave/coverage/research/standard-2026-11/sets/ecl.jsonl` tracks `Bloom Tender` (`layered-colors-and-vivid`, dependency `dynamic-mana`: *"Tap produces one of each represented permanent color, excluding colorless and respecting layered changes"*), which Slice 1 fulfills completely.
- **No cards blocked on another Task**: **0 cards** require marking pending in a ledger. All 10 cards are buildable in this Task:
  - **3 cards need small shared primitives / a targeted shared fix**: `Bloom Tender`, `Sphinx's Tutelage`, `Fiend Artisan`.
  - **7 cards compose directly from today's native rules types**: `Akroma's Memorial`, `Paradise Druid`, `Embercleave`, `Goblin Bushwhacker`, `Condemn`, `Temporal Manipulation`, `Grim Tutor`.
- **First-printing placement** (`managym/cards/src/lib.rs` files every card once under its first printed set): 8 cards append to existing set modules (`eld`, `zen`, `dis`, `war`, `iko`, `ori`, `p02`, `fut`); 2 cards add new set modules (`eve.rs` for `Bloom Tender`, `s99.rs` for `Grim Tutor`, registered in `managym/cards/src/lib.rs` and `managym/cards/tests/cards.rs`).

| # | Card | First-Printing Key & Scryfall ID | FDN SPG Printing ID (CN) | Group | Mechanism Summary |
|---|---|---|---|---|---|
| 1 | **Bloom Tender** | `eve.bloom_tender` (`d7cc2828-dfe7-410b-9735-10bb7211f0f5`, new `eve.rs`) | `ef1b78d9-8f09-4d67-ac6b-45204e525b35` (#79) | Shared primitive | Dynamic multi-color mana output over effective Layer-5 colors (`Effect::AddManaPerColor`) |
| 2 | **Sphinx's Tutelage** | `ori.sphinx_s_tutelage` (`4d90c3b0-f958-4a15-94a1-9bf1b0a9ac2a`, `ori.rs`) | `94a3673b-6003-4612-a8f6-02829aa9de7d` (#75) | Shared primitive | Conditional do-while repeat (`Effect::RepeatWhile`), shared-color check (`Condition::ObjectsShareColor`), CR 701.17c public-zone mill tracking |
| 3 | **Fiend Artisan** | `iko.fiend_artisan` (`6cd9d800-6d31-42e2-87d2-772db0ff95ed`, `iko.rs`) | `50a31dde-29b0-4c6f-b345-ae3c984cd1c7` (#83) | Shared fix + composes | Reserve a sacrifice candidate when pricing X; Layer-7c `LayerCount::Graveyard` + hybrid `{B/G}` + `SelectCards` library-to-battlefield |
| 4 | **Akroma's Memorial** | `fut.akroma_s_memorial` (`d2cb3bdf-dff5-4285-ad67-ae7ca84c9fbc`, `fut.rs`) | `7c23360d-ff57-412c-9899-6050cb481da6` (#81) | Composes today | `StaticKeywordGrant` (5 keywords) + `StaticAbility::continuous` with `Modification::GrantStatic(Protection(Black))` and `Protection(Red)` |
| 5 | **Paradise Druid** | `war.paradise_druid` (`6ed8d9e7-cdad-450d-8329-fa653d387a63`, `war.rs`) | `fa8f7b06-48cc-4b89-a3f8-27179aec9fc0` (#80) | Composes today | `StaticKeywordGrant(This, Not(SourceTapped), Hexproof)` (already tracked by `layers.rs` `state.tapped` + `DerivedCache::invalidate`) + 5-color `Effect::mana_choice` |
| 6 | **Embercleave** | `eld.embercleave` (`aaae15dd-11b6-4421-99e9-365c7fe4a5d6`, `eld.rs`) | `32bee083-859e-407c-99ad-3fb74b1d4233` (#77) | Composes today | `Flash`, `CostsLessPerPermanent(attacking creature)`, ETB `AttachSourceTo`, `Attached` +1/+1 + DoubleStrike/Trample, `Equip {3}` |
| 7 | **Goblin Bushwhacker** | `zen.goblin_bushwhacker` (`4085a5bf-a71b-4c73-9b39-0dcc328fe11b`, `zen.rs`) | `052df800-9f13-4469-9e8c-16d327025aa0` (#78) | Composes today | `AdditionalCost::Kicker({R})`, ETB `intervening_if: Some(Condition::Kicked)` -> `until_end_of_turn` +1/+0 and `Haste` to `each_you_control(creature)` |
| 8 | **Condemn** | `dis.condemn` (`58d4f5a0-b2d0-4a60-b1e1-bb2140abfd6d`, `dis.rs`) | `ee6a541f-a72e-4aa5-bced-430e5158ca85` (#74) | Composes today | `TargetSpec::Permanent(attacking creature)` -> `Move(LibraryEnd::Bottom)` + `ForPlayer(TargetController, GainLife(TargetToughness))` (LKI verified in `resolution.rs`) |
| 9 | **Temporal Manipulation** | `p02.temporal_manipulation` (`b3964160-79d6-4cdd-8b43-7a8f5dde9da7`, `p02.rs`) | `15993df2-e33d-4c0f-9f41-fc1ec4044271` (#82) | Composes today | `Effect::TakeExtraTurn` (LIFO `extra_turns.pop()` verified in `turn.rs:622`) |
| 10 | **Grim Tutor** | `s99.grim_tutor` (`ff00e877-3588-4ba9-a1f2-86f726157017`, new `s99.rs`) | `2449eab9-b05e-40b6-adac-9132007a1af1` (#76) | Composes today | `SelectCards(Zone(Library), default(), min: 1, max: 1)` -> `Move { unrevealed: true, to: Hand }` + `ShuffleLibrary`, then `LoseLife(You, 3)` |

---

## 2. Build Slices (Mechanism-Ordered, Riskiest First)

Slice 1 completed in `669c7a7da`. Bloom Tender uses effective colors through `Effect::AddManaPerColor`. All 23 focused Rust checks passed across the initial run and payment fixture rerun, covering layered output, mana triggers, coupled payment, exact forks and learning tokens.

Slice 2 completed in `80b2d064c`. Sphinx's Tutelage repeats on public mill arrivals under CR 701.17c. All 114 focused Rust checks passed across the initial run and the two fixture reruns, including both Dryad Militant replacement choices, a semantic Command fork, Progenitus, short libraries and runtime tokens.

Slice 3 completed in `9fd2bfa2e`. Fiend Artisan reserves a sacrifice while pricing X and carries that X into its private library search. All 116 focused Rust checks passed across the initial run and the Llanowar Elves fixture rerun, including Scryfall conformance with the missing Sphinx's Tutelage row restored.

Slice 4 completed in `1355688f1`. The seven remaining Special Guests use existing rules primitives. All 13 directed Rust tests and both conformance checks passed across the focused run and fixture reruns, including Fiend Artisan finding an unkicked Goblin Bushwhacker and Condemn using an equipped stolen creature's last-known toughness.

Slice 5 completed in `f6e2f17b5`. The refreshed FDN Play Booster pool has the existing 276 booster cards and exactly the 10 Foundations Special Guests. The printing generator reproduced both tables from the rebuilt extension, and Academy replayed all four demo openings and five navigation positions.

All 9 Rust printing checks, 67 Python format and model checks (including the pinned pilot), and 4 Academy demo checks passed. The public API snapshot matched.

MTG-540's `experiments/data/mtg540/pools-v1/corpus.json` matches the manifest at `c61dad81c9fa15325c723c47b5f66a44c02bb2a2`. Its SHA-256 is `e82e522fcfb7f11a05d121905b6a578a069e97badf091056ce189d2855748cb2`. World admission and `Limited.of_boosters(["fdn"])` accepted all 16,554 original draft pools and their recorded main decks with pool remainders as sideboards. That includes all 14,899 train and 1,655 held-out pools, with 525 and 71 Special Guest pools respectively. Zero pools were excluded. The audit read the frozen corpus and verified its split assignments.

Slice 6 completed in `f744c6089`. Priority, X selection and the pending sacrifice choice use the same affordability check, addressing finding 1 from the [concept review](concept-review.html). All 39 manual-payment tests and 20 focused card tests passed in debug, including both branches of a non-X waterbend activation, Fiend Artisan, Eaten Alive, Deadly Precision and Silence the Echo. Engine Budget remains with CI.

At realign on 2026-11-30, slice 6 had resolved the last card review finding. CI owns Engine Budget and the full debug nextest run.

### Review findings dropped (by substance)

2. `AddManaPerColor { predicate }` scopes "permanents you control" rather than an `ObjectSelector`: every printed "for each color among" card uses this scope, and mana outputs finalize without a frame. Revisit before checkpoints depend on the token if a card names another scope.
3. "Share" has three shapes (`shares_creature_type`, `GreatestSharedCreatureType`, `ObjectsShareColor`): different questions; generalize to `ObjectsShare { of, quality }` when a second resolution-time share card arrives.
4. `RepeatWhile` has no CR 104.4b mandatory-loop draw: Tutelage always terminates; add a bound when a card can reach a fixed point.
5. `return_to_battlefield` names Fiend Artisan's library-to-battlefield put: shared naming nit, separate cleanup.

## Deferred findings

- `put_onto_battlefield` constructor rename across callers (finding 5): a small engine-wide cleanup Task.
- CR 701.17c and face-down exile: `ZoneType::is_public` treats all exile as public; no current card mills into face-down exile. Decide when one does.
- Prior art (Phase, XMage, Forge) for the new primitives was not checked; no local checkout.

---

## 3. Performance check

### Constructed states

On an Apple M4 Max with Rust 1.98.1, the release `bench_states` build with
`--features benchmark` completed all layers of the six new card positions at
sizes 4, 8 and 16. The combined digest was
`11240cc277f0351f03ad687f3c1190409e819c89e463c4bc26ac3ab447677467`.
The Waterskin control's `actions,step:cast` digest was
`132491a838827be73331ac769bf3bcd18bd32278f80603d3aa28a62c6ca6c2a1`.

Each instruction figure below is in millions. It subtracts a run of the same
fixture and size with a layer that emitted no rows from a run with the listed
layers. Both counts come from `/usr/bin/time -l` on the built example. The
difference includes the harness work for the selected layers.

| State | Measured layers | Retired instructions above fixture setup (4 / 8 / 16) | Deterministic work (4 / 8 / 16) |
|---|---|---:|---|
| `bloom-tender-coupled` | Actions and cast | 4.84 / 11.15 / 35.40 | Cast payment calls 30 / 46 / 78, expanded states 8 / 12 / 20 |
| `memorial-wide-combat` | Actions, block, characteristics and observation | 9.35 / 13.14 / 19.97 | One board rebuild per characteristics probe, three per block |
| `fiend-artisan-search` | Activate and choose | 16.28 / 28.20 / 51.75 | Activation payment plans 8 / 14 / 26, zero witness calls |
| `paradise-druid-taps` | Cast | 25.43 / 98.04 / 511.82 | Cast at priority rebuilt the board 24 / 80 / 288 times |
| `paradise-druid-control` | Cast | 24.47 / 25.52 / 31.04 | Zero board rebuilds with Bender's Waterskins producing the same mana |
| `embercleave-wide-attack` | Actions, cast and resolve | 8.58 / 9.06 / 11.01 | Two board rebuilds per discounted cast, one per resolution |
| `tutelage-mill-chain` | Resolve | 3.39 / 1.89 / 6.66 | Ten / eighteen / thirty-four cards milled, board rebuilds 5 / 9 / 17 |

At Fiend Artisan's X announcement, the layer's search offered 12 / 20 / 36
simulations and made 80 / 211 / 662 payment plans. Witness calls stayed at
zero. The increasing number of X offers and increasing work per simulated
choice multiply in the search reply. The direct activation and choice
instruction series stayed within linear growth.

Tutelage's instruction differences were small and nonmonotone. The resolution
counter rose by one board rebuild per mill pair.

### Curated release checks

Branch base `ac2b7d6bb` and candidate `521302157` used the same locked
release benchmark sources and default features on the M4 Max.

| Benchmark | Base instructions retired | Candidate instructions retired | Change | Base / candidate wall seconds |
|---|---:|---:|---:|---:|
| `bench_steps` | 37,156,537,858 | 37,354,946,259 | +0.53% | 17.20 / 46.53 |
| `bench_search` | 632,969,180,486 | 643,658,666,993 | +1.69% | 162.04 / 401.63 |

Wall seconds are whole-process `/usr/bin/time -l` readings on a contended host.
Use retired instructions for the comparison. Commit `56a4e5cb0` added the
constructed recipes and notes to the measured candidate and has identical
engine and curated benchmark sources.

Both `bench_steps` runs played 512 games in 119,453 steps with no caps and
digest `9897414478134187774`. Both `bench_search` runs agreed on action counts
per decision, simulation counts, zero cap hits, and the complete score
digests below, covering 40 decisions per seed.

| Search seed | Budget digest | Score digest (BLAKE3) |
|---|---:|---|
| 1 | `16432375288198849020` | `fce1ff1c43860be466c127abf8718892f1f259dfabddd61610690e4f901e0e45` |
| 2 | `12945150739141146268` | `9cb664ca026aa6b3aeaedb9501da07ad3869149193dccdb11d45e1e72039a9d2` |
| 3 | `200128212830785895` | `6711509b8cffc602a4ef32b333b83b659132e89c8d44b75025062289becefc7c` |

### CPU profiles and remaining performance slices

On `56a4e5cb0`, release `bench_states` with the `benchmark` feature reproduced
the two payment workloads and their Waterskin control. The stacks below are
1 ms macOS `sample` observations under `bench_states::run`, excluding process
startup and fixture construction. Counts are inclusive and overlap.

**Slice 7 — Paradise Druid activation affordability.** On the size 4/8/16
Grim Tutor casts, 35 of 36 samples reached `PaymentModel::activation_payable`
and the coupled search. A separate size 16/24 profile found the same path in
56 of 57 samples, including forks that rebuilt payment sources and evaluated
the layer board after taps. At 4/8/16 the priority cast rebuilt 24/80/288
boards and the after-tap cast rebuilt 15/63/255. Both series were zero for
Waterskins. The zero witness-call counter in the Druid rows counts entries
into the arithmetic solver only.

- Hypothesis and deletion. Losing hexproof changes legal targets, but on
  this board it cannot change which sources can pay Grim Tutor's fixed cost.
  Use that distinction in the boolean feasibility check for each offered mana
  activation to eliminate speculative native tap, mode and board-rebuild
  sequences. Use the existing payment model only where its supply remains
  exact across those taps. Keep the coupled check for unresolved dependencies,
  including a payment predicate reading a changed keyword, a tap-sensitive
  discount, a change to haste or a mana trigger. Keep actual layer invalidation,
  action emission and selection of the first executable witness intact.
- Focused check. Run `paradise-druid-taps --sizes 4,8,16 --layers step:cast`
  (digest `db90bfa48c86f1b451c7e804c67f87c6d9dfccaae3ab4e8d3a56eb9734534572`).
  At both checkpoints require fewer rebuilds and lower instructions against
  the 511.82M size-16 setup-subtracted baseline for the two casts combined.
  Check all 18 priority actions and 17 after-tap actions at size 16 in order.
  Use the debug Paradise Druid targeting test, a keyword-dependent payment
  counterexample and the existing coupled payment oracles to check the boundary.

**Slice 8 — Bloom Tender's colors on one board.** All three in-harness samples
at 4/8/16 reached activation affordability. In a separate 16/24/32/40
five-color profile, 26 of 27 samples were in the cast. Nineteen of the 27
were building pure payment models inside the coupled solver, including eight
in `current_mana_output`. Finalizing each Tender scans the same controller's
permanents for the same five colors. The 8-to-16 instruction increase was
3.18× against 1.70× as many cast witness calls.

- Hypothesis and deletion. Reuse the union of effective colors once per
  controller on the same immutable layer board for the unrestricted
  `AddManaPerColor` predicate. This removes a full battlefield traversal per
  additional Tender. Preserve the filtered scan for other predicates and the
  independent debug recomputation. Read the current board after a sacrifice,
  control change, phasing or color change. A payment fork must observe its
  own board. Keep the coupled solver and its source order.
- Focused check. Run `bloom-tender-coupled --sizes 4,8,16 --layers actions,step:cast`
  (digest `ddd20043d4d21c2858b54c6d8a32caf644cd3be0bc7d833b46770706d005637f`).
  Compare the 4.84/11.15/35.40M instruction series and its growth, checking
  the same action identities and first witnesses. Exercise the debug Eventide
  tests for layered colors, mana triggers and sacrificing the only blue source.

For each slice, use the same setup subtraction as the table above, rerun the
debug layer/payment checks and benchmark example self-tests, and preserve the
constructed and curated digests, observation capacities and native skipping.
Recheck the uninstrumented release pair for a global cost. Keep a slice only
if it reduces the measured work with those contracts intact. General costs
of cloning game states and rebuilding payment sources in coupled search are
follow-ups for `engine-performance`.

---

## 4. Author Synergies & Cross-Card Interaction Checklist

- **Akroma's Memorial + Embercleave**: `Embercleave` is red; when `Akroma's Memorial` enters, any `Embercleave` already attached to a creature you control falls off via SBA (CR 704.5n / protection from red), and `Embercleave` can no longer target/equip creatures you control while Memorial is out.
- **Embercleave + Condemn**: Flash-casting `Embercleave` onto an attacking creature and then receiving `Condemn` puts the creature on the bottom of its owner's library while its controller gains life equal to the pumped toughness (`base + 1`, LKI), leaving `Embercleave` unattached on the battlefield.
- **Fiend Artisan + Goblin Bushwhacker**: Tutoring `Goblin Bushwhacker` onto the battlefield with `Fiend Artisan` does not cast it, so it is never kicked and its ETB does not trigger.
- **Goblin Bushwhacker + Embercleave**: Kicking `Goblin Bushwhacker` gives hasty attackers that immediately count toward `Embercleave`'s attacking-creature cost reduction.
- **Bloom Tender + Fiend Artisan / Paradise Druid**: `Fiend Artisan` is both black and green (`{B/G}{B/G}`), so `Bloom Tender` + `Fiend Artisan` alone produces `{B}{G}` (2 mana), enabling `Fiend Artisan`'s `{X}{B/G}` activation; `Bloom Tender` + `Progenitus` produces `{W}{U}{B}{R}{G}` (5 mana).
- **Sphinx's Tutelage + Progenitus (FDN)**: Milling `Progenitus` + a colored nonland card shuffles `Progenitus` into its owner's library (hidden zone -> excluded by CR 701.17c), stopping the Tutelage repeat cleanly with no infinite loop.
- **Paradise Druid + Condemn**: Untapped `Paradise Druid` has hexproof; once declared as an attacker (which taps it), it loses hexproof and becomes a legal target for `Condemn` during declare-attackers/blockers priority.
