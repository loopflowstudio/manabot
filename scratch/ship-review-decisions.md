# Ship-review decisions — 2026-12-01

## Verbatim words from Jack Heart

> can you turn this into one more pass to clean up our implementations
> and maybe check agaisnt the other engiens too
> why th• In practice, neither FRA review checked phase-rs: MTG-542 checked Forge for discard triggers, and MTG-543 logged that prior art wasn't checked at all.
>
> why... not?
> do we need to make it more explicitly part of the job of teh card planning
> i think we need to put it in the card planning skill. is it called card-batch?

## Reading and routing

- Updated `.lf/skills/card-batch.md` (alongside `.lf/skills/card-review.md` from `79b64df55`) so prior-art inspection against `phase-rs/phase`, Forge, and XMage happens upfront during batch planning before primitives are built.
- Added Slice 11 to `scratch/plan.md` for one MTG-542 cleanup pass: unify player turn-history readers and write authority (F3, informed by `phase-rs` `game/ledger.rs`), shrink `PlayerTurnHistory` / cold fields so `size_of::<Game>() <= 5248` passes on Linux x86_64 (informed by `phase-rs` `types/game_state_size.rs`), and audit MTG-542's trigger indexing (`Discards`, `Blocks`, `AnyOf`) against `phase-rs` (`game/trigger_index.rs`), Forge, and XMage.
- Kept out of MTG-542 scope: Hybrid mana (`AnnounceHybrid`) and F15 (`PaymentCost` migration) belong to sibling `MTG-543` (currently running Passes 10–12); engine-wide `StaticSourceIndex` belongs in a separate `engine-performance` Task.

# Ship-review decisions — 2026-12-02

## Verbatim words from Jack Heart

> lg2m. 1a 2a 3a.

## Reading and routing

- **1a:** Filed follow-up Task `MTG-664` (*Index continuous-effect generators with StaticSourceIndex in layer evaluation*) in the `engine` wave (for `--graph engine-performance`).
- **2a:** Dropped `F11` (library-discard visibility per CR 701.9c), `f-fra-bench` (FRA-specific `bench_states` recipes), and `f-cause` (opponent-caused discard).
- **3a:** Proceeding to `deliver` on PR #673.

