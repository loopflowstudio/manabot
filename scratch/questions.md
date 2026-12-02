# FRA implementation assumptions

Slice 2 treats `PerformedThisTurn` as accepting every existing
`KeywordAction`. Library searches therefore use the same committed-event
history as scry and surveil. The search flag follows the five planned
player-turn columns. The preceding turn's immutable histories are shared
across forks, with its noncombat damage total exposed in the observation.

Slice 3 uses the first matching `AnyOf` alternative for context when several
alternatives match one event. Store the existing supertype restriction as a
boxed string to fit the signed toughness bound within the game's existing
inline size ceiling. The serialized supertype remains a string.

Slice 4 keeps the actual entry turn in last-known information so a snapshot
from one turn cannot qualify in another. This advances the match-state hash
to v37. Mabel's entry trigger uses the printed self-or-other subject, which
also matches her own entry if a continuous effect makes her a noncreature.

Slice 5 registers Mowu and Sculpture Treasure as scheduled. The token
creator-reference witness depends on the Jiang Yanggu and Vraska card
definitions in Slice 8. The native slice tests exercise both tokens directly.

Slice 6 animates Memory Trap for the Flickering Hound witness, since the
Hound targets creatures. The witness gives the returned Trap a different
target so the old and new exile links can be checked independently.

Slice 7 binds Flourishing Grapple's "that permanent" with `Remember` in
the first clause, so the bite reaches it only while that target is still
legal. Craterclaw Colossus and Aerid Konstrari count artifacts once, as the
instruction resolves. A token enchanted by Ferocity of the Hunt leaves no card
to return.

Slice 8 uses one optional target for Hapatra's "for each opponent" clause,
since games are two-player. Yoshimaru and Vigorbloom Charm declare one
`TargetClause` per creature and fight with `fight_last_target`. The six
lea.rs cards gained directed tests in `tests/cards/lea.rs` as ledger
evidence. The extension for the Python checks was built with the dev
profile rather than `--release`, to keep the shared machine's load down.

Slice 9 (concept review): discard visibility becomes an explicit bit on
`CardMoved` rather than being derived from `to`/`face_down`. If folding the
discard cost into `discard_card: Option<Box<CardPredicate>>` breaks the
pinned pilot, the break is recorded rather than keeping two fields. F3
(turn-history readers) is deferred to a separate Task; its open choice is
whether the policy sees the whole previous-turn history or only read fields.

Slice 9 as built: the engine grants no abilities to cards in hand (layers
read permanents only), so the "granted self-discard trigger" reproduction is
unreachable. The directed test instead gives a hand Titanbones a
battlefield-functioning graveyard trigger, which must stay silent when it is
discarded, and a battlefield watcher for creature discards per card and per
batch. `CardsDiscarded` now carries its cards so a batch subject can match.
No `token_renames.rs` entry: `ThisDiscarded` and `discard_filter` never
reached `main` or a released checkpoint. The activation still owes the
existing `CostComponent::Discard` when its predicate is any card and
`DiscardMatching` otherwise, so payment records keep their vocabulary.

Slice 10 (F6): the batch member is a generic `TriggerMember::Cards(Vec<ObjectId>)`
rather than a discard-specific variant, so a later moved-card batch event reuses it.
Slice 10 as built: "those cards" binds through `ObjectSelector::Remembered`
like a batch attack, not `Triggering`, whose context is one `Target`.

Sync with main: both sides recorded the same Academy setups and Commands.
Use main's fixture files as inputs and regenerate their derived fields from
the merged engine. Keep main's public-zone mill binding and the branch's
discard binding, and carry `Except::Triggering` into the shared selector check.

Slice 11 (size): the `Game` ceiling was fixed by boxing
`TurnState::combat_attackers` (256 bytes inline, set only during an
attacker-restricted extra combat) rather than narrowing `PlayerTurnHistory`
counts, which would have changed five protocol schemas, the Pydantic
experience models and the Python API. Linux x86_64 `Game` 5280 → 5024,
macOS 5256 → 5008 (cross-checked with `--target x86_64-unknown-linux-gnu
--no-default-features`, since mimalloc's C build needs a Linux sysroot).

Slice 11 prior-art audit (phase-rs `turns.rs`/`ledger.rs`/`trigger_matchers.rs`,
Forge `Player.onCleanupPhase`/`TriggerDiscardedAll`/`PhaseHandler`, XMage
watchers and `BlocksAllTriggeredAbilityTest`):
- Turn-history rollover at the end of the last phase matches Forge and XMage;
  "last turn" is the immediately preceding turn, extra turns included. If
  turn skipping (CR 614.10) is ever added, a skipped turn must not roll
  history over (phase-rs guards this).
- Discard batching per discarding player and matching-only batch binding
  match Forge `TriggerDiscardedAll.setTriggeringObjects`. Adopted nothing.
- Blocks: a creature blocking several attackers was listed once per attacker
  in `BlockersCommitted`; deduplicated per CR 509.3a (latent: no card grants
  multi-blocking yet). The doc citation moved from 509.4d to 509.3a.
  "That creature's controller" binds at trigger time, as in all three
  engines; directed test added.
- Adoptable for F3: phase-rs applies every ledger write through one typed
  edit. The managym analogue is one `TurnState` recording entry point for
  every `PlayerTurnHistory` write, with readers declaring the `history`
  revision. Today writers mix `turn_history_mut` (history), the
  `record_life_change`/`record_noncombat_damage_taken` paths (life) and raw
  `DerefMut` writes (every counter), and several history conditions
  (`AttackedThisTurn`, `LandEnteredThisTurn`, `CardsDrawnAtLeast`,
  `BentAllFourThisTurn`, `SacrificedThisTurnAtLeast`) declare no revision.
- Open check: `CardMoved.visible` is set for a discard shuffled into a
  library (`zones.rs` ~1106); CR 701.9c says such a card's characteristics
  are undefined unless revealed. No FRA card does it today.

Slice 12 (concept review `bfc53721b`, headless choices): keep
`CardsDrawnMinus { subtract }` as the one arithmetic special instead of a
generic offset value; fold `OpponentLostLifeThisTurnAtLeast` into
`TurnHistory { EachOpponent, LifeLost }` (summed; equal under two players).

Slice 13 (concept review `c74befa6d`, headless choice): threshold text uses
digits ("2 or more creatures died this turn"), matching other generated
descriptions, rather than Oracle words ("two or more"), in the simple past for every
subject ("you gained 3 or more life this turn", "you drew 2 or more cards")
so no clause needs verb agreement; Oracle's "you've gained" is passed over.
`EachPlayer` reads as "players"; a chosen-target reader keeps the symbolic text.

Sync onto `08818c023`: use the shared `BlocksAssigned` event and bind the
FRA block trigger to the matching blocker's controller. Keep filtered discard
costs and discard-batch bindings while adopting source-aware predicate
matching and cycling. The shared basic landcycling helper marks every
activation it builds as cycling. Thopter, Sculpture Treasure and Angel use the
catalog's default token naming. Mowu and Lotus keep the names their creators give
them. Replay main's Academy Commands to derive the merged fixture values.
