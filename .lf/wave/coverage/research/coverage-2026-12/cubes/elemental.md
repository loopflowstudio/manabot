# Elemental closure

The December 1 list has 542 copies across 401 Oracle identities. Main admits
191. Stage 1 accounts for 46 of the 210 missing identities, leaving 164 for
Elemental. The [card ledger](elemental.jsonl) records each identity, all
faces, copies, its delivery owner and a directed obligation for each missing
card. [CubeCobra list](https://cubecobra.com/cube/list/elemental) · [Inventory provenance](../inventory.md)

| Missing cards | Composition | Shared machinery | Single mechanic | Total |
| --- | ---: | ---: | ---: | ---: |
| December snapshot | 142 | 65 | 3 | 210 |
| Elemental PRs | 108 | 53 | 3 | 164 |

Composition means existing rule types appear sufficient. Shared machinery
means a rules capability needs work and has multiple consumers. A single
mechanic is a distinct uncovered rule in this three-list scope. Each tier is
a source review at `bde0e6578`. The ledger's uncertainty notes call out
specific combinations to check before committing a cohort. Main admission
still requires the roadmap's verification gates. [Engine principles](../../../../../../managym/PRINCIPLES.md) · [Roadmap](../roadmap.md)

The 40 missing Adventure cards include two scheduled in Standard. The
existing cast profile and linked exile permission from
[MTG-419](loopflow://manabot/task/MTG-419) are the starting point. Prove the
Adventure lifecycle with a simple inset first, then use Lucky Clover to check
copying the inset spell and Decadent Dragon to check a separate private exile.
Stage 1 HOB and FIN broaden the profile coverage. Beluna Grandsquall and
Edgewall Innkeeper also need to read Adventurer identity from the correct
zone or profile.

Seven missing cards are Sagas and five are Classes. Reuse the existing
chapter and loyalty machinery while keeping Class level purchase and
cumulative abilities in one shared implementation from TMT. The Elder
Dragon War needs a read-ahead entry witness against the current Saga rules.
Jace, the Mind Sculptor, The Wandering Emperor and Vivien, Monsters'
Advocate use native loyalty with distinct library, timing and delayed-cast
obligations. [Class rules](https://magic.wizards.com/en/news/feature/adventures-in-the-forgotten-realms-mechanics-2021-07-02) · [Saga entry rules](https://magic.wizards.com/en/news/announcements/secrets-of-strixhaven-update-bulletin)

## Candidate PRs

Counts are new Oracle identities after the earlier owners land. Start each
PR with its shared boundary and a real witness, then add the definitions
assigned by the ledger.

| Primary batch | Cards | First witness and reuse |
| --- | ---: | --- |
| `elemental-adventures` | 49 | Faerie Guidemother for profile selection and countered Adventure, then Decadent Dragon for private capture and Lucky Clover for retargetable spell copies. Reuse HOB permissions and SOS cast context. |
| `elemental-permanents` | 43 | Hunter's Talent for Class progression, The Elder Dragon War for read ahead and Archangel Avacyn for a delayed transform. Reuse TMT levels, FIN chapter evidence and the VOW exact-face work. |
| `elemental-choices-payment` | 41 | Cataclysmic Gearhulk for a shared keep-set across types, then Water Whip for exact contribution and a zero-target paid spell. Reuse FRA choice work and Stage 1 payment witnesses. |
| `elemental-combat-history` | 31 | Bill the Pony and Plagon for toughness-based damage assignment, then Yorion for the companion setup and retrieval action used by Crucible and Gaelaria. Keep setup and ordinary blink separate. |

Stage 1 ownership in the ledger lists all eligible released set codes and
assigns delivery to the first relevant closure in roadmap order. The 46
are DFT 12, FIN 7, SOS 6, EOE 5, HOB 4, ECL 4, TDM 3, TMT 2, MSH 2 and
TRK 1. Example handoffs are the FIN land Adventure Zanarkand, Ancient
Metropolis and the TMT departure witness Super Shredder. Reconcile whose
batch supplies a card when the Standard sequence changes.

## Cards with their own mechanic

The list owner can take on these rules or substitute cards before the PRs
are scoped. The counts assume the December list.

| Card | Extra work |
| --- | --- |
| Ao, the Dawn Sky | Optional multi-card selection with a combined mana-value ceiling, plus ordered final destinations. |
| Jadar, Ghoulcaller of Nephalia | Decayed tokens cannot block and carry a sacrifice at the end of each combat in which they attack. |
| Nadaar, Selfless Paladin | Dungeon selection, persistent room progress and completion. |

Game owns draft and Limited deck integration. Duplicate copies matter to
collation and pool construction. Each Oracle identity still has one native
definition. The same admitted pool and exact outside-game roster must serve
Academy and bots. [Stage 2 game dependencies](../roadmap.md#stage-2--elemental-crucible-gaelaria)
