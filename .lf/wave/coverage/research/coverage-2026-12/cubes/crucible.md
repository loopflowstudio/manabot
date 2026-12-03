# Crucible closure

The December 1 list has 250 copies and 250 Oracle identities. Main admits
nine. Of the 241 missing, Standard accounts for 18 and Elemental for 10,
leaving 213 for Crucible. Thirteen identities overlap Elemental across all
owners. Sixty-two missing identities are outside both current Standard and
the paper-Arena inventory. [Card ledger](crucible.jsonl) · [CubeCobra list](https://cubecobra.com/cube/list/auto) · [Inventory provenance](../inventory.md)

| Missing cards | Composition | Shared machinery | Single mechanic | Total |
| --- | ---: | ---: | ---: | ---: |
| December snapshot | 164 | 69 | 8 | 241 |
| Crucible PRs | 142 | 63 | 8 | 213 |

Tiers use the [Elemental definitions](elemental.md). December Standard allocations
are ECL 8, FIN 2, TDM 2, EOE 2, SPM 2, SOS 1 and DFT 1. Elemental contributes
Aven Interrupter, Bonecrusher Giant, Brazen Borrower, Marionette Apprentice,
Mockingbird, Nightpack Ambusher, Restoration Angel, Slickshot Show-Off,
The Wandering Emperor and Twining Twins. Their exact earlier batches are in
the ledger.

All six missing companions belong to Crucible. Reuse Yorion's setup and
retrieval authority. Each companion needs its own starting-deck predicate
and tests both as a companion and as an ordinary deck card. Check Jegantha's
repeated symbols, Kaheera's creature types, Lurrus's permanent mana values,
Obosh's odd nonlands, Umori's common nonland type and Zirda's activated
abilities. Use the once-per-game sorcery-speed payment of three to put the
chosen card into hand. Preserve draft copies and the active format's deck
size at setup. [Current companion procedure](https://magic.wizards.com/en/news/announcements/june-1-2020-banned-and-restricted-announcement)

The Chancellors' opening reveals and the Leyline setup choices share a
pregame boundary. Separate the first-upkeep and first-cast follow-ups from
the revealed cards' ordinary battlefield abilities. Confirm the activated
ability and cast restrictions of later batches against the
rules for priority, mana abilities and triggered abilities.

## Candidate PRs

| Primary batch | Cards | First witness and reuse |
| --- | ---: | --- |
| `crucible-setup-payment` | 49 | Validate companions with Yorion and Lurrus, verify the Chancellors' scheduled triggers, and exercise Flash's resolution-time payment. Reuse TMT and ECL cast receipts. |
| `crucible-cast-copy-forms` | 49 | Start with Animate Dead's attachment handoff and Phyrexian Fleshgorger's prototype profile. Reuse Elemental's copy and exact exile paths and VOW's disturb lifecycle. |
| `crucible-layers-combat` | 43 | Prove Swift Reconfiguration's attached Vehicle and source-quality protection on True-Name Nemesis. Use Elemental's layer and combat fixtures and native loyalty for Sorin. |
| `crucible-event-history` | 30 | Gala Greeters tracks used modes per turn, Doorkeeper Thrull gates the cause of triggers, and Ghyrson Starn checks exact damage provenance. |
| `crucible-selection-utility` | 42 | Start with both legal targets in Goblin Welder's simultaneous exchange and both private choices in Show and Tell. Follow with ordinary modes, removal and utility definitions. |

## Cards with their own mechanic

The list owner can take on these rules or substitute cards before the PRs
are scoped.

| Card | Extra work |
| --- | --- |
| Balance | Compute separate minimums and resolve group keep choices in the order lands, hands, creatures. Gaelaria reuses this definition. |
| Channel | Repeatable temporary life-to-mana payment at mana-ability timing. |
| Consign // Oblivion | Aftermath permits only the corresponding face from the graveyard and changes its stack exit. |
| Goblin Welder | Simultaneous exchange with two legal targets linked by controller and graveyard owner. Gaelaria reuses it. |
| Greater Gargadon | Suspend's exact exile timer, cast offer and sacrifice-based countdown. |
| Phyrexian Fleshgorger | Prototype characteristics in the stack, battlefield and copy paths. |
| Platinum Angel | Guard applicable losing and winning conditions during its battlefield stint. |
| Precursor Golem | Copy one single-Golem spell for every other distinct legal Golem with prescribed targets. |
