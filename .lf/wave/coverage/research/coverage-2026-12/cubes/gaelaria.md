# Gaelaria closure

The December 1 list has 545 copies across 511 Oracle identities. Main admits
41. Of 470 missing, Standard accounts for 78, Elemental 24 and Crucible 42,
leaving 326 for Gaelaria. The total pairwise overlaps with Elemental and
Crucible are 52 and 54 respectively. The ledger attributes a shared
identity to its first delivery owner, including cards in all three lists.
[Card ledger](gaelaria.jsonl) · [CubeCobra list](https://cubecobra.com/cube/list/sealed) · [Inventory provenance](../inventory.md)

| Missing cards | Composition | Shared machinery | Single mechanic | Total |
| --- | ---: | ---: | ---: | ---: |
| December snapshot | 360 | 98 | 12 | 470 |
| Gaelaria PRs | 247 | 69 | 10 | 326 |

Tiers use the [Elemental definitions](elemental.md). December Standard allocations
are EOE 15, ECL 12, DFT 8, TDM 8, SOS 7, MSH 6, TRK 5, TMT 5, FRA 4, SPM 4
and FIN 4. The four FRA cards fall in MTG-543's published batch scope.
Elemental contributes the first Hunter's Talent and Stormchaser's Talent
Classes. Crucible contributes Ajani's transformed planeswalker and the
graveyard Aura path from Animate Dead. The DFT closure can prove per-turn
mode tracking with Monument to Endurance ahead of Crucible's Gala Greeters.

Twenty-one identities have a planeswalker face. Two are admitted, four come
from Standard, one from Crucible and fourteen are Gaelaria additions.
Ordinary loyalty entry, damage, activation timing and zero-loyalty actions
already have native machinery. Chandra, Hope's Beacon exercises variable
loyalty cost and optional targets. Grist and Kaito need their zone- or
turn-dependent types. Dack and both Tamiyos exercise durable effects,
including emblems where printed. Keep transformed planeswalkers in the
forms batch and track any cross-batch dependency via the ledger.

Gaelaria adds Lutri's starting-deck name check and reuses Yorion and Lurrus.
Test that repeated nonland names in the submitted starting deck disqualify
Lutri as a companion. Repeated copies left in the draft pool are allowed.
Brain Freeze and Tendrils of Agony have storm
printed, and Storm, Force of Nature grants it to the next qualifying cast.
Reuse Thousand-Year Storm's stack-copy and retarget path. Count all earlier
spells cast in the turn by either player, including countered spells. A
storm copy goes directly onto the stack, and a countered original does not
erase its storm trigger. Test a countered storm trigger as well.
[Storm rulings](https://magic.wizards.com/en/news/feature/modern-horizons-2-release-notes-2021-06-04)

## Candidate PRs

| Primary batch | Cards | First witness and reuse |
| --- | ---: | --- |
| `gaelaria-cast-copy` | 52 | Prove the storm cast count and independently retargeted copies with Brain Freeze, Tendrils and Storm. Reuse Crucible's costs and copy work and the existing delve and improvise transactions. |
| `gaelaria-forms-loyalty` | 46 | Use Kaito and Grist for characteristic and timing boundaries, then complete the other planeswalkers, Sagas, forms and relevant replacement tests. Reuse Standard FIN and both earlier cubes. |
| `gaelaria-selection` | 52 | Prove Atraxa's type assignment and exact pile tracking before adding Doomsday or Opposition Agent. Reuse private selection and simultaneous choices with viewer-safe piles. |
| `gaelaria-combat-history` | 49 | Let exert and additional combat exercise turn scheduling. Check declaration and entry attacking, plus the monarch rules shared by Forth Eorlingas! and Palace Jailer. |
| `gaelaria-payment` | 51 | Lion's Eye Diamond tests activation timing in the mana authority. Keep mixed-color, restricted and cost-derived mana outputs in the payment transaction. |
| `gaelaria-lands` | 43 | Prove that fetches include nonbasic lands with matching subtypes. Reuse Standard's shockland entry and Crucible's animation rules, and check land subtype mana. |
| `gaelaria-permanent-engines` | 33 | Use the grouped token trigger on Staff of the Storyteller and the land-departure trigger on Titania. Then compose routine casts, counters and resolving effects. |

## Cards with their own mechanic

The list owner can take on these rules or substitute cards before the PRs
are scoped. The ledger also retains Balance and Goblin Welder under
Crucible's ownership.

| Card | Extra work |
| --- | --- |
| Chain Lightning | Give the damaged player or permanent controller the handoff to pay and make the next retargetable copy. |
| Demonic Consultation | Bind a chosen name to the post-exile reveal loop and handle a miss through library exhaustion. |
| Doomsday | Select exactly five across two zones, exile both remainders, order the cards and round the life loss. |
| Hexdrinker | Level-up counters and level-band stat and protection changes, distinct from Class levels. |
| Ocelot Pride | Ascend with the permanent city's blessing, then copy the eligible same-turn tokens. |
| Opposition Agent | Scoped control of the opponent's search, private visibility, exile replacement and retained play permission. |
| Painter's Servant | Added color throughout hidden zones, stack and battlefield. |
| Thassa's Oracle | Library-size win condition tied to the resolving devotion value. |
| Through the Breach | Splice the program from a revealed hand card without casting or moving that card. |
| Time Vault | Skip a would-be turn to untap, including when extra turns are queued. |
