# MTG-609 open questions

Choices made headlessly while integrating Astra's review; each is in
`plan.md` under "Confirm before build" with its alternative.

1. Is the new family called `scene`? `arena` already names the evaluation
   arena and `format` names deck formats. Decide before Pass 1 writes a
   checkpoint: a saved family name is not reversible for those files.
2. Does the family selector stay private (a `SceneConfig` in the experiment
   recipe and a `policy_input: "scene"` key in Scene checkpoints) until one
   family is retired, leaving the published `ObservationConfig` untouched?
3. Does a legal Sublime Epiphany-shaped pair carry the swap test, with Bumi
   kept for composition only? Bumi's two targets cannot be swapped legally.
4. Is exact Scene re-scoring from a packed batch or a replay enough, with no
   Scene evidence added to viewer JSON?
5. May Scene checkpoints refuse search rollout pools, `BeliefRows` and
   `recent_events` for the comparison?

## Ideas, not scheduled

- Pairwise attention bias instead of pre-attention arrow messages, if the
  fused jagged attention path can carry it.
- Reading `Observation`'s existing display labels and Scene offer operands
  from one native structure, so Academy and the policy cannot drift.

## First implementation

The payment slice uses the private scalar `managym._managym._scene(env)` entry
point. The env supplies its acting seat and published offers. This gives a
live native action to execute while the full Scene layout is still being
decided. The model only admits the pooled-mana decision for this slice.

The first Epiphany fixture used a subset index. Pass 1b replaced it with printed-order picks before any Scene recording was written.

## Concept review 2026-12-02 (modal choice), taken headlessly

Q1a convert Azula Always Lies with Epiphany; Q2a printed-order mode picks for
spells and triggers (changes Bumi's trigger offers); Q3a single-mode spells on
`chosen_modes`. Reversible until a Scene recording or capture exists; see
`plan.md` "Concept review 2026-12-02".


## Pass 1b compatibility choices

For v16, keep the existing `mode` field for zero or one choice. Write
`chosen_modes` in printed order when several bullets are chosen. Keep the
existing learning tokens for a modal rule's delimiters so extracting the
shared Rust type changes only Epiphany and Azula in the printed catalog.

## Pass 1c fixture choices

The priority pair uses Bumi choosing zero or one untargeted bullet, followed by
Opt. Only the lower trigger’s program changes. Both branches offer Counterspell
and pass. The private pile pair starts from the same priority decision before
Curator inspects the library. Both worlds reveal one Curator and conceal four
different cards. These fixtures use the private scalar Scene entry point.

## Pass 2 learning probe

The supervised priority label asks whether the first chosen mode targeted the
tapped attacker. The target label asks which creature received that mode,
through a live Unsummon response. Either creature attacks on each board. These
are labels for reading the binding, independent of whether either move would
win the game. The 600-step local CPU cap and prediction were committed before
scoring in `6e513fa8b`.

## Concept review 2026-12-02 (priority), taken headlessly

Q1a priority `about` = top stack item (not Pass focus); Q2a every one of five
seeds for done-when 2 and 3; Q3a Role split and typed columns after the probe,
in Pass 2b, before any Scene checkpoint. See `plan.md`.

## Pass 2a probe choices

Kept the eight training creatures and selected five fresh holdout printings
that tap to attack and accept both modes. Each seed controls initialization,
training permutations and minibatch order. The holdout permutations use 610
for every seed. Prediction and printings were frozen in `0229fe3ba`.

## Pass 2b board and combat

Use one anonymous row per concealed hand or exile card until the stacking measurement. A visible card joins by its exact object. Passing on an empty stack names the immediate rules step once everyone passes, including first-strike and repeated cleanup steps. The attack and block decision names the declarer on the prompt and the proposed defender or attacker on the offer.

## Pass 2b delayed triggers

Use Jace, Reality Sculptor and Garruk, Curse Breaker for the fixed-weight priority check. Both create repeating attack watchers with the same expiry. Mask the watcher's source printing in both branches to isolate its body and predicate at the same Counterspell/pass choice over Opt. Searing Blood beside an earthbent land supplies the independent firing and cleanup branches.

## Pass 2b prepared spells

Use Peer Review as the comparison for Soul Tether. Both are untargeted prepared
sorceries. Countering both originals before Codie resolves and countering the
first copy leaves the same board with one copy under Opt. Mask the remaining
copy's source printing in both branches to isolate its effective program.
Keep an extra copy of both insets in exile. Blanking only the lower copy after
encoding otherwise leaves the GRU with different packed shapes and produced up
to 3.6e-7 of FP32 roundoff. With both texts present the blanked outputs are
bit-identical.

## Pass 2b alternate faces

Keep the offer focused on the physical card. Use its existing catalog field
word for an Adventure or Omen and its separate definition reference for a
modal back face. Monica Rambeau and Photon both have empty spell effects, so
their cast offers exercise the face reference alone. Use Tidal Haven for the
land case.

## Pass 2b replacement orders

Use the affected player or permanent as the prompt's subject. A separate arrow
identifies the damage source or the source of the counter placement. For a
resolved prevention shield, focus the offer on the protected permanent and
give the creating spell its own definition operand. Fog Bank with Fleeting
Flight exercises both replacements on the same permanent.

The CR 616 fixture supplies its own prevent-one rule. For the Torch check,
Fated Firepower cast at X=1 and Twinflame Tyrant give a Lightning Bolt two
printed rules with observable, order-dependent outcomes.

## Pass 2b zone moves, creation and life gain

Use the visible moving card as the subject of a zone move and the affected player as the subject of creation or life gain. Carry the damage source on each lifelink proposal when it is queued. Add Vampire Nighthawk to the Hawk and two Angels fixture so exchanging two simultaneous gains would fail the check.

## Program encoder comparison

Pool long programs and instruction spans by their mean contextual state. Add sinusoidal token positions to the transformer and use pre-normalized trunk blocks with a final normalization. Both GRU arms use the same mean pooling so their comparison isolates the source of span context. Numeric fixtures and learning runs use FP32. The selection rule was frozen in `5d53ce58c`.

Use eight real Epiphany priority positions at width 384, six heads and eight trunk blocks for the local optimization check. Keep the learning comparison at its planned width 160. Printed characteristics and printed abilities accompany the card identity wherever a native row names its printing.

## Pass 2b effect execution

Use the live six-pair fixture as the authority for row and arrow identity.
The two Gray Ogres in it have the same printing and characteristics. Swapping
which Ogre an instruction taps must change its join, even when scoring the
two equivalent boards gives the same result. Use Uncharted Voyage for the
separate Torch check, where its target’s owner has two different legal moves.

## Sync with main's FRA turn history

Keep Scene's shared step prediction and printed mode declarations. Advance the
new previous-turn history at the existing turn boundary, and keep main's
damage source attribution and shared Morbid count on the affected cards. Bring
the incoming FRA modes onto the shared declarations. Use main's pinned v11 deal
and replay the Academy Commands to refresh their digests for the merged catalog.

## Combat damage assignment

I used the engine's damage assignment walk to recover the source and recipient
of each amount at the pending split. The saved list counts discretionary
choices across *all* attackers and skips forced amounts. Scene reads each
arrow's amount as the same integer program used by the offers, including zero.

## Opening hands

I put each remembered library depth and printing together on its owner's player
row. The engine already records viewer-specific library facts independently of
card identity. That lets the chooser remember the bottom order through turn one
without identifying a hidden object or adding an opening-hand row.

## Activation text and library searches

I included the catalog's activated-program kind in each activation offer so
unchanged abilities share a single encoding with their printing. A granted
ability names the second permanent when it pays part of the cost. For a
partially completed library search, Finish carries the successful branch
because the native decision commits the cards already selected.

The text-observation description for Fishing Pole says to exile the Pole,
while its native description says to tap it. Playing the ability tapped it
and put on a bait counter. The grantor-cost label in `manabot/semantic/text_observation.py` is a
separate correction.

On the two seed-609 decisions that previously stopped projection, median
native projection / host preparation / forward times in µs were 324 / 2,025 /
44,833 for Clue (21 rows, two offers, 1,020 packed words) and 138 / 3,477 /
88,301 for Bushwhack (51 rows, 12 offers, 2,518 packed words). Default
width 160, eight heads and eight blocks, one CPU thread, 30 timed calls
after five warmups on the shared machine.

## Activated targets and linked exile

I used the same public play-grant terms that v11 already encodes for a visible
exiled card. Scene attaches each permission’s own source and caster to its
span, so a card with two permissions can name which one a cast uses. A prepared
spell keeps its existing dedicated source link and cast offer.

At the seed-609 stops, native projection / host preparation / forward took
517 / 2,343 / 56,906 µs for Kaito (27 rows, three offers, 1,312 packed words)
and 692 / 2,545 / 95,056 µs for Azula (37 rows, two offers, 1,586 words).
Medians of 30 calls after five warmups on one CPU thread, default width-160
eight-block ScenePolicy, development engine on the shared machine.

## Sync with main's rules examples

The five Academy fixtures had identical setups and Command sequences on both
sides. Use main's fixture definitions and regenerate derived values from the
merged engine. Keep main's hand and public-pile exposure in the shared card
walk. Scene names public pile offers first and second and retains the
face-up and face-down roles for private splits.
Crew and saddle display reserved creatures as selections until their taps
commit. Scene maps the new native payment action to Finish and keeps the
tapped-for-power arrows on the pending ability after payment.

## Private library inspection and ordering

I used the printed inspection instruction with the live predicate and
remaining choice bounds. The resolving row points to inspected cards in
library order and to cards already placed in a pending order. These ranks
come from the rules decision. The existing viewer walk supplies the card
rows and handles information sharing.

The decision context at Foundations choice 148 names Vivien Reid as the
source of the inspection. The prior walk logged the last spell seen on the
stack and attributed the prompt to Bushwhack.

## Trigger placement

Waiting occurrences use the existing ability row and source link. I included
triggers from the current placement group so they stay visible through its
mode and target choices. The native trigger ID serves only to match each
published offer to its occurrence. The offer focuses that row and shares
its instructions.

I used one `TriggeredBy` edge to the event operand the rules already retain.
The viewer reference supplies a public last-known printing after departure and
omits unavailable operands. The ability's source and any chosen targets keep
their own links. Scene uses the trigger number only to bind the offer.

The next pass starts with the four extra TLA seeds because TLA is the CUDA
training workload. The wider walk also found Wary Thespian’s surveil in
Foundations. It remains a separate projection case.

## Hand activation and card selection

I reused the catalog activation program for hand and graveyard offers, with
the rules engine’s current mana price. A selection from a zone uses the same
branch projection as a library search. Its prompt adds the zone and the
player who owns it, and its card joins come from the existing viewer walk.

## Announced payment taps

Scene keeps each eligible tap payment and its projected balance in one
operand. When the tap opens a pip choice, the same operand moves to its own
offer. The Scene projection resolves all offered taps with one payment model.

## Announced sacrifice

The sacrifice offer gives the remaining mana for that branch. The pay offer
includes the additional pips in that same balance. While mana is being paid,
the exact reserved permanent reaches the announcement through
`ReservedSacrifice`, read from the engine's payment receipt.

## Surveil

I used the inspected library order and existing selection edges for cards
marked for the graveyard. The native finish offer keeps the unmarked cards
as a group. The library-ordering decision supplies their individual offers
when more than one remains.

## Scene graph implementation

Scene currently emits one node per occurrence. Preparation supplies a count
of one per node. Each layer weights an edge's message by the count at its
sending endpoint. The count test uses repeated identical edges to check both
directions independently. Node stacking remains in Pass 2b.

The edge-output projections start at zero. The swap, attachment, exile, and
gradient tests assign them deterministic nonzero weights when testing what a
learned message can carry. For the two board acceptance tests one block's
global attention output is disabled, isolating the specific link.

## Retargeting

The prompt's subject is the live occurrence or the pending copy. It uses a
separate link for the resolving effect. I used instruction-bound edges for
the current inherited target and earlier picks. A pending copy links back
to its original while that exact occurrence is on the stack. The copy's
retained face supplies its text when the original has left.

The rules keep divided shares by slot through copying and retargeting. Two
slots of one clause can have different shares even when they use the same
instruction.

## Divided targets

Scene uses one amount per target slot for the current whole-spell and
per-clause divisions. A positive whole-spell share takes precedence if both
rule fields are ever populated for a slot. An unassigned slot retains its
target and instruction before it has an amount. The prompt carries the
remaining budget, and the offer carries the chosen amount and resulting
balance. Torch reads the share and span through the shared program table.

The text renderer currently rejects Rolling Thunder's `divide_amount`
stage. The Scene check takes the published native offer directly.

## Counter distribution

The prompt carries the counter kind and remaining count. Each native
selection offers one counter of that kind and points to its recipient.
The creature rows show completed placements through their counter badges.

## Scry

I reused the ordered edge for both drafts and bound it to the destination's
`LibraryEnd` word. Scene reports ranks in draw order at both ends, so a new
bottom pick sits above any earlier bottom picks. The existing viewer card
walk supplies the inspected rows through the final pick.

## Learn

I used the published retrieval offer to admit an outside-game Lesson node.
It shares the ordinary card embedding and carries no zone or inventory ID.
I kept the revealed printing's minimum count on the player's row, using the
rules engine's public hand knowledge without assigning it to a hidden slot.

## Resolving permanent choices

I reused the selection operand with the bound effect as its program so the
same projection can serve sacrifice, tap and other permanent choices. A
decline skips that effect and resumes the instructions on the resolving node.

## Mana output choices

I attached each interrupted mana balance to the spell or ability that owes
it. The prompt links those subjects separately from the source offering the
mana and the permanent that caused a triggered bonus. This keeps each
balance with its subject when activations are nested.

The earlier Foundations seed stops at 806 and 813 lacked the complete walk
setup. The first two playable train pools with the native heuristic reached
game over on both seeds before any mana production choice. White Lotus
Hideout and Heartbeat of Spring supply directed evidence for the pass.

## Mana activation fees

I used the native activation snapshot for the payment subject so its terms
survive changes to the source. The selected-tap prompt uses a separate
TapCost word for the remaining number and predicate. I floated Mountain
before announcing White Lotus Hideout so choosing to tap Island creates
a spend choice and leaves an observable difference between the fee paths.

## Optional X payments

I gave the amount selection its own `ChoosePaymentX` prompt and reused the
existing numeric `X` operand. The test exercises paid X=0 because it creates
a reflexive trigger and decline skips it. The first run found that the stack
row dropped the native X even though the waiting trigger retained it.

## Revealed-hand discard

I reused the discard prompt with the count, hand zone and live filter. The
existing reveal projection supplies all printing counts and the exact card
rows for candidates. The offer path reads the engine's published actions.

## Legend-rule choices

I used a dedicated keep operand and the existing Selected edge for picks
from earlier groups. Native offers define the current group. The fixture
uses Giant Growth to distinguish the Sukis and puts both Gran-Grans under the
other player to check that the draft stays visible when the chooser changes.

## Enter-as-copy choices

I reused the zone-move prompt's subject for the entrant. Copy offers carry
the selected native replacement's rules text and reuse the X operand when
the entering spell paid a positive X. Altered Ego tests that the paid amount
reaches the policy and the resulting permanent.

## Entering attackers

I reused the zone-move prompt for the pending token and the Attack operand
for each published defender. The EnterAttacking prompt identifies the timing
of the choice, and the existing combat edge carries the chosen defender once
the token enters.

## Entry values

I reused the zone-move prompt and the existing program words for colors and
creature types. A range offer carries its first and last type names in order.
The same prompt handles Lost Order of Jarkeld by pointing its offer to the
opponent's player node.

## Simultaneous entry order

I reused the zone-move subject projection and let each order offer point to
its own pending entrant. The offer carries the kind when it selects an entry
value question. The two identical Voice copies share a score, and the native
steps preserve which copy gets each color.

## Card naming

I used group bounds as ordered by the native naming scope. Each installed name
uses the shared definition embedding where it has one and a Scene text word
for a name-only inset such as Soul Tether. Fixture-only names remain
unembedded, as in v11. A retained entry answer lives on the specific entrant;
the prompt points to answered entrants while the simultaneous move is pending.

## Distinct-name search and revealed split

The first Teachings split pick moves to the graveyard before the second
prompt opens. I used the public graveyard row for that committed pick
and the native offers for the cards still available. The split prompt
caps its remaining count at the number of revealed candidates, including
when the searcher finishes after one pick. Three Dreams uses the same
search prompt and its own hand destination.

## Manifest Dread

I reused the inspected-card edges and one focus per offer. The offer's program
records face-down entry and the other card's graveyard destination. A native
face-down column distinguishes the manifested permanent from a face-up copy of
its nameless form. The printing still follows the existing viewer entitlement.

## Turning a manifest face up

Resolution spending keeps the same subject as the payment prompt. When turning
a creature face up, the completion names the change and its source points to
the existing permanent row. The board's viewer entitlement supplies the
revealed printing while the permanent still has face-down characteristics.

## Foretell

The spending prompt points directly to the selected hand card. The native
exile permission supplies the terms of the later cast, so the new offer role
only describes paying to foretell.

## Free casts from hand and single-card exile

Yue and Solstice use the resolving subject link. I kept Cascade's existing
link to the exiled hit and shared its face projection. Solstice's decline
names the same exiled card as the cast and carries the hand destination.
For the Solstice fixture, removing both other nonlands from the library
makes Twinmaw Stormbrood the first nonland regardless of the number of
Mountains exiled.

## Etali and Planetarium

Etali's prompt links the remaining visible exile group. The native offers
determine which cards and faces can be cast. Planetarium reuses the resolving
trigger's inspected-card edge and the engine's library visibility. Both
declines leave the relevant cards in their current zone, so the existing
plain decline offer covers them.

## Paid casts during resolution

The native cast authority supplies the offered face and exile replacement.
Scene previews fixed mana prices and leaves variable prices to the
announcement and payment prompts. Bilbo's replacement uses the existing
graveyard redirect program on both the offer and the spell. The Rioter
fixture uses two identical sources with different exiled Allies to check
that only the attacking source's link can be used.

## Sync with the FRA cost and choice changes

Scene uses the shared cast window and visible-card walk. Its offers follow
the engine's announced cost and hybrid choices. Elemental Teachings marks
the opponent's picks while the lands remain revealed in the library, then
the engine moves the complete split together. Academy fixtures are replayed
from their existing Commands to record the combined engine's digests.

## Announced tap costs

The sync already projected the native tap offers. The shared `TapCost`
prompt uses the same predicate, remaining count and purpose for mana and
other abilities. `TappedForCost` reads the engine's receipt for printed
and station taps, including a source that paid its own tap symbol. Crew
and saddle keep `TappedForPower` for their power contributions.

## Announced discard costs

I gave the cost its own `DiscardCost` prompt and reused the native card
offers with `SelectCard`. `DiscardedForCost` follows the payment receipt
to the exact discarded object when it has a visible row. The same link
works during mana payment and on the stack for both spells and abilities.

## Announced behold costs

Scene uses separate offer roles for choosing a permanent and revealing a
hand card, keyed by the selected object's native zone. One `Behold` prompt
holds the predicate and remaining mana. The native receipt and shared
visible-card walk govern the exact-object link and how long it is public.

## Scene self-play admission

The first training slice uses both-seat complete games and carries the native
action kinds into the existing action-type-uniform reference. I disabled
Scene's supervised identity dropout for the frontier smoke so collection and
the learner see the same initial behavior distribution. The CPU diagnostic
used two streams and 32-row logical minibatches to find projection gaps at
zero rental cost. Reuse the confirmed TLA workload for the CUDA timing pass.

## X announcements in Scene

Spell and ability announcements share the X prompt and carry the amount
directly from the native action. The activation node uses the effective
public program locked in at announcement, including its cost and instructions.

## Sync with Crimson Vow

Dai Li Indoctrination keeps the shared modes rule and its mandatory discard.
The same Scene prompt exposes Decline when the engine offers it for a
revealed-hand discard. Payment lookup uses the existing activation object
shared with Scene. Academy fixtures start from main's retained Commands and
are replayed against the combined engine for their derived fields.

## Sync with the VOW Blood batch

Keep main's sacrifice feasibility and prospective entry rules. Scene reads
the native countdown and the same entry-copy replacement that legality used.
Markov Retribution keeps its three established offers in the shared modes
type and tests whether the targets can satisfy their relation before
offering a mode. The five Academy fixture inputs agree on both parents.
The combined catalog gets its own conformance receipts.

## Scene R1 card bank and native batches

R1 uses a lazy bank keyed by the definitions admitted in each batch. Printed
programs with definition references stay in the runtime table so a full
program shared by a card and an offer still shares its identity-dropout draw.
The bank retains token states and card sums for the remaining printed
programs. Gradient-bearing batches encode their live catalog slice with the
current weights. Checkpoint keys and training input receipts keep their
previous form.

The six baseline failures had two causes. Five directed fixtures needed to
choose hybrid symbols before payment. The remaining fixture exposed a missing
Scene join to the chooser's inspected cards already placed in a bottom-order
draft. The retained draft now supplies those joins without changing the
native offers.

Paired local CPU comparison against `69b23fd27` used the default width 160,
eight trunk blocks, one Torch thread and 100 measurements after ten warmups
per arm. It scores the same priority position in each arm, including a
pending Opt at 29 nodes and a wider battlefield at 57 nodes. Times are
medians in milliseconds.

| Position | Prior preparation | Prior forward | Packed scalar preparation | Warm forward |
| --- | ---: | ---: | ---: | ---: |
| 29 nodes, four offers | 0.497 | 3.918 | 0.293 | 1.752 |
| 57 nodes, six offers | 0.999 | 9.384 | 0.395 | 2.303 |

Scalar preparation includes packing; these times exclude projecting the
native decision. The paired prepared-plus-forward medians fell from 4.428
to 2.044 ms and from 10.395 to 2.699 ms. CUDA timing remains in R5.

A separate same-weight FP32 comparison across six Azula and Sublime Epiphany
positions found a maximum logit/value difference of 1.79e-7 and a maximum
parameter-gradient difference of 1.91e-6 across the transformer, GRU and
separate-GRU encoders. This checks deterministic scoring and gradients.

## Scene R2 decision bindings

The native viewer projection lives in `managym/src/flow/decision_view/`.
It uses the published action list to bind an answer edge to each native slot.
Announced targets reuse the selected text's span. Payments, drafts and
proposed events carry their live terms on the holder. Scene packs those edges
alongside the native chooser and action metadata the collector uses.

R2 leaves Academy's current decision surface in place. Academy can consume
the shared native view when its presentation is wired to it. The Torch
trunk still passes messages on committed edges. It reads the offered edges
in the action scorer. R3 adds them to the message kernel and changes the
value readout. The earlier private Scene layout is rejected during checkpoint
admission. New Scene checkpoints reopen through the same Torch backend.

The Foundations coverage used two 60-card decks checked against the FDN
constructed card pool. Seeds 60900–60919 stepped published choices through
game over. The manifest determinization fixture compares the complete packed
decision bytes for the uninformed viewer, and the TLA smoke checks native
seat attribution, replay slot support and an Adam update.

Verification for `7288d22b7` passed 19 focused Rust tests and 190 Python tests
across Scene, TLA rollout/update, package boundaries, and the manifest roots.
The unavailable MLX check skipped. The public API snapshot and changed-file
lint checks passed.

## Scene R3 contextual bindings

R2 supplied the holder's program coordinates and one answer per native
action. R3 pools those token states once per span and uses the same binding
for messages in every Torch block and the policy readout. It retains the
existing separate-GRU ablation, whose spans are encoded independently.
The live Azula targeting test differentiates an offered binding through a
token before its selected span.

Messages divide by the square root of the incoming sender mass for their
direction and status. Native nodes currently have unit count. The sender
weight and degree already accept multiplicities for R4. Offer actions gather
edge rows by native slot and add no attention tokens. The critic selects the
chooser by the native `is_viewer` column and also reads the turn. Private
checkpoints from earlier passes require their writing revision. The new
architecture receipt participates in admission for both checkpoints and
training saves.

Verification passed 194 Python tests, including the directed Scene fixtures,
twenty Foundations games, TLA collection and Adam, checkpoint rebind, the
pinned v11 pilot and the hidden-world comparison. One MLX check skipped.
The final permutation fixtures and program tests passed all 21 focused
checks. A live one-step modal probe trained through its normal entry point.
The public API snapshot and changed-file lint checks passed. No Rust source
changed. CUDA timings and learning comparisons remain in R5.

Paired CPU timing against `f453ccad3` used one thread, width 160, eight
blocks, ten warmup calls and 100 alternating timed calls per arm. Both
positions have 20 nodes. Times are medians in milliseconds from the same
native row, with warm printed text and gradients disabled.

| Position | Offers | R2 prepare | R3 prepare | R2 forward | R3 forward | R2 total | R3 total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Opt pending at priority | 3 | 0.299 | 0.286 | 1.655 | 1.822 | 1.951 | 2.109 |
| Sorcerous Spyglass name leaf | 62 | 0.415 | 0.426 | 1.983 | 2.281 | 2.394 | 2.728 |

R4 can reuse the current sender weights. Test stacked equivalence through
both directions of an edge and through attention before measuring the
longer sequences from deck pools.

## Scene R4 stacks and disclosed pools

Keep exact endpoints for current offers and committed edges. For unbound
physical cards, require both native rules interchangeability and equal Scene
data and text. A folded native offer still needs its own representative.
Stack equivalence is checked at fixed weights with identity dropout disabled
by evaluation mode. In training, a stack receives one identity dropout draw.

Reuse the native visibility and decklist authorities. A closed game gives the
viewer their own pool and facts learned about the opponent. Take exact shown
cards and remembered ranks out of the pool once. Subtract only the part of a
remembered hand minimum that the shown hand does not already cover. A concealed
manifest's public row names its occurrence while its printing stays in the
pool. The paired determinization test caught this distinction.

Certainty reaches the node projection as a scalar. Count changes attention
logits and the mass of incoming messages. The actor and critic still select
their individual endpoints. The augmented head is a multiple of eight for
the existing jagged SDPA call. Earlier private checkpoints use their writing
revision because they lack the saved multiplicity architecture and columns.

Verification at `4c0b4c141` passed 26 native interchangeability tests and
198 focused Python checks across the initial run and the repaired fixtures.
The unavailable MLX test skipped. The native stack expansion agrees in logits,
value and attention/message gradients. The public API snapshot, pinned v11
pilot and changed-file lint passed. CUDA cost and head-to-head are R5 work.

The local Etude run `mtg-609-r4-cpu/scene-small@40902` used commit
`4c0b4c141`, the declared `scene-small` job from `tla_frontier.training_jobs`
with `scene_smoke=True`, and overrides `device=cpu`, `workers=2`, `streams=2`,
`updates=10`. The temporary tracking directory kept the run local. The
production recipe used w64, float32, its default identity dropout, one Torch
thread and 16 learner execution rows. In 51.65 seconds wall and 577 MiB peak
RSS, it completed 20 games, 3,893 learner decisions and 781 Adam steps. The
raw and EMA checkpoints reached update 10. A fresh process loaded the raw
checkpoint, scored both native offers on a 47-node TLA opening position with
13 multiplicity rows, and stepped the selected offer. USD 0 in rentals.

## Scene R5 mixed-policy admission

Vector evaluation uses outcome-only stepping when Scene is seated. It reads
each active slot through the acting checkpoint's input family. A v11-only
vector keeps fused encoding and can still backfill legs with the same layout.
Replay records keep the game's shared action settings, and each registration
binds its checkpoint family and observation ABI. A mixed game may capture
history for v11. Scene reads the current decision and refuses a checkpoint or
ablation that requests history.

Academy asks the live engine for Scene only when its loaded session uses it.
The session gets the current chooser's viewer-safe graph and all offer slots.
Inference widens the action capacity for that decision, preserving Academy's
complete offer set and Command binding. Search refuses the family at admission.

I chose two of the frontier's frozen corpus deals for the input comparison.
Each plays all four crossed deck and seat legs. The runs and timings are
exploratory. [Receipts and procedure](../experiments/reports/tla-scene-v11-small.md).

The family fork extends to checkpoint reading, the live input reader and
the acting policy. Removing Scene removes its native and Python packages,
Torch policy, named checkpoint branch and Scene reader choices in evaluation,
scalar play and the Academy provider. Removing v11 would retire its published
policy input on a release boundary, then remove the observation layout and
encoder, v11 preparation and checkpoint binding, and the corresponding Torch
and MLX model graphs. The native viewer observation, replay journal,
printed catalog, `Prepared` and shared learner survive either removal.

RunPod did not admit the smoke, and the first Colab allocation refused.
An existing Colab L4 lease accepted the Scene smoke. I reused that lease
for the sequential v11 control. After two launcher lock refusals, Etude
admitted the queued control. The profiler shows the largest collection gaps
in host preparation and inference.

## Concept review 2026-12-03, taken headlessly

Q1a (move the decision view under `managym/src/scene/`), Q2a (drop
`certainty`), Q3a (shared game-settings record and family protocol before the
comparison is read) and Q4a (Scene history as a separate Task) taken as
recommended; all are reversible renames or private-column changes. Q5 (does
the pairing table read wrong) needs a person. See the plan's dispositions.


## R6 family boundaries

- Scene edge labels use the shared program encoder as single-word programs.
  The packed edge table stores labels separately from literal text and amounts.
  Identical manual tap labels share one arm and retain the same word.
- Scene-only play opens without a v11 layout. Kept games retain the existing
  observation-hypers receipt shape so the Command replay reader needs no
  migration. Private checkpoints written before typed edge labels require
  their writing revision.
- The injected Scene read failure aborts an update after one committed choice.
  The ordinary native guard retains the active frame and the committed prefix.
  The collector learns no partial batch. Capacity recovery and step-isolated
  game errors remain separate code paths.

- Local verification built the debug extension and checked Rust with Python
  bindings. The Scene suite with self-play and mixed-family evaluation passed
  146 cases. Focused Scene-only vector, Academy Watch, v11 GRU blanking,
  collection and quota cases passed. The pinned pilot and public API check
  passed. The package boundary run skipped its MLX-dependent check. Seven
  native trigger-order tests passed, including the Scene context fixtures.

## R7 host preparation and comparison admission

One complete-games rollout of the 16-stream TLA Scene recipe supplied 2,889
unchanged native rows. The warm host-only median fell from 0.661 to 0.476 s
across the original collection batches and from 1.772 to 1.008 s across
16-row learner chunks. All prepared arrays matched before and after, except
the unused GRU schedule omitted from the transformer input. I kept the
optimization in Python so the model, native rows and checkpoint identity stay
the same. Real CUDA preparation includes transfer and is still unmeasured
after the change.

The normal Etude recipe uncovered a remaining v11-only lookup in run-wide
corpus logging after R6. It now writes Scene's named input, and the SQL
reader admits it alongside older versioned records. The frontier evaluation
callback now checks Scene's decision settings and keeps its full layout check
for v11.

I used w64 at the existing 16-stream L4 workload for both MEDIUM seeds and a
six-hour ceiling per attempt, based on the SMALL timing. The comparison
selects raw milestones u50, u100, u200 and u400 for each matched seed and the
full frozen deal panel. The prediction and USD 14 limit are committed in the
report before scoring. Colab's single-slot preview proposed one L4 run and
queued the other three, with cost unknown until assignment. The two-slot
preview would pack the two Scene seeds together, so use the single-slot
offer for the latency comparison. No rental was started.

Both fresh SMALL CPU arms finished 10 updates through `etude train` with
two streams and workers. The repaired frontier callback played all eight
crossed legs on deals 21591000 and 21591001, and each replay reproduced its
committed choices. Receipts are under `.runs/mtg-609-r7/verify-track` and
`.runs/mtg-609-r7/verify-local`. Use an isolated `ETUDE_HOME` for a fresh
local run under a name already known to the launcher. For local retained
evaluation, create the directory named by `ETUDE_OUTPUT_DIR` before calling
`etude eval`.

Focused Scene program, vector, checkpoint, and self-play checks passed.
Frontier declarations, mixed checkpoint registration, corpus queries,
report helpers, the pinned v11 pilot and the public API check passed.
The full Rust and Engine Budget checks remain in CI, as does the
MLX-dependent check deferred in R6.

## R7 L4 admission

I kept the single-slot Colab offer so each arm has the L4 to itself, and
retried once after Etude confirmed the first refusal acquired no machine.
The retry hit the same capacity limit. The experiment status and run list
were empty after both refusals. [MEDIUM report](../experiments/reports/tla-scene-v11-medium.md#l4-admission-on-2026-12-03).

The matched-seed declaration test passed. The first admission attempts used
the original caps. On the selected Etude server, pass the storage URI
explicitly and get its credentials from Doppler.

```sh
doppler run -p manabot -c prd -- uv run etude launch experiments/tla_frontier.py \
  --experiment mtg-609-scene-v11-medium --revision 2dea9c7fc1a465fdbddfa347925457d2f69b6d50 \
  --rent colab-l4 --source r2://manabot/jobs --quote
```

### RunPod fallback

The experiment allowance now reserves USD 4.50 for each of four training
runs and USD 2 for evaluation. The launch declarations still select
`2dea9c7fc` for the workers. The matched-seed test and `etude check` verified
the four six-hour declarations.

I used `mtg344-l4` because it allows four rentals with one run per machine.
The Doppler-backed availability check returned USD 0.69/hour. The direct
quote on the selected server failed because its SSH request could not see
the RunPod key. I submitted through its existing scheduler using
`etude queue`, which uses the scheduler's installed credentials and
preserves the remote ledger.

```sh
doppler run -p manabot -c prd -- uv run etude queue experiments/tla_frontier.py \
  --experiment mtg-609-scene-v11-medium --revision 2dea9c7fc1a465fdbddfa347925457d2f69b6d50 \
  --rent mtg344-l4 --source r2://manabot/jobs
```

The accepted submission is `bc449ca637d9`. Etude reserved USD 18 against
the USD 20 limit and showed all four rentals starting with worker source
`2dea9c7fc`:

| Run | Machine |
| --- | --- |
| `scene-medium@40901` | `mtg344-l4-298f048c3f0a` |
| `scene-medium@40902` | `mtg344-l4-f44cd12869a9` |
| `v11-medium@40901` | `mtg344-l4-c9e8bb417321` |
| `v11-medium@40902` | `mtg344-l4-2bd62a385e0b` |

Read active seconds from the matched checkpoints' `training_seconds`
clock and final spend from Etude after cleanup.

### R7 readout checks

The current Scene fixtures passed 40 focused tests, including the five-seed
delayed predicate and prepared-copy checks, both mode-to-target swaps,
concealed hand and exile, execution, replacement order and spend choices.
These cover selected cases from done-when 2–6. The full six-case execution
matrix and the five-seed held-out learning criterion still have no new result.

The readout in `.runs/mtg-609-r7/read-medium.py` found eight attempted,
valid and replayed legs on the retained SMALL fixture and counted each leg
once. Use the same reader for MEDIUM. The plain `etude checkpoints` command
lists the entire shared bucket before filtering, so this reader and
`.runs/mtg-609-r7/evaluate-medium.py` scope Etude's listing to the experiment.
The declared evaluation ran on local CPU without another rental. Its
output and track directories under `.runs/mtg-609-r7/` isolated the pass
from the earlier SMALL fixture.

Both v11 controls stopped in native policy preparation at the frozen
revision with missing keys `(1, 0x230ea790)` and `(1, 0x47144d73)`.
`catalog_token_value` maps those keys to `HybridAnnouncement` and
`/HybridAnnouncement`. Neither key is in `runtime_tokens()` or the printed
catalog. `CastChoices` serializes the structure when `hybrid` is set. The
`runtime_only_programs_have_catalog_tokens` fixture only exercises
`hybrid: None`, so it does not cover the failing serialization. A registry
repair needs a fresh v11 training decision before the comparison repeats.

With both v11 runs terminal, u50 at seed 40902 was the only possible match.
Its raw checkpoints were scored while the two Scene runs finished, since
later Scene checkpoints could add only completion and timing evidence under
the frozen declarations. `etude wait` confirmed all four rentals ended.
Etude reads RunPod bills for closed UTC hours, so it still estimated part
of the final lease when cleanup finished at 15:30 UTC.

## Realign after concept review 2 (2026-12-03, headless)

Taken as recommended, for review: Q1a (settle an unreadable game, own bound),
Q2a (zero in SMALL, ~1% otherwise), Q3a (score existing Scene checkpoints
locally before renting). Q4: chose 4b (fix `HybridAnnouncement` registration
here with the rerun) over 4a (separate bug Task) because the rerun needs it
and the fix is a few lines; split it into its own PR if this branch will not
land soon, since v11 TLA runs on main stop on it.
**Permanent once shipped:** the `GameOutcome` literal name `"unreadable"` on a
published type. Q5 (pairing table) still needs a person.

## Sync with state triggers

Keep Scene's printed modes and main's state-trigger occurrence through
resolution. Both parents have the same setups and Commands for the five
Academy fixtures. Use main's fixture inputs and replay them with the merged
engine. Name the regenerated conformance receipts `scene-state-triggers`,
retain main's frozen evidence, and remove the superseded Scene receipts.
The standalone Rust conformance build exposed a feature gate left on `effects`
when Scene moved `decision_view`. The engine needs `effects` in all builds.

## R8 unreadable decisions and hybrid payment

The separate Scene allowance is a fraction of the full configured window
from the first settled game. SMALL stops on its first unreadable decision.
Scene MEDIUM lets one game in 100 be replaced. The next in that window stops
with its token key or projection site. The ledger owns the window across
restart. An unreadable receipt binds the frame after the last committed
action, so an opening failure has an empty prefix and still has a replay
target. Both the new all-Scene decision settings and the earlier v11-shaped
game receipts reopen.

The old debug engine reproduced the two missing hybrid keys in the seeded
Abandon Attachments game when lands floated both colors before casting. The
extra floating mana exposes a choice of how to pay the generic pip after
announcing the hybrid side. The debug regression now finishes the game and
checks that the v11 input reaches that choice. The registry fix is isolated
in `08fe66db3` for review.

The two-stream Scene fixture discarded one row at an injected word failure,
completed the original healthy game and the replacement, and took an Adam
step. It replayed the rejected frame and matched the error. The zero and
one-per-100 bounds both stopped at the expected receipt and reopened with the
same state. The next pass uses the retained checkpoints and paired deals
under `.runs/mtg-609-r7/`.

Focused verification also passed the pinned v11 pilot, Scene checkpoint
rebinding, mixed scalar/vector TLA pairing, Foundations offer coverage and
the public API check. The full Rust debug suite and Engine Budget remain in CI.

## R9 retained endpoint choices

Use the first eight of the original sixteen deals to bound local CPU work.
Reuse those deals in every comparison and keep all four crossings. Score
update 50 and 400 for each Scene seed, with the same v11 u50 checkpoint as
the fixed learned anchor. Require above 50% against its own u50 on both
seeds before recommending a renewed MEDIUM comparison. Keep the original
matched u50 result, which covers sixteen deals, in its own panel.

The first local pass settled 48 checkpoint matches and rejected 32 heuristic
matches before play. The frontier declaration lacked the native heuristic
version. The shared `trophy_heuristic` declaration binds `native-v4` and its
engine source bundle. Versioned seating names let Etude add the repaired
matches and reuse all 48 completed checkpoint matches. Both frontier
declaration tests passed. The local panel replayed all 320 games with zero
dropped actions. See the MEDIUM report for the comparison and receipts.

## R10 matched rerun freeze

Use fresh seeds 40903 and 40904. Preserve sixteen deals for head-to-head
and use the first eight for anchor games so they share the R9 panel.
Score the fixed anchors at every positive export and each run's own u50 at
u400. The old v11 u50 anchor's URI, digest and size match the R2 record.
The original unreadable-game setting keyed on model size. The new Scene
run declares its 1% allowance explicitly because the MEDIUM run uses w64.

The frozen source is `256cd61df1c6ab4571a8629df4fe3f392ad61fa8`. Three focused
declaration tests passed. Both families ran one CPU update at seed 40903 via
`etude train`. For the scoring smoke, present their local u1 exports as u50
in the in-memory schedule and keep the real fixed anchors. One deal each
against the matched arm, heuristic and retained v11 supplied 12 valid,
Command-replayed legs. Smoke receipts are in `.runs/mtg-609-r10/`.

The Etude check accepted four six-hour, USD 4.50 training declarations
and the launcher stored a USD 20 experiment limit at USD 0 committed.
RunPod's catalog, queried using Etude's Doppler credentials, offered an
L4 at USD 0.69/hour and reported availability. The remote one-shot quote
could not see the provider key. R7's scheduler queue is the proven path on
the same on-demand. The Colab `colab-l4-4x` dry run admitted all four
single-run L4 placements with pricing deferred until assignment. No
training rental was started in the freeze pass.

```sh
doppler run -p manabot -c prd -- uv run etude queue experiments/tla_frontier.py \
  --experiment mtg-609-scene-v11-medium-rerun \
  --revision 256cd61df1c6ab4571a8629df4fe3f392ad61fa8 \
  --rent mtg344-l4 --source r2://manabot/jobs
```

## R11 rerun source preparation

The first queue request, `dbf118147263`, stalled during source
preparation. I interrupted the client and confirmed the lease expired
before retrying. The four jobs share one repository and commit, so I
prepared one source position and
submitted the four original declarations through the Etude SDK. Etude
admitted `a8bc211f6c42` at the frozen revision under the same USD 20 limit.
Local scoring uses the frozen recipe with the scoped R2 listing and keeps
its Command replay receipts under `.runs/mtg-609-r11/output/arena/`.

During the launcher SSH outage, an isolated `ETUDE_HOME` let the evaluation
pass read R2 without a scheduler connection. The shared launcher still owns
the experiment ledger. I used Etude's RunPod client to end v11 seed 40903's
exact rental after its terminal store record, u400 checkpoint and training
diagnostics arrived, and confirmed the pod was absent. The evidence is in
`.runs/mtg-609-r11/provider-20261203T1818Z.txt`.

## R12 realign (2026-12-03, headless)

- Took review Q1a (readiness, land plays, effective types/keywords, token, spent exhaust; printed-frame columns later) and Q2a (GRU, matched depth/LR, then paired run).
- Took M5 (delete the nine constant Turn rulebook words); alternative: keep them.
- R12c reuses the R11 v11 u400 arm rather than retraining it (~USD 9 saved); alternative: retrain v11 beside Scene for same-window timing.
- Could not confirm deletion of Scene 40903 rental `mtg344-l4-0e2ac84c8169` (no network from this run); R12c checks it first.

## R12a model parity

The preceding pass documented R12 at `b3f4564d34908323c9006ec0a8658301d61ea3e3`.
At that revision collection and learner still drew separate card-identity
masks. At `92e9f4464` the same packed CPU fp32 rows agree in training mode
before and after an Adam step (absolute tolerance 2e-6). The test uses the
collection cache and differentiable learner path. One complete-game TLA
update also passed with the unreadable-game replacement and replay fixture.
The old-architecture receipt is rejected before the model settings are
parsed, with the checkpoint's source revision in the error.

Moved one narrow native change into this pass so card naming keeps public
text for Bear Cub and Runeclaw Bear even when their rule programs match.
Host expansion preserves the native span boundaries and stops cycles at the
generic reference marker. The printed and live text norms omit their bias
so a missing stream stays zero through training.

CPU fixture timings are median µs per row, one Torch thread, width 64,
four heads, two blocks, 20 measured 16-row batches after two warmups.
Each batch repeats the same four priority boards with Opt/Unsummon,
Sublime Epiphany, Disenchant/Brought Back and Forest.

| Encoder | Version | Collection prepare | Collection forward | Learner prepare | Learner forward/backward |
| --- | --- | ---: | ---: | ---: | ---: |
| GRU | Before | 152 | 373 | 177 | 2455 |
| GRU | R12a | 146 | 405 | 168 | 2528 |
| Transformer | Before | 133 | 399 | 140 | 1473 |
| Transformer | R12a | 124 | 414 | 130 | 1524 |

Fresh seed 609 on those four boards, each row ordered by the boards above.
The legal counts are 4, 3, 4, 2 in both families. Entropy and legal-logit
range are in nats. CUDA timing and BF16 rollout agreement are pending R12c.

| Family | Entropy | Logit range |
| --- | --- | --- |
| Scene GRU | 1.386294, 1.098612, 1.386294, 0.693147 | 0.002016, 0.000932, 0.002045, 0.001119 |
| TLA v11 SMALL | 1.386292, 1.098608, 1.386292, 0.693146 | 0.005502, 0.005951, 0.005894, 0.003064 |

The verification runner from the native naming commit `0eb1967bf` rebuilt
and installed the dev extension and passed 273 checks in 15.623 s. Directed
Scene, pinned pilot and package boundaries passed 83 in 19.36 s with one
MLX-only skip. Retarget and target shares passed six in 1.45 s. The
one-update GRU mode fixture finished in 0.73 s. The public API check, Ruff,
and formatting on the changed Rust files passed. Workspace Rust formatting
reported existing differences outside the changed files. The full Rust
and card checks selected for the native commit are left to CI.

## R12b board facts and CPU replay

The pass started at `019dd2e5fa996c0ce4829f57ff7d5649debbb586`.
Scene puts the full effective type and keyword sets into one tagged program
from the showing object's layered characteristics. That keeps keyword
membership in the existing vocabulary and makes losing a printed keyword
visible in the live set. Land allowance, readiness, token status and spent
exhaust are columns. The engine shares the same spent-exhaust calculation
with v11. The fixed Turn programs are gone.

Directed priorities compared an ordinary land play with Shared Roots putting
in a tapped land, fresh and ready Gray Ogres, a hasty earthbent Island, spent
and unspent Bitter Work even on the other player's priority, and a Sublime
Epiphany token with its original. The uninformed viewer's complete Scene
matched for manifested Forest and Youthful Knight. An R12a checkpoint now
reports its revision when refused for its prior column layout.

One TLA SMALL raw CPU update at seed 50902 exported SHA256
`b5a54b476c4c63dd18147ae0fcfd9adc0f02110003d8c17b3fdd8e6a03b5dbca`.
The scalar and mixed-vector paths replayed four crossed legs each (161, 98,
185, 444 decisions in each path), and the evaluation child replayed one leg
(537 decisions). Word-row rebinding reproduced scores exactly. The training
resume check refused a digest with changed printed content.

The verification runner rebuilt the dev extension and passed 2,426 selected
Rust checks and 297 Python checks in 173.658 s. The first run found a stale
`space` argument in two existing registered-code test doubles. Updating
them to the current evaluator signature restored the failure-and-replay test.
The concealed-manifest Rust test passed separately in 37.44 s including its
build. Directed Scene parity and training passed 34 in 5.53 s. Package
boundaries and the pinned v11 pilot passed 52 in 12.44 s with one MLX skip,
and the public API check passed.

CUDA agreement and timing remain for R12c. It still needs the R11 lease
deletion and settled spend before a new launch. MLX Scene and the full Rust
debug suite and Engine Budget remain deferred.

## R12c frozen comparison

Started at `4b61fc02c327f4f2e2db34be9794100ecfb63612`. The R12b checks and
nine replays are recorded above. R11 Scene seed 40903's u400 export arrived
and passed the R2 identity check. Its paired u400 score is still missing.
The shared launcher reports terminal success, ended rentals and zero
reservations for R11. RunPod independently showed all four pods absent.
Etude still flags the committed total as estimated. Its RunPod client
allows six hours after the last billed hour or rental end for settlement,
and the launcher refreshes bills at most hourly. No R12c rental was started.

Chose a 45% prediction for each seed and the previous 1.5× time threshold.
The new Scene seeds 50903 and 50904 pair in order with the retained controls
40903 and 40904. The smoke seed is 50901. The frozen revision is
`83be8c72f0b0a0ec1a80c6f2c383bf9c8598bc56`. The schedule uses 16 complete
deals per head-to-head and eight per anchor, for 320 crossed games in all.

CPU train-mode log-probability errors were zero before and after one Adam
step. Value errors were 1.19e-7 and 2.98e-7. A real one-update CPU run via
`etude train` wrote a raw Scene checkpoint (SHA-256
`43bf77bcf2e32762068cbfac86e483c571735bc49c0530739116801c953a446e`) that
reopened through the evaluator's verified input path, alongside the two
v11 u400 pins and the fixed v11 u50 pin. No comparison games were scored.
The verification runner for this pass passed 275 checks in 18.736 s with
one CUDA skip. The package boundaries and pinned v11 pilot passed 52 checks
in 13.02 s with one MLX skip. The public API check, Ruff, and the Etude
declaration check passed. CUDA BF16 parity and timing still need the L4.

The R12c launch was initially held for billing settlement. On 2026-12-03
Jack Heart directed the pass to proceed once all four R11 rentals were gone.
The approved calculation was USD 18.55 of the USD 50 Task cap, before the
approximately USD 0.07 for the small runs.
Record the R11 total in its report when `etude limits` shows it settled.
The shared launcher uses Etude 0.5.3. The recipe's training runtime
still uses the repository lock. RunPod quoted the same L4 at USD 0.69/hour.
Set the USD 12 ceiling and select only the smoke in the first submission:

```sh
etude limit set tla_scene_parity --max-usd 12
doppler run -p etude -c prd -- doppler run -p manabot -c prd -- \
  uv run --no-sync --with etude-sdk==0.5.3 etude queue experiments/tla_scene_parity.py \
  --job scene-smoke --rent mtg344-l4 --source r2://manabot/jobs \
  --revision 83be8c72f0b0a0ec1a80c6f2c383bf9c8598bc56
```

Check the smoke setup log for both CUDA parity measurements, the u10 raw
checkpoint and terminal outcome, and verify the rental ended. Submit
`--job scene-medium` only after that gate passes. Score the delivered
endpoints using `etude eval` on the local CPU. Confirm both rentals are gone
and record the launcher spend once.

### R12c L4 parity failure

Started at `ea3153f36b4703903a18dbb8874b189bd1a84885`. Etude admitted the smoke
as `4d59771be6cb` at the frozen revision. The R2 setup log for attempt
`cbb3313c8ff6` has both parity measurements. The BF16 assertion failed before
self-play on all 16 values. The FP32 CPU leg on the same machine passed.
RunPod returned no active pod named `etude-1944ad98d06e` after the failed
attempt. R11's second Scene seed still lacks a paired u400 score, and R12c
has no update-10 checkpoint or training timing. Etude still marked R11
spend estimated at this check.

Locally, a single float32 parameter changed under both Adam paths. Its
version advanced from 0 to 1 under ordinary Adam and stayed at 0 under
fused Adam. Forcing `Learner` to choose fused Adam in the existing CPU
parity fixture gave post-update max errors of 5.13e-6 for legal log-probs
and 0.02762 for values. Invalidating `ScenePolicy._bank_signature` with a
temporary optimizer post-step hook restored errors of zero and 2.98e-7.
The hook was only used to isolate the cache. The implementation should
review which existing scope can own the cache's lifetime across updates.

The verification runner scoped to `ea3153f36` passed 218 checks in 11.816 s.
The earlier public API, package boundary and pinned pilot checks stand.
The full Rust debug suite and Engine Budget remain with CI.

## R12d realign (2026-12-03, headless)

- Q1 (cache owner): took 1a — frozen collection / loaded-session lifetimes own
  encoded printings; one encoder for misses. 1b (invalidate at weight writers)
  passed over. For ship-review.
- Q2 (release of paired runs): took 2a — fused-CPU regression plus repaired
  ten-update L4 smoke (BF16 parity, timing, checkpoint replay) before the two
  u400 seeds. 2b (stop at failed smoke) passed over.

## Sync with the VOW training and exploit batch

The five Academy fixture inputs matched on both parents. Replayed main's
Commands and recorded `scene-vow-training-exploit` evidence for the combined
catalog, superseding the branch's `scene-state-triggers` receipts. The VOW
cards use the shared modes type. Sublime Epiphany keeps its printed spell and
ability bullets with the shared counter effect. Scene reads the engine's
eligible counter kinds and carries the captured base power and toughness of
pending token creations.

## Sync with VOW disturb and player Auras

The five Academy fixture setups and Commands agree across both parents.
Replay main's fixture inputs and record `scene-vow-training-disturb` evidence
for the combined catalog. Keep main's frozen receipts and retire the three
superseded `scene-vow-training-exploit` receipts. Use the engine's back-face
casting predicate for the Scene printing lookup and the same attachment
endpoint lookup for entry proposals and standing Auras.

## R12d verification

Pass started at `6f6cf913ff8ca4ff12cddd1ee240fc03aace3c93`.
The fused-Adam regression with the old model failed after the step
(3.00e-5 max legal log-probability error, 8.74e-3 value error).
The repaired model at `0ebc997d0` gave zero legal log-probability error and
2.38e-7 value error after one step at CPU float32. It reused encodings inside
each scope and encoded the warm printing again in the next.
Hopeful Initiate and Quilled Greatwurm exercised the synced counter-removal
projection, including an unrelated stun counter and the choice between kinds.

The local verifier ran from the pass start and passed 252 tests in 26.431 s
with one CUDA skip. Boundaries, pinned pilot, checkpoint reopen, mixed paired
training and replay, Academy serving, and experiment declaration passed 56
tests in 116.33 s with one MLX skip. Four stacking, binding and viewer-safety
checks passed in 10.20 s. Public API, Ruff and Etude declaration checks passed.
The full Rust debug suite and Engine Budget remain with CI.

Used Etude's resume of smoke seed 50901 under the same run address.
The first attempt used the available attempt slot without writing a checkpoint.
R12d allows one retry inside the existing cumulative rental-hour and spend
limits. The card-catalog change prevents loading archived R11 game receipts
under the synced engine. Verified each pinned v11 u400 by playing and replaying
a fresh crossed deal on the synced engine. Receipts are in
`.runs/mtg-609-r12d/controls`.

The direct scalar simulator now closes one printing table per Scene player,
even when two players share weights (`74dcac09c`). v11 still shares a catalog
for players using the same model. Three directed scalar scope tests passed in
46.17 s. The scalar simulator change sits outside the Etude training and
frontier evaluator, whose smoke and endpoint jobs use `0ebc997d0`.

The directed Rust VOW Trainee/Initiate and FDN Greatwurm cases both passed
(0.224 s test time after the local debug build).
The final implementation-scope receipt passed 263 Python tests in 70.874 s,
with one CUDA skip. The repaired L4 setup supplies that CUDA check.

After u10 replay and confirmed smoke cleanup, Etude admitted 50903 and
50904 at `0ebc997d0` on separate L4s `mtg344-l4-0301699b36bf` and
`mtg344-l4-afba19da0351`. No endpoint is scored until its checkpoint arrives.

Both u400 seeds finished and RunPod confirmed both rentals gone. The normal
`etude eval` call spent its startup walking the shared bucket and was
interrupted before it played any games. A scoped Etude evaluation read the
parity experiment prefix and ran the same frozen declaration. All 80 deals
and 320 games completed and replayed. Raw replay receipts and the readout
are in `.runs/mtg-609-r12d/output` and
`.runs/mtg-609-r12d/final-readout.json`. The score and timing claims are
in the parity report at `33a21a0f1`.

## R13 ML review dispositions (realign, 2026-12-03, headless)

- Q1a taken: batch actor, critic and kind projections once per execution chunk; measure on identical retained rows. 1b (keep per-game calls) passed over. For review.
- Q2a taken: score the last Scene checkpoint inside each matched v11 u400 active-time budget (u150/50903, u200/50904) locally, exploratory, separate from the frozen prediction. For review.
- Attachment-to-player sync (`613950d14`) scheduled in R14 with a Radiant Restraints Scene test.

## R14 implementation evidence

- Pass base `191913c5b` already contained the sync to main `6e4efc10a`.
  Both attachment projection paths use the same permanent-or-player lookup.
  The directed Rust test drove the ordinary Aura, the Radiant Restraints
  player choice, the resolved edge and its removal. The native isolated
  failure recovery test also passed.
- `92d870649` packs the selected games for the projections and readouts.
  The scoped `verify_plan.py run --base 191913c5b` rebuilt the dev engine
  and passed 223 checks in 883.664 s. The public API check passed.
  Package boundaries passed 51 checks in 201.40 s with one skip. Focused
  Scene and recovery checks passed 11 in 49.59 s with the CUDA leg skipped.
- CPU fused-Adam collection and learner forwards agreed before and after the
  update with zero legal log-probability error and `5.96e-8` maximum value
  error. A separate two-stream TLA update took 105 optimizer steps and
  replayed both completed games. The reopened raw policy
  `bcf4508eb920d284c3eda1b8b563117b9a98e93cc047cb981424fa34e59c12a5`
  scored identically and the learner milestone was
  `069fe0f108dec82fd69449def69db26675ce52ec560b53b06d7b8d14ccb02342`.
- Used interleaved CPU timings on the shared host. The report records the
  per-phase timings and retained-checkpoint comparisons. The benchmark and
  replay receipts are under `.runs/mtg-609-r14/`. Full Rust debug checks
  and Engine Budget remain with CI.

## R14 ML review choices (2026-12-03, headless)

- Q1a taken: mixed Scene/v11 matches auto-select a common Torch target (MPS, else CPU) when MLX is available; explicit MLX + Scene raises. Alternative 1b: require an explicit override.
- Q2a taken: Scene recipes refuse `checkpoint_learner=True` at admission. Alternative 2b: support warm Scene forks (separate outcome).

## R15 implementation evidence

- Pass base `335cb5d9a` includes R14's sync, batched heads and fixed-time
  readout. All 128 fixed-time games passed replay. CUDA timing of the batched
  heads remains deferred.
- Standing waves group by selected device so a v11-only match can keep MLX
  alongside a mixed match on Torch. Device selection reads each needed
  checkpoint header once per wave. The mixed fixture reported MLX available,
  played four scalar and four batched games on CPU, matched scores and
  replayed all eight. Its standing result recorded Torch/CPU. An explicit
  MLX request failed at both entry points. A separate smoke used the real
  retained u150 Scene and u400 v11 checkpoints, with MLX availability
  simulated, and both produced legal choices on actual MPS.
- The sync made learner milestones the v11 default. R15 defaults
  `checkpoint_learner` by family so an omitted Scene setting still trains.
  A two-update CPU fixture resumed the rolling learner after update one and
  published raw and EMA checkpoints at both updates. An explicit Scene
  learner milestone request failed at settings admission. The v11 resume
  test published its default learner milestone.
- Changing `manabot/scene/input.py` changed the standing scorer identity.
  The frozen environment and training-only Scene collection source checks
  passed. The verifier exposed v11 tests that still used the old checkpoint
  input accessor and a batching helper that reconstructed the generic
  `Prepared` handle. R15 uses the v11 input and concrete batch again.
- `verify_plan.py run --base 335cb5d9a03ccc9e84a6b9f3b4cbfc84377168bd`
  passed 292 checks with three skips in 442.411 s, including CPU train-mode
  collection and learner parity. Package boundaries, the frozen environment
  test and the batched-head parity check passed 53 checks with one skip in
  50.70 s. The warm milestone and precision capture tests passed in 18.75 s.
  The public API check passed.

## R15 review choices (realign, 2026-12-03, headless)

- Q1 (shared device rule for automatic batch callers): 1a taken — move the
  family-aware per-match grouping into `play_deals`' automatic path and use the
  match-selected cache for automatic scalar registration and play.
  Alternative 1b (callers must pass a compatible cache) passed over because
  every recipe would repeat the trophy wrapper. Marked for ship-review.

## R16 implementation evidence

The pass started at `c3b05d547e1d8c64b4b999afbb4628bb87bffbcc` and is in
`22dd305b4`. Every resolved pairing counts in the combined `BatchReport`,
including a match that fails device selection. Spec failures follow the
existing resolver convention. The report sums the sequential vector groups'
timings, preserves their forward row counts in order and takes the process
peak RSS. The worker keeps one device cache resident and can release it when
the next group uses another device.

Reopened and verified the digests of retained Scene seed 50903 u150 and v11
seeds 40903 and 40904 u400. With the locked MLX 0.32.4 build available on the
Mac, one automatic wave ran four mixed legs on Torch/MPS and four v11-only
legs on MLX. Both results recorded their backend and device. All eight
Command replays passed in a 48.84 s batch. Frontier scalar play on the mixed
pair passed four Command replays in 33.54 s. The same cache held both scoring
weights after candidate and opponent registration.

The focused test trained a Scene checkpoint for one CPU update, reopened it,
matched scalar and vector traces, and rejected explicit MLX in automatic
batch, paired scalar and benchmark scalar play. The test also played a v11
deal on MLX while isolating a missing checkpoint in the same wave. It passed
in 121.56 s with real MLX. The public API check passed in 2.954 s. Package
boundaries and the two throughput report checks passed 53 tests with one skip
in 79.92 s. Ruff and diff checks passed.

`uv run --no-sync python scripts/verify_plan.py run --base c3b05d547e1d8c64b4b999afbb4628bb87bffbcc`
rebuilt the dev extension and passed all 267 selected tests in 498.836 s
with the locked MLX build available. Full CI suites remain with CI. No
rental was launched.

## R16 review Q1 (2026-12-03, headless)

Q1: after syncing main, is main's champion vocabulary fixture plus the pinned
pilot and mixed-checkpoint replay sufficient evidence for H1? Taken: yes (the
review's recommendation). Alternative: a fresh champion logits check against a
recorded receipt; passed over because main's fixture already pins the
champion's key list and no Scene code reads v11 vocabulary.

## R17 verification

R17 began at `5651d6a4e3570832d3c7c0c836b4b072cf3f2c39`, which already
contained main's MTG-681 commit `1da9cd3ef`. Running `lf sync main --manual`
confirmed the integration and left the checkout at that commit. The ledger's
only additional entries relative to main are the three Scene retirements
`Scene::PlayerFact::KnownHand`, `Scene::PlayerFact::KnownLibrary` and
`Rule::CleanupDiscard`. Verification used the shared binder from main.

| Check | Result | Wall time |
| --- | --- | ---: |
| Maturin dev extension build and install | Passed | 160.00 s |
| `tests/model/test_checkpoint_binding.py` | 20 passed, including the u800 champion vocabulary fixture | 20.18 s |
| `cargo test --locked -p managym-engine --lib cards::token_renames::tests` | All five debug tests passed | 80.09 s |
| Pinned pilot, mixed Scene/v11 TLA play and package boundaries | 54 passed | 131.44 s |
| `uv run --no-sync python scripts/public_api.py check` | Matched the public API snapshot | 2.25 s |

The mixed fixture lives at
`tests/eval/test_vector_eval.py::test_scene_and_v11_share_paired_tla_games`.
It trained and reopened a Scene checkpoint, replayed four scalar and four
vector mixed legs and one child game, and routed its v11-only deal to the
locked MLX 0.32.4 build. The R16 retained-run results are recorded above.

`uv run --no-sync python scripts/verify_plan.py run --base 5651d6a4e3570832d3c7c0c836b4b072cf3f2c39`
selected zero checks because the sync made no source diff from the pass start.
The checks above ran directly on the rebuilt checkout. Rental spend was USD 0.

## R18 shared unseen counts (realign, 2026-12-03)

Review `31eaa5ed2` Q1: should both families read the disclosed pool from one
native calculation? Taken as recommended (headless): yes, a per-owner count on
`VisibleObjects`, keeping both encodings and the sampler's object identities.
Alternative (Scene builds a v11 observation) passed over for per-decision cost
and family coupling. Reversible; flagged for ship-review.

## R18 verification

The pass started at `3616028fc7f0754a0988ac2771f2111d6b89743e`. R17's
compatibility results are recorded above. The directed R18 probe reproduced
per-printing agreement and Scene pool ordering at the four review positions.

| Position | Copies in both inputs |
| --- | ---: |
| Gather the White Lotus, before and after the first scry choice | 112 |
| Bushwhack, during the search and after the shuffle | 0 / 94 |
| Manifest Dread, opponent viewing the face-down permanent | 55 |
| Secret of Bloodbending, controlled player's main phase with open decklists | 29, including 26 Islands |

The controlled hand's eight remembered Islands were discounted once. With
closed decklists, Bloodbending had no disclosed opposing count map and no
Scene pool rows. In the Bushwhack search, the entitled viewer's count map was
present and empty.

A live Telepathy cast contradicts the assumption that the two tallies are
interchangeable. Reproduce with
`priority_root(("Telepathy",), ("Island",))` from
`manabot.verify.text_observation`, then `choose(env, "(Telepathy)")` and
`resolve(env)`. Read the opponent's `unseen_counts` and the Scene pool nodes
with `viewer_owns == 0`. Before the cast both report 20 Islands and 20
Telepathies. After resolution, the seven visible hand cards (five Islands,
two Telepathies) are still in the v11 counts. Scene gives 15 Islands and 18
Telepathies. The native v11 `decklists` rows carry the same 40-copy total.

`Game::refresh_visible_cards` in `managym/src/flow/knowledge.rs` remembers
decklist evidence under Telepathy while leaving `known_hand` empty.
`unseen_objects` in `managym/src/flow/selection_sampling.rs` retains the
entire opposing hand for the sampler. `Observation::unseen_counts` in
`managym/src/agent/observation.rs` subtracts remembered minima from those
objects. Scene's `zone_cards` in `managym/src/scene/objects.rs` also removes
exactly visible hand cards, discounting the overlap with remembered minima.
Using either tally in both readers would change one family's inputs. The
implementation stopped at this counterexample for review and realignment.

| Check | Result | Wall time |
| --- | --- | ---: |
| Four directed parity probes and the closed-decklist case | Passed | 2.61 s |
| Telepathy probe including packed v11 rows | Reproduced the divergence | 1.73 s |
| Debug Rust concealed-manifest Scene equality | Passed | 0.19 s |
| Debug Rust ordered-library hidden-world sampling | Passed | 0.63 s |
| Pinned pilot, package boundaries and Telepathy capture/replay | 54 passed | 30.28 s |
| Public API snapshot | Passed | 2.35 s |
| Diff verifier from the pass start | Selected zero checks for the notes diff | 0.31 s |

The probes used the extension rebuilt in R17. Rental spend was USD 0.

## R18 review disposition (realign, 2026-12-03)

Review `6dd033cf3` recommended choice A: keep the v11 `unseen_counts` meaning,
which is 40 after Telepathy, and Scene's unlocated pool, which is 33, then test
both. The headless run took A. B is a versioned change to the published count
and needs a compatibility decision for saved policies. Flagged for ship-review.

## R19 verification

Pass base `f65cd7dfcab3be7981302933120cfb16c43e029f`. R18's cross-reader result
was a local probe. R19 commits it as a regression in `0e174f492`, using the
seed-23 priority fixture and casting Telepathy through the legal offers. In one
game the test reads Scene's exact hand and pool nodes and projects the opponent's
packed v11 `decklists` rows. Both counts start at Island/Telepathy 20/20.
After resolution the opposing hand is five Islands and two Telepathies, v11
still gives 20/20, and Scene gives 15/18. The two reader implementations were
untouched.

| Check | Result | Wall time |
| --- | --- | ---: |
| Diff verifier from the pass base, including the dev extension and Scene multiplicity tests | 5 passed | 10.00 s |
| Gather scry, Bushwhack search, Bloodbending authority and delegated search, Manifest Dread, Telepathy capture/replay, pinned pilot and package boundaries | 63 passed | 45.90 s |
| Debug Rust concealed-manifest Scene equality | 1 passed | 0.82 s |
| Public API snapshot | Passed | 2.40 s |

Take the count contracts to ship-review. The Academy deck tracker label, CUDA
throughput and equal-time training stay under Deferred findings in the plan.

## Compress verification

Kept the packed row layout and learned word order as the compatibility boundary.
A Scene offer carries its text and one optional endpoint until projection assigns
its native slot. Priority pass loops back to its holder. A choice among several
cards can point to a pile node. The scalar, collection and Academy readers use
the same existing decision settings and Torch checkpoint admission.

On the rebuilt debug extension, Adaptive Automaton offered 61 creature types.
All 61 literal references and learned edge bindings differed. Detective and
Custodes had identical float32 scores on the seeded policy. The entry-choice
test now checks that all candidate vectors reaching the actor differ, scores
are finite, and the actor distinguishes choices when several are offered.
The directed tests still step each selected native offer.

Four native Scene tests passed. The first Python run passed 143 of 144 cases,
including mixed Scene/v11 replay, Telepathy and rolling resume. After correcting
the score assertion, all three entry-choice scenarios passed. The eight Academy
checks and three import-boundary and slot-scatter checks passed. The public
API snapshot matched.


## MTG-697 kickoff probes and assumptions (2026-12-03)

### Local probe evidence (`50dd3c8fa9`, M4 Max CPU, Torch 2.15.0)
- **Catalog & rollout dimensions** (`tla_frontier` 134-deck open-decklist corpus, `streams=4, 599 rows`, 16-row chunks):
  - Vocabulary: `4,128` words, `1,727` printed definitions, `2,982` unique printed programs (`p50=46`, `p95=149`, `max=1,155`, `921` programs `> 64` tokens).
  - Per decision: `nodes mean=63.5 (p50=63, p95=86)`, `edges mean=8.0 (E/N=0.13)`, `offers mean=2.9`.
  - Per 16-row chunk: `unique_cards mean=46.1`, `card_gru_steps p50=622, max=622`, `rt_gru_steps p50=68, max=624`.
  - Zero-index repeat rates: `edge_label==0: 88.2%`, `edge_literal==0: 70.4%`, `edge_span==0: 60.4%`, `printed_text==0: 6.2%`.
- **Host preparation (`prepare_rows`, M4 Max):** `0.173 ms/row` inference, `0.269 ms/row` learner (`bind_rows=0.177`, `prepare_card_batch=0.105`, `pack_nodes=0.008`). `cProfile` over 1,280 rows recorded 2.3M Python calls (`prepare_nodes`: 63% including 4,590 per-scene `read_numeric` calls; `prepare_card_batch`: 28% including `prepare.py:pack()` looping 622 steps in Python). Note `damped_policy.py:350-360` times `admitted.rows` inside `track("Forward and loss")`, so RunPod EPYC's ~5.1× slower single-thread CPU accounts for ~1.35 ms/row of Scene's reported `1.71 ms/row` learner forward.
- **Batch amortization (`16` vs `64` rows, M4 Max CPU):** `unique_cards` stays `37 → 37`; `card_gru` drops `0.422 → 0.104 ms/row` (4.06×), total learner fwd+bwd drops `3.71 → 1.34 ms/row` (2.77×), inference fwd drops `0.879 → 0.365 ms/row` (2.41×).
- **Killed optimization:** Hoisting `self.source`/`self.target` to `[N, D]` in `SceneBlock` would compute `63.5` rows instead of `8.0` (`E/N=0.13`), increasing matmul FLOPs ~8×. Dropped.
- **`torch._dynamo.explain`:** `encode_program_tokens` breaks at `packed_gru` (`nn.GRU`); `encode_batch + readout` has zero non-SDPA graph breaks, but `SceneBlock.forward` passing `lengths: tuple[int, ...]` would trigger per-batch tuple guards under `torch.compile(dynamic=True)` unless replaced with `num_games: int` and a bucketed `max_nodes: int` upper bound.

### Reversible choices made for `ml-review`
1. **Rust `_ScenePreparer` with contiguous dtype slabs** (`managym/src/scene/prepare.rs`) over pure Python/NumPy optimization in `manabot/scene/input.py`, keeping column layout dynamic so MTG-698 merges cleanly.
2. **Leave shared `damped_policy.py` untouched** (no learner-side prefetcher change) unless Pass 2 L4 profiling shows host prep remains >5% of active update time, avoiding a shared-training CUDA+MLX obligation.
3. **Fresh paired L4 equal-time comparison** (2 Scene + 2 v11 seeds, `checkpoint_every=25`, 134-deck TLA frontier corpus, 64 held-out TLA deals via `tla_trophy_deals` = 256 crossed games/pair) over reusing R11 v11 controls (50-update spacing, cross-host variance). Defaulting matched batching to `streams=16, rows=16` for 1:1 MTG-609 continuity unless Pass 1+3 shows a wider matched setting (`streams=64, mb=64`) is decisively better for both families.
4. **Budget ceiling:** `≤ USD 18` total across Passes 1–4 (inside the USD 25 autonomous limit).

## MTG-697 realign after concept review `7ab41bf4e` (2026-12-03)

Headless run took the review's recommended answers (reversible until scoring): (1) 64 deck-disjoint held-out pairs (indices 0..73 minus 5, 6, 8, 15, 26, 27, 30, 35, 38, 49) for every panel; (2) 16-stream recipe is the only strength arm, wider settings are throughput probes; (3) equal time anchored on v11 u200/u400, one-sided 5% window, dense raw milestones. Surfaced in plan "Open questions for review".
