# Learning which creature a mode targets

Does naming the top stack item at priority let the Scene policy identify a printed mode’s target on fresh creature printings across five seeds? For seeds 609, 611, 612, 613 and 614, we predict above 95% held-out accuracy on both decisions for each spell, and 50% in each cell when only the arrow instructions are blanked. Any intact cell at or below 95% or blanked cell away from 50% refutes the prediction. Each seed gets 600 AdamW updates on one local CPU thread, with USD 0 rental spend.

Keep the original eight training creatures and evaluate all ten pairs of Erudite Wizard, Goblin Boarders, Icewind Elemental, Vampire Nighthawk and Elvish Regrower. Each creature can attack, tap and receive either mode. Train a fresh actor for each seed and report its training, held-out and blanked held-out decisions separately. Use the same held-out row and offer permutations for all five actors.

## Contextual encoder comparison

At width 160, does pooling a target's instruction inside the whole spell let the actor learn both decisions reliably? We predict the two-layer program transformer, eight trunk blocks and 0.5 card identity dropout will exceed 95% on each spell and decision for all three seeds. Any intact held-out cell at or below 38/40 refutes this prediction. Blanking only the instruction should give 20/40 on each held-out cell. We will report training accuracy and median evaluation forward time as well.

Compare depth 3, 6 or 12, contextual GRU, separate-span GRU and zero identity dropout against that baseline. Keep the historical eight training and five held-out creatures, four decisions per update, 600 AdamW updates at 0.002, training seeds 609, 612 and 614 and permutation seed 610 for the holdout. Select a variant only if it clears every held-out cell with chance controls and the baseline misses at least one. Among qualifying variants prefer the highest worst-cell accuracy, then the faster median forward. Otherwise keep the baseline. These printings have been scored before. This comparison measures learning the supervised labels on these boards.

Measure local fixture RSS, then one depth-12 run before allocating the remaining work. Local rental cost is USD 0. The entire Task has a USD 50 rental ceiling.

## Five-seed results

Only seeds 609 and 611 cleared the threshold in all four cells. Every seed identified the Unsummon target on all 40 held-out decisions for each spell. At priority, seeds 612 and 613 fit every training choice for both spells but missed on new creatures. Seed 614 also had a training failure. Its Azula priority accuracy was 50% on both splits.

Each entry counts correct native actions in the order **training / held-out / blanked held-out**. The corresponding totals are **112 / 40 / 40**. Priority asks whether to counter or pass. Target asks which creature received the first chosen mode.

| Seed | Azula priority | Azula target | Epiphany priority | Epiphany target |
| ---: | ---: | ---: | ---: | ---: |
| 609 | 112 / 39 / 20 | 112 / 40 / 20 | 112 / 40 / 20 | 112 / 40 / 20 |
| 611 | 112 / 40 / 20 | 112 / 40 / 20 | 112 / 40 / 20 | 112 / 40 / 20 |
| 612 | 112 / 37 / 20 | 112 / 40 / 20 | 112 / 29 / 20 | 112 / 40 / 20 |
| 613 | 112 / 36 / 20 | 112 / 40 / 20 | 112 / 36 / 20 | 112 / 40 / 20 |
| 614 | 56 / 20 / 20 | 112 / 40 / 20 | 103 / 40 / 20 | 112 / 40 / 20 |

The original seed 609 scored 20/40 on each spell at priority. A subsequent four-seed diagnostic reused those held-out printings and found that naming the top stack item let 609 fit its training boards. Here, 609 again fit training and transferred to fresh printings. The five-seed result leaves two distinct problems for priority choices. A model that fits the eight training creatures can still miss on new ones, and the top-item join does not guarantee a fit within 600 updates.

The prediction was committed in `0229fe3ba`. Run `uv run python -m experiments.scene_mode_binding` at `f1161ecb0` to reproduce the five-seed probe. Each seed controls initialization, training permutations and minibatch order. Held-out permutations use seed 610 throughout. All 3,000 updates ran locally on one CPU thread for USD 0 in rental charges.

## Original single-seed probe

Can the scalar Scene policy learn a printed mode’s target on unseen creature printings? On balanced legal swaps for Azula Always Lies and Sublime Epiphany, we predict over 95% correct for each spell on each of two supervised decisions, and 50% when only the arrow instructions are blanked at evaluation. Any cell at or below 95%, or a blanked result above chance on the matched pairs, refutes the prediction for this run. The cap is 600 optimizer steps on one local CPU thread with zero rental spend.

One of two creatures attacks. After both printed modes have targets, the priority label is Counterspell if the first chosen mode targets the tapped attacker, otherwise pass. In a branch that casts Unsummon, the target label is the first mode’s recipient. These labels test identification of the binding. Both creatures take each role on each board. Training and evaluation use disjoint creature printings, and both shuffle object rows and offers. Score the native action selected from the full legal list. Use one initialization (609), one shared actor, frontier-small width 64 and four heads with Scene’s existing single attention block. Read the held-out split only at the end.

### Held-out decisions

| Spell | Decision | Full Scene | Arrow instructions blanked |
| --- | --- | ---: | ---: |
| Azula Always Lies | Unsummon target | 40/40 | 20/40 |
| Azula Always Lies | Counterspell or pass | 20/40 | 20/40 |
| Sublime Epiphany | Unsummon target | 40/40 | 20/40 |
| Sublime Epiphany | Counterspell or pass | 20/40 | 20/40 |

The actor learned to identify the first mode’s recipient on every held-out board. At priority its accuracy equaled the blanked control for both spells. The run missed the >95% criterion on that decision. The earlier fixed-weight test showed that a swap changes the spell’s row before attention. This measurement leaves open whether training learned the tapped-creature binding in that row and whether the priority scorer could read it.

The eight training creatures gave 28 board pairs. Five unseen creatures gave ten held-out pairs. Each pair contributed four decisions to each cell as both creatures took turns attacking and receiving the first mode. For example, when Epiphany would bounce the attacker and copy the other creature, the labels were Counterspell and the attacker. Switching only the two recipients changed the labels to pass and the other creature. Unsummon itself remained legal at priority and counted as an error there. With the arrow instructions blanked, the balanced opposite labels give 50% accuracy to any fixed prediction of one of the two labeled actions.

Run `uv run python -m experiments.scene_mode_binding` at `170b26ada` to reproduce. AdamW used a learning rate of 0.002 for 600 updates, each with the four examples from one attacker and spell across both bindings and decisions. The run used one local CPU thread and incurred USD 0 of rental charges.
