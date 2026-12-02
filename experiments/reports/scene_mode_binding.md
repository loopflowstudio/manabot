# Learning which creature a mode targets

Does naming the top stack item at priority let the Scene policy identify a printed mode’s target on fresh creature printings across five seeds? For seeds 609, 611, 612, 613 and 614, we predict above 95% held-out accuracy on both decisions for each spell, and 50% in each cell when only the arrow instructions are blanked. Any intact cell at or below 95% or blanked cell away from 50% refutes the prediction. Each seed gets 600 AdamW updates on one local CPU thread, with USD 0 rental spend.

Keep the original eight training creatures and evaluate all ten pairs of Erudite Wizard, Goblin Boarders, Icewind Elemental, Vampire Nighthawk and Elvish Regrower. Each creature can attack, tap and receive either mode. Train a fresh actor for each seed and report its training, held-out and blanked held-out decisions separately. Use the same held-out row and offer permutations for all five actors.

## Original single-seed probe

Can the scalar Scene policy learn a printed mode’s target on unseen creature printings? On balanced legal swaps for Azula Always Lies and Sublime Epiphany, we predict over 95% correct for each spell on each of two supervised decisions, and 50% when only the arrow instructions are blanked at evaluation. Any cell at or below 95%, or a blanked result above chance on the matched pairs, refutes the prediction for this run. The cap is 600 optimizer steps on one local CPU thread with zero rental spend.

One of two creatures attacks. After both printed modes have targets, the priority label is Counterspell if the first chosen mode targets the tapped attacker, otherwise pass. In a branch that casts Unsummon, the target label is the first mode’s recipient. These labels test identification of the binding. Both creatures take each role on each board. Training and evaluation use disjoint creature printings, and both shuffle object rows and offers. Score the native action selected from the full legal list. Use one initialization (609), one shared actor, frontier-small width 64 and four heads with Scene’s existing single attention block. Read the held-out split only at the end.

## Held-out decisions

| Spell | Decision | Full Scene | Arrow instructions blanked |
| --- | --- | ---: | ---: |
| Azula Always Lies | Unsummon target | 40/40 | 20/40 |
| Azula Always Lies | Counterspell or pass | 20/40 | 20/40 |
| Sublime Epiphany | Unsummon target | 40/40 | 20/40 |
| Sublime Epiphany | Counterspell or pass | 20/40 | 20/40 |

The actor learned to identify the first mode’s recipient on every held-out board. At priority its accuracy equaled the blanked control for both spells. The run missed the >95% criterion on that decision. The earlier fixed-weight test showed that a swap changes the spell’s row before attention. This measurement leaves open whether training learned the tapped-creature binding in that row and whether the priority scorer could read it.

The eight training creatures gave 28 board pairs. Five unseen creatures gave ten held-out pairs. Each pair contributed four decisions to each cell as both creatures took turns attacking and receiving the first mode. For example, when Epiphany would bounce the attacker and copy the other creature, the labels were Counterspell and the attacker. Switching only the two recipients changed the labels to pass and the other creature. Unsummon itself remained legal at priority and counted as an error there. With the arrow instructions blanked, the balanced opposite labels give 50% accuracy to any fixed prediction of one of the two labeled actions.

Run `uv run python -m experiments.scene_mode_binding` at `170b26ada` to reproduce. AdamW used a learning rate of 0.002 for 600 updates, each with the four examples from one attacker and spell across both bindings and decisions. The run used one local CPU thread and incurred USD 0 of rental charges.
