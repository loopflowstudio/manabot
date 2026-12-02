# Learning which creature a mode targets

## Contextual encoder comparison

At width 160, does pooling a target's instruction inside the whole spell let the actor learn both decisions reliably? We predict the two-layer program transformer, eight trunk blocks and 0.5 card identity dropout will exceed 95% on each spell and decision for all three seeds. Any intact held-out cell at or below 38/40 refutes this prediction. Blanking only the instruction should give 20/40 on each held-out cell. We will report training accuracy and median evaluation forward time as well.

Compare depth 3, 6 or 12, contextual GRU, separate-span GRU and zero identity dropout against that baseline. Keep the historical eight training and five held-out creatures, four decisions per update, 600 AdamW updates at 0.002, training seeds 609, 612 and 614 and permutation seed 610 for the holdout. Select a variant only if it clears every held-out cell with chance controls and the baseline misses at least one. Among qualifying variants prefer the highest worst-cell accuracy, then the faster median forward. Otherwise keep the baseline. These printings have been scored before. This comparison measures learning the supervised labels on these boards.

Measure local fixture RSS, then one depth-12 run before allocating the remaining work. Local rental cost is USD 0. The entire Task has a USD 50 rental ceiling.

### Results

**None of the seven arms exceeded 95% in every held-out cell on all three seeds.** The baseline stayed at chance on both priority decisions, including its training boards. The contextual GRU was the only arm to clear all four held-out cells on a single seed. On seed 612 it scored 40/40 in every cell, including both counter/pass decisions. On seeds 609 and 614 it scored 20/40 for both priority decisions. The separate-span GRU learned both target decisions on all three seeds and stayed at chance on priority. Removing identity dropout also left both priority decisions at chance on every seed. The baseline remains the Scene default under the frozen rule. Reliable learning of the binding remains open.

Each accuracy cell gives **training correct (out of 112) / held-out correct (out of 40)**. Blanking only the arrow instruction produced exactly **56/112 training and 20/40 held out in all 84 cells**. Forward time is the median of 30 scalar Epiphany priority forwards after five warmups. Each run used one CPU thread. Three seeds shared the machine after the pilot, so timing comparisons include contention.

| Arm | Seed | Azula priority | Azula target | Epiphany priority | Epiphany target | Forward (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 609 | 56 / 20 | 112 / 39 | 56 / 20 | 112 / 39 | 16.8 |
| baseline | 612 | 56 / 20 | 56 / 20 | 56 / 20 | 56 / 20 | 23.1 |
| baseline | 614 | 56 / 20 | 112 / 36 | 56 / 20 | 112 / 36 | 22.2 |
| depth-3 | 609 | 56 / 20 | 112 / 40 | 56 / 20 | 112 / 40 | 13.8 |
| depth-3 | 612 | 56 / 20 | 112 / 40 | 56 / 20 | 112 / 40 | 15.5 |
| depth-3 | 614 | 56 / 20 | 112 / 32 | 56 / 20 | 112 / 32 | 13.7 |
| depth-6 | 609 | 56 / 20 | 112 / 40 | 105 / 32 | 112 / 40 | 17.7 |
| depth-6 | 612 | 56 / 20 | 56 / 19 | 56 / 20 | 61 / 23 | 15.2 |
| depth-6 | 614 | 56 / 20 | 112 / 40 | 56 / 20 | 112 / 40 | 16.4 |
| depth-12 | 609 | 56 / 20 | 56 / 20 | 56 / 20 | 56 / 20 | 37.2 |
| depth-12 | 612 | 56 / 20 | 112 / 40 | 56 / 20 | 112 / 40 | 16.5 |
| depth-12 | 614 | 66 / 22 | 112 / 40 | 56 / 20 | 112 / 40 | 17.6 |
| gru | 609 | 56 / 20 | 112 / 40 | 56 / 20 | 112 / 40 | 9.3 |
| gru | 612 | 112 / 40 | 112 / 40 | 111 / 40 | 112 / 40 | 65.9 |
| gru | 614 | 56 / 20 | 112 / 40 | 63 / 20 | 112 / 40 | 16.4 |
| separate-gru | 609 | 56 / 20 | 112 / 40 | 56 / 20 | 112 / 40 | 46.4 |
| separate-gru | 612 | 56 / 20 | 112 / 40 | 56 / 20 | 112 / 40 | 27.6 |
| separate-gru | 614 | 56 / 20 | 112 / 40 | 56 / 20 | 112 / 40 | 11.4 |
| no-dropout | 609 | 56 / 20 | 112 / 38 | 56 / 20 | 112 / 39 | 20.7 |
| no-dropout | 612 | 56 / 20 | 112 / 40 | 56 / 20 | 112 / 40 | 62.1 |
| no-dropout | 614 | 56 / 20 | 59 / 20 | 56 / 20 | 62 / 21 | 66.7 |

Run `uv run python -m experiments.scene_mode_binding` to reproduce the 21 runs. All 12,600 optimizer updates completed locally for USD 0 in rental charges.

### Compute and implementation

The prediction and default selection rule are frozen in `5d53ce58c`. The model and probe are at `3ee39f2e5`. Each four-decision update encodes every distinct printed or runtime program once. The transformer uses four heads, sinusoidal token positions and mean pooling over the whole program or the target's half-open instruction span. Programs of one or two words use a sum. Both GRUs use the same pooling rule. Card identity dropout removes complete lookups during training. All arms use the same eight-head, pre-normalized board transformer at width 160 apart from the specified depth change.

The depth-12 one-update Epiphany fixture peaked at 482 MiB RSS. The full depth-12 seed 609 took 88.3 s and peaked at 587 MiB, including native board construction, training and scoring. Extrapolating that wall time to 21 runs gave 31 minutes. All measurements below use FP32 on the local M4 Max.

Before launching the other seeds, we checked two batch optimizations at width 384 with six heads and eight board layers. Eight live Epiphany priority decisions each had 22 rows and adjacent pairs of the eight training creatures, wrapping the last pair to the first. The shared table contained 862 distinct token positions. The table gives medians of five calls after two warmups on one Torch CPU thread, with identity dropout off and gradients on. The backward pass used the mean of each board's mean legal logit plus its value.

| Execution for eight boards | Prepare (ms) | Forward and backward (ms) |
| --- | ---: | ---: |
| Independent program and board encodings | 58.2 | 1,774.6 |
| Shared program table, individual board encodings | 4.8 | 793.2 |
| Shared program table, batched board attention | 4.8 | 370.9 |

The combined path reduced forward/backward time by 4.8× on these boards. The scalar and batched objectives agreed within 5e−8. Focused tests compare individual logits, values and token-embedding gradients for both contextual encoders. CUDA whole-update timing on TLA is still outstanding.

### Priority accuracy against the earlier probe

Each entry counts correct held-out choices for Azula / Epiphany out of 40 each. The three historical runs used the same holdout and permutation seed. Width, depth, printed text, pooling and identity dropout all changed between the historical actor and the new baseline.

| Seed | Historical actor at `f1161ecb0` | Contextual transformer baseline |
| ---: | ---: | ---: |
| 609 | 39 / 40 | 20 / 20 |
| 612 | 37 / 29 | 20 / 20 |
| 614 | 20 / 40 | 20 / 20 |

The new baseline also scored 56/112 on every training priority cell. On both held-out target decisions it scored 39/40, 20/40 and 36/40 for seeds 609, 612 and 614 respectively. All blanked held-out baseline cells scored 20/40.

## Five-seed results

Does naming the top stack item at priority let the Scene policy identify a printed mode’s target on fresh creature printings across five seeds? For seeds 609, 611, 612, 613 and 614, we predict above 95% held-out accuracy on both decisions for each spell, and 50% in each cell when only the arrow instructions are blanked. Any intact cell at or below 95% or blanked cell away from 50% refutes the prediction. Each seed gets 600 AdamW updates on one local CPU thread, with USD 0 rental spend.

Keep the original eight training creatures and evaluate all ten pairs of Erudite Wizard, Goblin Boarders, Icewind Elemental, Vampire Nighthawk and Elvish Regrower. Each creature can attack, tap and receive either mode. Train a fresh actor for each seed and report its training, held-out and blanked held-out decisions separately. Use the same held-out row and offer permutations for all five actors.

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
