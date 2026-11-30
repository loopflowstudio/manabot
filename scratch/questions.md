# Open questions and assumptions (MTG-536)

Concept-review questions answered with the recommended option in a headless
realign (2026-11-30); each is open for ship-review:

- 1a: attention layers reported per layer (`attention_0..n`).
- 2a (irreversible once checkpoints ship): `attention_qk_norm: bool` +
  `attention_qk_norm_scale: float = 1.3`.
- 3a: z-loss policy-only, name `logit_z_loss`.
- 4a: GPU screen split out of this Task (MTG-534 still unbuilt).

Post-implementation review (fffd756c0) answered headless, open for ship-review:

- 1a: three log-scale panel pairs covering every default and w160l8 module.
  Passed over 1b (keep 7 keys, fix docs only): w160l8 collapses stay invisible.
- 2a: paired `policy_logs_and_partition`. 2b (skip non-last-minibatch
  diagnostics) left out: it changes every diagnostic metric, not this Task's.
- 3a: field choices confirmed as built (irreversible once checkpoints ship).

Still open:

- The brief cites #8073 for a "0.24% of total norm" figure and ties the
  switches to "Mochi/32B findings"; neither was found in #8073. Another source?
- XSA without Marin's learned per-head gate. Wanted otherwise?
- z-loss coefficient 1e-4 (PaLM; Chameleon uses 1e-5) for the deferred screen.
- MLX implements the switches too — extra work the brief did not name.

Compress assumed padded and packed inputs could share head operations within
each backend while keeping the default padded kernel and layer initialization
order. The pinned pilot and focused attention and memory checks passed.
