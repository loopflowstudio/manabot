---
extends: builtin
---
## In this repository

**Diagnose engine performance impact.** When the diff touches `managym/`,
report the `Engine Budget` numbers (steps throughput, search total, worst reply,
digest changes) alongside hot-path or allocation changes. When any metric
regresses, inspect the CI artifact's per-seed/per-sim breakdown and the diff's
hot paths before asking what to do—separate trajectory shifts from per-step
overhead instead of punting investigation to `deliver`/`gate`.

**Ask only for decisions that need the person's judgment.** Put settled
technical defaults under trade-offs. For each open choice, say what the person
would experience or spend under each option. For linked cards, name the cards
and where they end up. Explain engine terms on first use and match question
numbers in chat and on the page.
