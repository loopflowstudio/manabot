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

When skipping the headline optimization, open the page and chat with what to
ship and why. Give the measured end-to-end effect by backend and model size.
Where only a speedup bound is known, label it as a bound and say whether the
direction of the change is still unknown.

Keep settled defaults under trade-offs. For open choices, give the practical
effect or cost. Name linked cards and their destinations, explain engine terms
on first use, and match question numbers in chat and on the page. For a phone
review, give a Tailscale link to the compiled page that opens from the phone.
