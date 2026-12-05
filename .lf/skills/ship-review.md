---
extends: builtin
---
## In this repository

- **Diagnose engine performance impact.** When the diff touches `managym/`, report the `Engine Budget` numbers (steps throughput, search total, worst reply, digest changes) alongside hot-path or allocation changes. On any regression, inspect the CI artifact's per-seed/per-sim breakdown and the diff's hot paths before asking what to do — separate trajectory shifts from per-step overhead instead of punting to `deliver`/`gate`.
- **Lead with the real outcome.** When skipping the headline optimization, open the page and chat with what to ship and why, giving measured end-to-end effects by backend and model size (label bounds as bounds and note when direction is still unknown).
- **Make the review readable.** Keep settled defaults under trade-offs, state the practical effect or cost for open choices, name linked cards and their destinations, explain engine terms on first use, match question numbers between chat and page, and give a Tailscale link to the compiled page for phone review.
