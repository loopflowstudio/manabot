---
extends: builtin
---
## In this repository

- **Diagnose `Engine Budget` regressions before asking.** When the diff touches `managym/`, report `Engine Budget` numbers (steps throughput, search total, worst reply, digest changes) alongside hot-path changes. On any regression, inspect the CI artifact's per-seed/per-sim breakdown and hot paths to separate trajectory shifts from per-step overhead instead of punting to `deliver`/`gate`.
- **Lead with the real outcome.** When skipping the headline optimization, open page and chat with what to ship and why, giving measured end-to-end effects by backend and model size (label bounds as bounds and note unknown direction).
- **Make the page readable.** Put settled defaults under trade-offs, state practical cost/effect for open choices, name linked cards and destinations, explain engine terms on first use, match question numbers between chat and page, and include a Tailscale link for phone review.
