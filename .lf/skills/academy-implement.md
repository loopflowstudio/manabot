---
extends: implement
---
## Academy

Read `academy/AGENTS.md` and follow `academy/ui/DESIGN.md`.

- **Apply board designs to every mode.** Build layout, chrome, and overlay changes across all four `Board.svelte` modes (Play, Watch, Replay, Study) unless the design names an exception, and visually inspect each at 1280×800 with a game in progress.
- **Check narrowly per slice.** Run `npm --prefix academy/ui run check` and touched `vitest` / `tests/academy/` files; leave full Playwright e2e runs to `qa` and CI unless editing e2e specs.
