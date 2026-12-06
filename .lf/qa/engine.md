# Engine QA guide

## Debug validation and native builds

- Validate Rust changes in debug mode so every `debug_assert!` runs:
  ```sh
  CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 --ignore-default-filter
  ```
- Check Python bindings quickly without linking: `cargo check --manifest-path managym/Cargo.toml -p managym --features python`.
- Rebuild the release Python extension from `managym/` and install the matching `.so` atomically (`mv`) to avoid macOS codesign `SIGKILL`:
  ```sh
  uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels
  ```
- After merging `main` or changing Rust code, verify `uv run --no-sync python -c "import managym; print(managym._managym.__file__)"` points to the checkout's rebuilt `.so` (never rely on `python -I`, which skips repo root and can load an older wheel).

## Conformance, replay, and fixtures

- When `MATCH_STATE_HASH_VERSION` or name-ordered definition IDs change:
  1. Rebuild the native extension.
  2. Run `uv run --extra dev python scripts/refresh_academy_fixtures.py`.
  3. Verify `conformance/` replay and semantic kernel checks (`cargo test --manifest-path managym/Cargo.toml --test conformance_tests --test semantic_conformance_tests`).
- Use the [semantic conformance runbook](semantic-conformance.md) for release rules and wire surfaces. Check pending-ability focus, recorded target provenance, and Command replay in directed fixtures before refreshing receipts.
- Always verify recorded `Command` sequences reach the expected decisions before refreshing digests.

## Performance and base-vs-HEAD parity

- Compare uninstrumented release `bench_steps` and `bench_search` (`cargo run --release --locked --manifest-path managym/Cargo.toml --example bench_steps`) against an isolated Loopflow checkout of the base on the same idle host.
- Match Cargo package flags (`-p managym` vs workspace default `fixtures`) so feature unification stays identical across arms, and confirm game digests match byte-for-byte.

## Card capture

- Run `uv run python -m pytest tests/env/test_card_capture.py` on the rebuilt extension. The fixtures cover tokens that have not yet entered a zone and cards entering from the original sideboard.
- For replay changes, stop a `ScalarCapture` record at an interrupted decision and compare `walk(record, capture_cards=True).cards()` with `captured_cards(env)` at the same decision.
