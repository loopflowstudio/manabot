# Plan: Restore Checkpoint Admission for Recent TLA Checkpoints (MTG-681)

## User-visible outcome

Recent TLA checkpoints trained before `ac7e2ee22c` (FRA Part 2) and `c3205c05c9` (CR examples) pass `manabot.model.interface` and `manabot.policy.checkpoint.admit_checkpoint` / `load_checkpoint` / `inspect_checkpoint` on `main`, and evaluate live observations cleanly without modifying checkpoint files or re-recording `pinned_pilot`:

- `r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors` (update 800, writer commit `0625cde56f`)
- `r2://manabot/jobs/tla_aligned_bf16/screen-ep2@40901/out/policies/00000400-raw.safetensors` (update 400, writer commit `19cf5408d2`)
- `r2://manabot/jobs/l4_ceiling_s2/w384l8@40902/out/policies/00000800-raw.safetensors` (update 800, writer commit `ba4e3ad5e9`)
- Bonus verified on the same root cause: `tla_turn_lambda/value-050@40902` (writer commit `79bc6d67af`)

This unblocks MTG-677 neural-search profiling and evaluation on current `main`.

## Done when

- All three target R2 checkpoints (`tla_fdn_champion/w384l8@65501` u800, `tla_aligned_bf16/screen-ep2@40901` u400, `l4_ceiling_s2/w384l8@40902` u800) — plus `tla_turn_lambda/value-050@40902` — pass `manabot.model.interface.model_interface`, `manabot.policy.checkpoint.read_container`, `manabot.model.catalog.inspect_checkpoint`, and `manabot.backends.torch.checkpoint.load_checkpoint` on `main`, producing finite action probabilities and values on a live `managym.Env` observation.
- `tests/model/test_pinned_pilot.py` passes unchanged (no re-record of `tests/fixtures/pinned_pilot/v11/game.json`).
- Offline Rust and Python regression tests cover:
  - retiring the three previously unexplained `record_token` keys (`EventBinding::Discard`, `/EventBinding::Discard`, `offset`);
  - binding a writer that learned both a retired token and its already-live replacement role (`exile_instants_and_sorceries` + `exile_instead_of_graveyard`, `cascade mana value limit` + `spell mana value limit`, `LayerCount::CardsInHand` + `EffectValue::CardsInHand`, `EffectValue::SpellsCastThisTurn` + `EffectValue::TurnHistory`) with distinct learned rows, preserving both the live runtime vector and the retired stored-program vector;
  - rejecting duplicate `Some(successor)` entries in `managym/src/cards/token_renames.rs` unit tests.

## Root cause and de-risked findings

Auditing all four checkpoints against `managym/src/cards/token_renames.rs` and `manabot/policy/binding.py` revealed two coupled defects introduced in `ac7e2ee22c` (MTG-543) and `c3205c05c9` (MTG-589). Both are completely explained; no `model_interface`, `definition_ref`, `record_name`, or `world_binding` mismatches exist on any of the four checkpoints.

### 1. Three unclassified retired `record_token` keys

Decoded from `key = (kind << 32) | blake3_31(name)` (`managym/src/cards/tokens.rs:118-122`):

| Key | Kind | Name | Origin and disposition |
| --- | --- | --- | --- |
| `5219941014` | `Structure` (1) | `"/EventBinding::Discard"` | Removed from `enum EventBinding` in `b47534d918` (discard batches became `GameEvent::CardsDiscarded`), dropped from `register_runtime_tokens` in `ac7e2ee22c` (`managym/src/agent/record_vocabulary.rs:289`). Present in `LEGACY_EXECUTION_TOKENS` (`token_renames.rs:610`), omitted from `TOKENS`. Dispose as `None`. |
| `14209698619` | `Variant` (3) | `"EventBinding::Discard"` | Matching variant for `5219941014`; present in `LEGACY_EXECUTION_TOKENS` (`token_renames.rs:898`), omitted from `TOKENS`. Dispose as `None`. |
| `9927844101` | `Field` (2) | `"offset"` | Field of `LayerValue::GraveyardCardTypes { offset: i32 }` (Tarmogoyf), replaced by `EffectValue::Sum(vec![card_types, EffectValue::Fixed(1)])` in `ac7e2ee22c`. `LayerValue::GraveyardCardTypes` retired at `token_renames.rs:92-93`, but `"offset"` was omitted. Dispose as `None`. |

### 2. Seven `Some(successor)` renames targeting already-live tokens (ambiguous row collisions)

`manabot/policy/binding.py:234-269` enforces a strict 1-to-1 `assign(runtime[key], row)` mapping. A `Some(new)` entry in `TOKENS` is valid only when `new` did not exist while `old` was live (a true rename). When `old` folds into a token `new` that already existed in the catalog or `register_runtime_tokens`, any checkpoint written while both existed learned two distinct rows that both map to `runtime[new]`, failing with `ambiguous or invalid learned token row <source> for runtime row <target>`.

Every `Some(...)` entry in `managym/src/cards/token_renames.rs` was audited against git history and all five checkpoints (`champion-u800`, `screen-ep2@40901-u400`, `l4_ceiling_s2/w384l8@40902-u800`, `tla_turn_lambda/value-050@40902`, and `tests/fixtures/pinned_pilot/v11/pilot.safetensors`):

| Entry in `token_renames.rs` | Why `Some(new)` collides | Affected checkpoints | Disposition |
| --- | --- | --- | --- |
| `(Field, "exile_instants_and_sorceries", Some("exile_instead_of_graveyard"))` | `CastChoices.exile_instead_of_graveyard` was already live (`record_vocabulary.rs:396`) before `ac7e2ee22c` folded `Effect::CastFromGraveyard.exile_instants_and_sorceries` into `CastWindow`. Exact cause of the MTG-677 `l4_ceiling_s2/w384l8@40902` error (`row 1480 -> runtime row 563`, now row `577` on `main`). | All four (`champion-u800`, `screen-ep2@40901`, `w384l8@40902`, `value-050@40902`) | `None` |
| `(Text, "cascade mana value limit", Some("spell mana value limit"))` | Both strings were live simultaneously in `EXECUTION_TEXT` before `ac7e2ee22c` (both appear in `LEGACY_EXECUTION_TOKENS`). | All four (runtime row `4130`) | `None` |
| `(Variant, "LayerCount::CardsInHand", Some("EffectValue::CardsInHand"))` | `EffectValue::CardsInHand` already existed (`fra.rs`, `pinned_pilot`) before `ac7e2ee22c` folded `LayerCount` into `EffectValue`. Matches the comment at `token_renames.rs:81-82` ("Their leaves already have `EffectValue` rows, so every `LayerValue` name retires"). | `champion-u800`, `value-050@40902` (runtime row `1143`) | `None` |
| `(Structure, "/LayerValue::Scaled", Some("/EffectValue::Scaled"))` | `/EffectValue::Scaled` already existed (`rna.rs:139`) before `ac7e2ee22c`. Same latent collision for any checkpoint that learned `LayerValue::Scaled`. | Latent (same `LayerValue` fold) | `None` |
| `(Variant, "EffectValue::SpellsCastThisTurn", Some("EffectValue::TurnHistory"))` | `EffectValue::TurnHistory` landed in `b47534d918` (which retired `LifeGainedThisTurn`, `LifeLostThisTurn`, `LoyaltyActivationsThisTurn`, `PermanentsSacrificedThisTurn` with `None`) before `c3205c05c9` folded `SpellsCastThisTurn`/`SpellsCastLastTurn` into it. Also created the only duplicate `Some(...)` target in `token_renames.rs`. | `value-050@40902` (runtime row `1373`) | `None` |
| `(Variant, "EffectValue::SpellsCastLastTurn", Some("EffectValue::TurnHistory"))` | Same `EffectValue::TurnHistory` fold and duplicate successor with `SpellsCastThisTurn`. | Latent (duplicate successor) | `None` |
| `(Structure, "/EffectValue::SpellsCastLastTurn", Some("/EffectValue::TurnHistory"))` | Closing token of `EffectValue::SpellsCastLastTurn`, folded into already-existing `/EffectValue::TurnHistory`. | Latent (same fold) | `None` |

All other `Some(...)` entries in `TOKENS` and `RECORDS` were verified to target genuinely new tokens with zero collisions across all five checkpoints and zero duplicate successors.

### Mechanism decision (revised after concept review; marked for review)

- **Chosen (concept review f1, recommended):** the checkpoint decides rename versus fold. In `rebind_program_tokens` (`manabot/policy/binding.py:257-269`), an old key whose successor the writer also learned under its own key is retired (`key is None or key in learned`), so its vector survives only through `retired_rows` for stored programs and the live successor row binds the runtime row. Hoist the writer's key set (`learned`, built at line 271 for `seeds`) above the loop. `assign` stays strict. In the ledger, the five unique-successor rows (`exile_instants_and_sorceries`, `cascade mana value limit`, `LayerCount::CardsInHand`, `/LayerValue::Scaled`, `EffectValue::SpellsCastThisTurn`) stay `Some`; only the `SpellsCastLastTurn` pair (variant and closing structure) becomes `None`, because two old names cannot both inherit `TurnHistory`. A Rust unique-successor assertion then makes the table unable to express the remaining ambiguity.
- **Passed over:** the kickoff plan's seven `Some -> None` edits with the binder unchanged. It loads all four checkpoints today (probe verified) but leaves `Some(existing)` as an invisible precondition: the next fold PR repeats the mistake and only a real checkpoint on someone's desk detects it; the unique-successor test alone catches 2 of the 7. It also gives a writer from before the successor existed the mean row instead of the inherited vector. This reopens the kickoff's "no changes to `binding.py`" exclusion, which was a tactical fence from the same headless planning pass, not a person's direction; ship-review should confirm (`scratch/questions.md` Q1).
- **Verified probe result (kickoff):** all-`None` dispositions passed `read_container`, `load_checkpoint` and a live `Env` forward on all four checkpoints and `scripts/pinned_pilot.py verify()` bit-for-bit. Under f1 the four checkpoints learned both sides of every colliding pair, so each takes the same retired path; the pilot has no collisions, so its replay is unchanged. Implement re-runs the acceptance check to confirm.

## Source of truth

- `managym/src/cards/token_renames.rs` (`TOKENS`, `token_renames()`, `record_renames()`, exposed to Python via `managym.catalog_token_renames()`).
- Consumed by `manabot/policy/binding.py` (`successors()`, `rebind_program_tokens()`), which is invoked through `manabot/policy/checkpoint.py` (`admit_checkpoint()` / `read_container()`).

## Affected surfaces and consumers

- `managym/src/cards/token_renames.rs` — token retirement ledger and Rust unit tests (`each_historical_token_has_one_disposition_and_renames_resolve`, `each_historical_record_has_one_disposition_and_renames_resolve`).
- `managym/_managym*.so` — rebuilt native extension carrying the updated `TOKENS` table.
- All checkpoint consumers benefit automatically through `read_container` / `admit_checkpoint` with no Python API or wire change: `manabot.model.interface`, `manabot.model.catalog.inspect_checkpoint`, `manabot.backends.torch.checkpoint.load_checkpoint`, `manabot.backends.mlx.checkpoint`, `manabot.sim.policy_provider`, Academy Play/Watch, and Etude eval.
- `tests/model/test_checkpoint_binding.py` — offline regression tests for the retired keys and coexistence/collision cases.
- Committed in `e37ad5566`: the 3 missing keys as `None` and a partial check in `tests/model/test_checkpoint_binding.py` that reuses `tokens[old]` for all three keys (must become distinct rows).
- `docs/observation-and-model.md#the-rename-table` and `docs/development.md#pinned-pilots` — drafted in `write-docs` (read before implementing); `managym/src/cards/token_renames.rs` module comment to match in pass 1.
- New fixture: the champion's `record_token_keys` / `record_name_keys`.

## Absent and error states

- Genuine unexplained `record_token` or `record_name` keys still fail with `ValueError: unexplained <family> key <key>; classify it in managym/src/cards/token_renames.rs`.
- Genuine row collisions (two distinct writer rows mapping to one runtime row) still fail with `ValueError: ambiguous or invalid learned token row <source> for runtime row <target>`.
- `managym` unit tests fail if any two entries in `token_renames()` or `record_renames()` share a `Some(new)` successor, or if any `Some(new)` is absent from `PROGRAM_VOCABULARY` / `record_names()`.
- Note: four retired field names (`end`, `abilities`, `spells`, `combat`) currently exist in live `PROGRAM_VOCABULARY` with `None` disposition, so tests must check uniqueness of `old` and uniqueness/liveness of `Some(new)`, not absence of `old` from `PROGRAM_VOCABULARY`.

## Exclusions and what goes

- **Exclusions:** No changes to `manabot/model/interface.py`, `managym` observation schemas, public API (`tests/public_api.json`), Academy fixtures, or `tests/fixtures/pinned_pilot/v11/game.json`. No R2 checkpoint binaries committed to git. No MTG-677 search sweep work.
- **What goes:** the two `SpellsCastLastTurn` successor pointers (now `None`), and the binder's assumption that every `Some(new)` is a one-to-one move.

## Acceptance check (demo)

With the rebuilt native extension and the three R2 checkpoints fetched locally (e.g., `/tmp/mtg681-champion-u800.safetensors`, `/tmp/mtg677-aligned.safetensors`, `/tmp/mtg677-w384.safetensors`, plus `/tmp/mtg677-value-050@40902.safetensors`):

```bash
uv run python -c '
import numpy as np, managym
from manabot.backends.torch.checkpoint import BACKEND, load_checkpoint
from manabot.env.observation import encode_policy_batch
from manabot.model.catalog import inspect_checkpoint
from manabot.model.interface import model_interface
from manabot.policy.checkpoint import read_saved_container

for path in (
    "/tmp/mtg681-champion-u800.safetensors",
    "/tmp/mtg677-aligned.safetensors",
    "/tmp/mtg677-w384.safetensors",
    "/tmp/mtg677-value-050@40902.safetensors",
):
    saved = read_saved_container(path)
    assert model_interface(saved.record(), saved.space) is not None
    summary = inspect_checkpoint(path, backend=BACKEND)
    assert summary.compatible, f"{path}: {summary.incompatibility}"
    policy, space = load_checkpoint(path)
    env = managym.Env(seed=17)
    obs, _ = env.reset([
        managym.PlayerConfig("A", {"Forest": 20, "Gray Ogre": 20}),
        managym.PlayerConfig("B", {"Mountain": 20, "Gray Ogre": 20}),
    ])
    probs, val = policy.evaluate(policy.prepare(encode_policy_batch(space, [obs])))
    assert np.isfinite(probs).all() and np.isfinite(val).all()
    print("OK", path, summary.model, val.tolist())
'
```

Expected result: all four checkpoints print `OK` with `summary.compatible == True` and finite probabilities/values, and the offline suite passes:

```bash
cargo test --manifest-path managym/Cargo.toml --locked token_renames
uv run pytest tests/model/test_checkpoint_binding.py tests/model/test_pinned_pilot.py
```

## Review targets

The next concept review passes when:

1. A writer that learned both an old token and its live `Some` successor (distinct rows) admits: the runtime row reads the successor's learned vector and a stored program using the old key reads the old key's exact vector. A writer with only the old key inherits its vector at the successor. Both are tested in `tests/model/test_checkpoint_binding.py`.
2. The three newly retired keys (`EventBinding::Discard`, `/EventBinding::Discard`, `offset`) each carry a distinct learned row in the test, and a stored program reads each one's own vector.
3. `token_renames.rs` Rust tests fail on two entries sharing a `Some(new)` successor (both `TOKENS` and `RECORDS`), and on any `LEGACY_EXECUTION_TOKENS` name that is neither in `PROGRAM_VOCABULARY` nor classified (f3; probe on this branch: 409 legacy names, 0 unclassified).
4. A committed fixture of `tla_fdn_champion/w384l8@65501` u800's `record_token_keys` and `record_name_keys` (with writer revision `0625cde56f`) and a Python test assert every key is live or classified, skipping `definition_ref` keys as the binder does (f2). Dropping any ledger row the champion needs fails it.
5. The `token_renames.rs` module comment and `docs/observation-and-model.md#the-rename-table` say: a successor inherits the learned row unless the checkpoint learned the successor itself; at most one old name names a given successor (f4).
6. The acceptance check prints `OK` for all four checkpoints, and `tests/model/test_pinned_pilot.py` passes without re-record.

## Passes

1. **Binder decides rename vs fold; ledger guards; champion key fixture; docs.** (next, one pass)
   - `manabot/policy/binding.py`: hoist `learned`; retire an old key whose successor the writer learned.
   - `managym/src/cards/token_renames.rs`: `SpellsCastLastTurn` variant and `/EffectValue::SpellsCastLastTurn` to `None`; keep the other five `Some`; unique-successor assertions in both ledger tests; legacy-token classification test; module comment on `Some` semantics. `cargo fmt --manifest-path managym/Cargo.toml --all`, `cargo test --manifest-path managym/Cargo.toml --locked token_renames`, rebuild the release wheel and atomically install `_managym.cpython-313-darwin.so`.
   - Fetch the champion from R2 (`r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors`; not in `/tmp`, credentials via Doppler) and commit only its two key arrays as a small JSON fixture under `tests/fixtures/`; add the classification test.
   - Tests from review targets 1–2; align `managym/src/cards/token_renames.rs` module comment with `docs/observation-and-model.md#the-rename-table` (target 5).
   - Run `uv run pytest tests/model/test_checkpoint_binding.py tests/model/test_pinned_pilot.py`, `uv run python scripts/public_api.py check`, ruff on touched files, and the acceptance check (three checkpoints in `/tmp`, champion fetched to `/tmp/mtg681-champion-u800.safetensors`).
   - Teaches: whether the f1 path leaves the pilot and all four checkpoints exactly as the all-`None` probe did.

## Deferred findings

- **"ambiguous or invalid learned token row" message names no key or file** (concept review f5) — Drop: after f1 it is reachable only from an inconsistent checkpoint or a duplicate successor the Rust test forbids.
