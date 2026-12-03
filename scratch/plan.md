# Restore checkpoint admission for recent TLA checkpoints (MTG-681)

The standing TLA champion and both MTG-677 sweep checkpoints need to run on the current engine. Admission, inspection and Torch loading must succeed on their original files, and evaluating a live observation must produce finite probabilities and a finite value. The pinned v11 pilot must still pass its recorded game.

| Run under `r2://manabot/jobs/` | Update | Writer |
| --- | --- | --- |
| `tla_fdn_champion/w384l8@65501` | 800 | `0625cde56f` |
| `tla_aligned_bf16/screen-ep2@40901` | 400 | `19cf5408d2` |
| `l4_ceiling_s2/w384l8@40902` | 800 | `ba4e3ad5e9` |
| `tla_turn_lambda/value-050@40902` (additional verified run) | — | `79bc6d67af` |

## What stranded the checkpoints

Three record-token keys lost their runtime registration without a disposition in the rename table.

| Packed key | Historical token | Why it retired |
| --- | --- | --- |
| 5219941014 | Structure `/EventBinding::Discard` | Discards became a simultaneous batch in `b47534d918`. The registration disappeared in `ac7e2ee22c`. |
| 14209698619 | Variant `EventBinding::Discard` | Opening token of the same binding. |
| 9927844101 | Field `offset` | In `ac7e2ee22c`, Tarmogoyf's static value became a sum with a fixed term. |

The other failure occurred when a writer learned both a token and its eventual successor. In the MTG-677 ceiling checkpoint, `exile_instants_and_sorceries` and `exile_instead_of_graveyard` had distinct learned vectors. Binding both to the same runtime row raised the ambiguous-row error. The four checkpoints also exposed folds for the cascade mana-value limit, cards in hand and turn history. The scaled layer value has the same potential collision. The sources were the FRA changes in `ac7e2ee22c` and the CR examples in `c3205c05c9`.

## Binding and regression coverage

- Classify the three missing keys as retired in `managym/src/cards/token_renames.rs`. For the two variants folded into `TurnHistory`, `SpellsCastThisTurn` can pass on its vector. Retire the `SpellsCastLastTurn` variant and closing structure. A writer predating `TurnHistory` that learned only the latter variant gets the mean runtime row. None of the audited checkpoints does.
- Let the writer's keys decide which vector a live successor inherits. An old key carries its vector forward when the writer never learned the successor. When the writer learned both, the successor keeps its own vector and stored programs can still use the old one. `assign` continues to reject conflicting learned rows. Name-text seeding has a separate role because the old spelling can still be live.
- The Rust tests require each old key to have one disposition, each successor to exist and have one predecessor, and every legacy execution token to be either live or classified. Some retired field spellings still appear elsewhere in the live vocabulary.
- The Python tests bind distinct vectors for retired keys and for both writer histories across the four observed folds. A separate regression binds the champion's 3,464 token keys to the running catalog. Its 1,841 record-name keys are checked for coverage because the fixture omits their shared-row assignments. The bind itself detects a regression even as the ledger grows.
- The shared checkpoint reader supports the original checkpoint bytes, schema and pinned-pilot recording. MTG-677 owns search profiling.

## Verification history

- `776022e7d` passed the acceptance check below on all four checkpoints, the pinned pilot and binding suite (21 tests), the Rust ledger suite (5 tests), and the public API check.
- At `3d3960dad`, reverting the fold rule reproduced the champion's row 633 → 577 collision. Removing key 5219941014 reproduced the unexplained-key error. Restoring both passed the binding and pinned-pilot suite.
- At `f3615be00`, the champion guard dropped the exact totals of retired and renamed keys because a correct ledger addition can change them. The ten focused champion, rename and retirement cases passed. The full card matrix is left to CI.
- The publish check verified the diff against GitHub's `main`, reran the acceptance check on all four original checkpoints, and passed the 21 checkpoint binding and pinned-pilot tests and the public API check.

## Acceptance check (demo)

Run with the updated engine extension and local copies of the four checkpoints.

```bash
uv run python -c '
from pathlib import Path

import numpy as np, managym
from manabot.backends.torch.checkpoint import BACKEND, load_checkpoint
from manabot.env.observation import encode_policy_batch
from manabot.model.catalog import inspect_checkpoint
from manabot.model.interface import model_interface
from manabot.policy.checkpoint import read_container, read_saved_container

for path in (
    "/tmp/mtg681-champion-u800.safetensors",
    "/tmp/mtg677-aligned.safetensors",
    "/tmp/mtg677-w384.safetensors",
    "/tmp/mtg677-value-050@40902.safetensors",
):
    path = Path(path)
    saved = read_saved_container(path)
    assert model_interface(saved.record(), saved.space) is not None
    assert read_container(path).report is not None
    summary = inspect_checkpoint(path, backend=BACKEND)
    assert summary.compatible, f"{path}: {summary.incompatibility}"
    policy, space = load_checkpoint(str(path))
    env = managym.Env(seed=17)
    obs, _ = env.reset([
        managym.PlayerConfig("A", {"Forest": 20, "Gray Ogre": 20}),
        managym.PlayerConfig("B", {"Mountain": 20, "Gray Ogre": 20}),
    ])
    probs, val = policy.evaluate_probabilities(policy.prepare(encode_policy_batch(space, [obs])))
    assert np.isfinite(probs).all() and np.isfinite(val).all()
    print("OK", path, summary.model, val.tolist())
'
```

Each checkpoint should print `OK`. The offline regression suites exercise the same binding rules.

```bash
CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml --locked -p managym-engine --lib token_renames
uv run pytest tests/model/test_checkpoint_binding.py tests/model/test_pinned_pilot.py
```
