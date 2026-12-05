# MTG-744 local verification

Pass start `1ba02022d66d65f84b9dd8307d851cb2e62a8824`. Candidate `f8acd8e1aaa9cc986edcc02b596042c150c4c9c5`.

On the M4 Max with Torch 2.15.0, the candidate reopened a CPU float32
checkpoint written by `5f44ebdc4834886f0618a8a5c3abe1e1e563fdea` after one Adam
step with active messages in both directions. All logit and value bits
matched for the two native decisions (post-cast and opening).

| Bytes | SHA-256 |
| --- | --- |
| Checkpoint | `ba5541e7d189013ed880f45f40d17a34104a1dfa42017ebea8c76affbf5a6752` |
| Logits | `a10e0def7ae531ff8e67c20877b285f80f38840d211faf1cd506e195df618a8e` |
| Values | `6fe46bfa4102afe885353136e69f15e90c7c1cbaa8773a1963670df508b79598` |

Run from the repository root with the checkout's installed engine:

```sh
set -e
fixture_root=$(mktemp -d)
trap 'rm -r -- "$fixture_root"' EXIT
mkdir "$fixture_root/base"
git archive 5f44ebdc4834886f0618a8a5c3abe1e1e563fdea manabot | tar -x -C "$fixture_root/base"
probe=.lf/scratch/mtg-744/scene_checkpoint_parity.py
PYTHONPATH="$fixture_root/base:$PWD" uv run --no-sync python "$probe" capture "$fixture_root/fixture"
PYTHONPATH="$PWD" uv run --no-sync python "$probe" compare "$fixture_root/fixture"
```

Direct embedding-bag pooling matched CPU forward scores on the overlapping
spans fixture. Its backward changed 15 of 352 entries by up to
`2.9802322387695312e-08`. Pooling gathered occurrences preserved every forward
and backward bit on that fixture.

The pass verifier recorded 282 passes and three CUDA skips across eight
files in 1158.243 seconds, including the development extension build.
The selected tests covered CPU and MPS collection/learner parity, complete
Scene self-play, publication and resume, pooling, and precision restoration.
Reproduce the selection with
`uv run --no-sync python scripts/verify_plan.py run --base 1ba02022d66d65f84b9dd8307d851cb2e62a8824`.

Seven directed checks passed in 57.47 seconds. They covered Academy without
its training provider, the critic's float32 output under autocast, checkpoint
reopening, stack expansion, instruction permutation and blanking, and native
vector replay. The package-boundary run's sole failure was a missing FastAPI
dependency. That check passed after the locked development extras were added.
`uv run --no-sync python scripts/public_api.py check` passed.

CUDA parity, operation attribution and paired timing are pending. This pass
used USD 0.00 in GPU rentals.
