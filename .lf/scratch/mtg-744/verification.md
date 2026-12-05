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

This historical receipt used the native Scene ABI from `5f44ebdc48`.
Reproduce it with that revision's engine and the probe from `f8acd8e1aa`.
The frame-aware native ABI carries additional tables.

## Frame-aware checkpoint

The `31a2adc5c3` writer and `a59a1cf721` candidate reader matched every CPU
logit and value bit with Torch 2.15.0 on the M4 Max. The reader consumed the
native table bytes saved by the writer. Each model was trained for one Adam
step with active messages in both directions.

| Bytes | Frames off SHA-256 | Frames on SHA-256 |
| --- | --- | --- |
| Checkpoint | `64ae58e776130077e55423a50949e737546134748dccfde4703cf09433e83e24` | `fda7303fb11f108cd18cb7271b0fbe0a26d368460aa87e3c789be1d0c2a4802b` |
| Native rows | `0f84401e988dd4024b9688dfde78bcd63a4df01bfa73aaabe6ff6569f53c4ee0` | `905870c25590c9e519a50bdb3f6cffc477befff2ba6e432f813f459d09950d75` |
| Logits | `98e3571ad19ffacaceec6057d2bc14b0467d250af18f63496f3acbe4608dfd95` | `45c5b6d9281b15f7c461dc7a9b525bf5df4f918f80cea2c38e9911595d66f73d` |
| Values | `1cdb7f01ed42489c008e31f16958bd2a088b29a1352476ecd26b30aec472cffb` | `269269fb6a910e01eb9cafe303a26883fe781e61b828406723aa1cc4d0972f16` |

Run from the repository root with the synced native engine installed:

```sh
set -e
fixture_root=$(mktemp -d)
trap 'rm -r -- "$fixture_root"' EXIT
mkdir "$fixture_root/base"
git archive 31a2adc5c3 manabot | tar -x -C "$fixture_root/base"
probe=.lf/scratch/mtg-744/scene_checkpoint_parity.py
for layout in off on; do
    set --
    if [ "$layout" = on ]; then set -- --card-frames; fi
    PYTHONPATH="$fixture_root/base:$PWD" uv run --no-sync python "$probe" capture "$fixture_root/$layout" "$@"
    PYTHONPATH="$PWD" uv run --no-sync python "$probe" compare "$fixture_root/$layout" "$@"
done
```

## Pass 1 checks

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

This pass used USD 0.00 in GPU rentals. See [Blackwell evidence](blackwell.md)
for the matched-weight CUDA comparison.

## Pass 3 local checks

Pass start `0e0055e996bb8c7a3c16a7a9833fb8c517d5b190`. The candidate's
focused CPU parity and BF16 output test recorded three passes and one CUDA
skip in 18.93 s. The synced checkout also passed 51 package boundary tests,
17 checkpoint and precision tests, 11 stacking and Scene-mode tests, and
two cases each for native replay and node normalization. The public API check
and Ruff checks passed. The permanent CUDA parity and projected dtype tests
are still required on Blackwell.

The verifier's first run reported 246 passes and seven CUDA skips in 181.29 s
after a 12m 05s extension build. Formatting and note edits changed the verified
inputs during that run. The final verifier command uses the same pass-start
revision.
