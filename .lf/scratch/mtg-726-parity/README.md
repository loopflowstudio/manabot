# MTG-726 seeded parity

From the repository root, compile the same driver against the original task
base, the synced base and the measured candidate. The source archives keep
the task checkout intact. The curated run uses exactly the first 500 seeds
from `bench_steps`. The permission run uses 100 seeds of a second matchup
with one basic land of each color placed on the permission deck's battlefield
after mulligans. Both use native trivial-decision skipping.

```sh
set -e
parity="$PWD/.lf/scratch/mtg-726-parity"
mkdir -p .cache/mtg-726-replay
for revision in b394e5e27 cae2b0cf2 9f412cd1d; do
    checkout=".cache/mtg-726-replay/$revision"
    mkdir -p "$checkout"
    git archive "$revision" managym content/semantic/current | tar -x -C "$checkout"
    cp "$parity/play_permission_parity.rs" "$checkout/managym/examples/"
    CARGO_BUILD_JOBS=2 cargo build --release --locked \
        --manifest-path "$checkout/managym/Cargo.toml" --example play_permission_parity
    driver="$checkout/managym/target/release/examples/play_permission_parity"
    "$driver" curated > "$checkout/curated.jsonl"
    "$driver" permissions 0 100 > "$checkout/permissions.jsonl"
done
for reference in b394e5e27 cae2b0cf2; do
    for suite in curated permissions; do
        uv run --no-sync python "$parity/compare.py" \
            ".cache/mtg-726-replay/$reference/$suite.jsonl" \
            ".cache/mtg-726-replay/9f412cd1d/$suite.jsonl"
    done
done
```

Each decision row captures the seed, decision index, chooser, native action
count, chosen index and ordered player-facing offer labels. The result row
holds the seed, decision count, completion flag and winner. The permission
run reports offer coverage by observed route code on stderr. The exact-grant
code covers all grant sources together.
