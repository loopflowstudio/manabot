#!/bin/sh
set -eu
export PATH="$HOME/.cargo/bin:$PATH" CARGO_BUILD_JOBS=2 RAYON_NUM_THREADS=1
awk '/let mut root = build/{print "    if args[1] == \"mauler\" { *recipe.seats[0].battlefield.iter_mut().find(|name| *name == cloud).unwrap() = \"Dwarven Mauler\".into(); }"} /let \(_, env\) = fin_equipment::checkpoints/{while ((getline s < "priority.rs") > 0) print s} {print}' driver.rs > priority-driver.rs
sh make-driver.sh priority-driver.rs
cargo build --release --locked --manifest-path managym/Cargo.toml --example fin714_profile > priority-build.log 2>&1 || { tail -35 priority-build.log; exit 1; }
for size in 4 8 16; do
    /usr/bin/time -l managym/target/release/examples/fin714_profile mauler "$size" 40 > "evidence/mauler.$size.jsonl" 2> "evidence/mauler.$size.time"
    for pool in 0 5 8; do
        for card in cloud undiscounted; do
            for count in 64 512; do
                label="evidence/priority.$card.$size.$pool.$count"
                /usr/bin/time -l managym/target/release/examples/fin714_profile "$card" "$size" "$count" "$pool" > "$label.jsonl" 2> "$label.time"
            done
        done
    done
done
