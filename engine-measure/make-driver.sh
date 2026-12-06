#!/bin/sh
# Run from the source archive root, passing the path to driver.rs.
set -eu
{
    echo '#![allow(dead_code, unused_imports)]'
    sed -e '/^fn config(obs:/,$d' -e '/^    allocator, benchmark_layers, benchmark_payments,/d' -e 's/benchmark_payments::prepare_kuruk(env.fixture_game_mut());/unreachable!("profile driver only builds the Cloud fixture");/' managym/examples/bench_states.rs
    cat "$1"
} > managym/examples/fin714_profile.rs
