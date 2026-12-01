# v0.3.1

## managym

- Token-heavy games can now represent 256 permanents per player and 256 relation rows by default, up from 40 and 64. Configure row limits with `ObservationLimits`. Training with the default `historical_mean` aggregation can slow down at the larger capacity. Existing runs can retain their previous limits.
- The built-in scripted opponent uses `native-v4`. Start a new tournament to compare it with other opponents. Tournaments registered with `native-v3` need their original engine.
- Players choose simultaneous replacement effects in active-player order. Constructed deck validation honors Hare Apparent’s printed exception to the four-copy limit.
- Run `managym academy opponents` to list built-in and discovered opponents from the command line.

## manabot

- Closed-decklist self-play can train models of the opponent’s deck and hidden hand from completed games. Search can sample from those predictions using the acting player’s observations.
- Self-play prepares policy inputs in Rust. The new opt-in `batch_closure="exact-quota"` keeps streams collecting to a decision quota. The default remains `complete-games`.
- MLX compiles the Adam optimizer step by default. Use `Adam(compiled=False)` for eager execution. Training diagnostics now include per-module norms and optional attention stabilizers.
- Evaluation jobs can use synchronous `play` and `play_batch` callbacks with Etude SDK 0.5.1.

`manabot==0.3.1` installs the matching `managym==0.3.1` engine.
