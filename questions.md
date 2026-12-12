Assumption: populate expressed via existing SelectCards+CreateTokenCopy rather than new Effect::Populate (simpler; revisit if a Populate text projection is needed).

Sync onto ff7e19964: kept both additions in each hunk and placed Void after main's Peace counter to preserve main's enum order. Kept main's conformance receipts. The merge did not change the hash implementation or any definition referenced by the active conformance decks relative to main.

Card-perf varies Primal Vigor at 1, 2 and 4 copies (2, 4 and 16 Constructs), keeping the largest token output comparable to the size-16 linear boards. The local base is the merge base with origin/main, 406dbbed5.

Sync onto e6dd788aa: use main's token.construct_0_0_artifacts key for the identical Construct printing shared by Urza and Simulacrum Synthesizer. Keep Point ahead of Void to preserve main's counter order.

Engine-measure uses the synchronized base e6dd788aa and candidate 249a2c4af with the same default Cargo member selection as card-perf. Keep the earlier pair as historical evidence.
Reuse the existing BoardFeature cache for spell-scope keyword grants. It already handles modified printings, nested static grants, command-zone sources and conservative copy effects, and lets every spell keyword reader share the negative check.
