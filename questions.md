# Resolved implementation choices

- Duress emits matching copies in definition and object ID order. The first emitted copy leaves when either copy is selected through the folded offer. The regression test assigns the draw to each copy in turn, so survivor choice cannot depend on draw history.
- Semantic `Command` addresses an offer ID. Its object preconditions validate live permanent addresses. Replay records the shared offer ID through cold restore, and a native test separately passes the folded hand object to `resolve_action_index`.
- The census iterates the draw history vector and calls `shares_information` directly. Calling `drawn_this_turn` for each entry would scan the same vector again for every visible draw.
- The Scene fixture marks one hand copy as drawn directly. The cold-restore regression covers actual draws through Ancestral Recall.
