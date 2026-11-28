# Questions

Questions raised during planning.

- Two classes `Constructed` and `SetLimited` over one contract, rather than one `DeckFormat` with factories. Right names?
- Fixed-list formats clip finite offers to the slots left; `Limited` stays unclipped. Hard to change once shipped on 0.2.x.
- `Constructed(include_basics=True)` by default; `SetLimited` always includes basics. Hard to change once shipped.
- No `of_sets`: `set_cards` is first-printing, not set legality. Is a per-set printings table wanted (deferred)?
- The array forms cover the main deck only; sideboard rules live in `issues(Deck)`. Do deck beliefs need sideboard rows?
- `Constructed(..., max_sideboard=...)`: does it accept `None` (no sideboard cap) and `0` (forbids sideboard), and should an upper bound apply?
- `Constructed(cards, include_basics=False)` with a basic land explicitly in `cards`: does it follow `max_copies` unless also in `unlimited`, or stay automatically unlimited?

Implementation choices for review:

- A sideboard cap accepts zero and None. Caps above 1,000 are accepted because the total setup limit applies independently.
- With automatic basics disabled, an explicitly listed basic follows max_copies unless named in unlimited. With automatic basics enabled, the automatically added basics also qualify for an unlimited override.
- Limited's existing dict diagnostics keep their wording and order. The Deck form uses the same section-aware diagnostics as the fixed-list formats.
