# Questions

Questions raised during planning.

- Collapsed `SetLimited` into `Limited(cards=None)` with decks-first methods (`available(decks, max_cards=None, *, pools=None)`, `legal(decks, *, pools=None)`, `issues(deck, *, pool=None)`), breaking `v0.2.6` positional `(pools, decks)` on `Limited` after verifying `RyanSaxe/jace` does not call `managym.format`.
- Fixed-list formats clip finite offers to the slots left; `Limited` stays unclipped. Hard to change once shipped on 0.2.x.
- `Constructed(include_basics=True)` by default; `SetLimited` always includes basics. Hard to change once shipped.
- No `of_sets`: `set_cards` is first-printing, not set legality. Is a per-set printings table wanted (deferred)?
- The array forms cover the main deck only; sideboard rules live in `issues(Deck)`. Do deck beliefs need sideboard rows?
- `Constructed(..., max_sideboard=...)`: does it accept `None` (no sideboard cap) and `0` (forbids sideboard), and should an upper bound apply?
- `Constructed(cards, include_basics=False)` with a basic land explicitly in `cards`: does it follow `max_copies` unless also in `unlimited`, or stay automatically unlimited?

Implementation choices for review:

- A sideboard cap accepts zero and None. Caps above 1,000 are accepted because the total setup limit applies independently.
- With automatic basics disabled, an explicitly listed basic stays unlimited (CR 100.2a); `include_basics` controls only automatic inclusion. Chosen in realign pass 1 over the earlier max_copies behavior.
- Limited's dict diagnostics now go through the Deck path (codes and wording unchanged, section becomes "main", rules fixtures no longer double-report).
- The compression pass treats the order of returned issues as observable. Named-deck copy violations stay in card-definition order.
- Publication review kept Limited's unsigned input counts and cap arguments. Only a copy offer that exceeds signed int32 raises at the NumPy output boundary.
- Named-deck size checks count every submitted copy. A card-name error can appear alongside a size violation for the same deck.
