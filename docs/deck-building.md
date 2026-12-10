# Deck building and format legality

A pool is the cards a player has to build from. The Limited rules say which
of those cards a deck may use. A build is one deck being made from one pool,
one card at a time:

```python
from manabot import managym

pool = managym.CardPool({"Llanowar Elves": 6})  # The cards available.
limited = managym.format.Limited()               # The rules, for any pool.

build = limited.build(pool)
for _ in range(6):
    build.select("Llanowar Elves")
assert "Llanowar Elves" not in build.available  # All six copies are used.

for _ in range(33):
    build.select("Forest")                      # Basics are not in the pool.
assert not build.can_stop                       # Only 39 cards.

build.select("Forest")
assert build.can_stop                           # A legal 40-card main deck.
assert build.available["Forest"] == 20          # Forty is a minimum; 60 is the cap.
assert build.deck == {"Llanowar Elves": 6, "Forest": 34}
assert limited.issues(build.deck, pool=pool) == []
```

Use `Limited` for Limited decks (passing `pools=` / `pool=` when a player's
pool is known, or `Limited(cards)` for a set's legal card list), and
`Constructed` for a legal list with copy limits. Both check decks before play
using the native rules in `managym/src/format/`.

## The Limited rules

A Limited main deck has at least 40 cards. Every non-basic must come from the
pool, at no more than its pool count. There is no four-copy limit. Basic lands
are unlimited by the pool, but must still be cards supported by the installed
world; `limited.basic_cards()` lists them. Pool and deck counts must be
positive integers; omit an absent card instead of supplying a zero count.
Unknown names, tokens and rules fixtures are not pool cards or deck entries.

`CardPool` holds only names and counts, and `Limited` holds only the rules;
neither changes while a deck is built. Constructing a `CardPool` with an
unsupported card or a malformed count raises `ValueError` naming the card.
`limited.issues(deck, pool=pool)` returns the construction issues of a finished
deck, an empty list when it is legal. It accepts a `dict[str, int]` main deck
or a `managym.Deck`. A dictionary gives the same issues as a `Deck` with an
empty sideboard. Non-basic counts combine main deck and sideboard against
the pool while the 40-card minimum applies to the main deck.
It applies no size cap beyond the 1,000-card total setup limit.
Dictionary keys must be card names and counts must be non-negative
integers. A zero count produces a `count` issue.

## Selecting cards and stopping

`limited.build(pool)` starts an empty deck. `build.select(card)` adds one
copy and commits it; there is no unselect. Cards may be selected in any order.
`build.available` maps each card that can still be selected to the copies
that can still be added, and `build.can_stop` is true exactly when the current
deck passes the Limited rules. Reaching 40 does not stop the build; the
caller decides when to stop. `build.deck` returns the deck so far as names
and counts.

Selecting a card absent from `available` raises `ValueError` and leaves the
build unchanged. Correct the caller rather than clipping counts or skipping
cards silently.

A build has a size cap, 60 by default: `limited.build(pool, max_cards=...)`,
never below 40. At the cap `available` is empty, and a legal deck can still
stop. The cap bounds a building episode; it is neither a Limited rule nor a
fact about the pool, so `issues` may accept a deck larger than a build's cap.

## Rules as arrays

Learned and search-based builders work on many decks at once. The same rules
are available as NumPy arrays over the engine's card axis: index `i` is
`card_def_id` `i`, the `i`-th entry of `managym.card_definitions_json()`, with
`managym.CARD_DEFINITION_COUNT` entries. This is the index the policy's card
embedding already uses.

```python
import json

import numpy as np
from manabot import managym

limited = managym.format.Limited()
names = [d["name"] for d in json.loads(managym.card_definitions_json())]
elves, forest = names.index("Llanowar Elves"), names.index("Forest")

pools = np.zeros((2, managym.CARD_DEFINITION_COUNT), dtype=np.int32)
pools[:, elves] = [9, 6]
decks = np.zeros_like(pools)
decks[0, forest] = 34                       # Deck 0: 34 Forests.
decks[1, elves], decks[1, forest] = 6, 34   # Deck 1: the deck built above.

available, can_stop = limited.available(decks, max_cards=40, pools=pools)
print(available[:, elves], available[:, forest], can_stop)
print(limited.legal(decks, pools=pools), limited.min_cards)
```

```text
[6 0] [6 0] [False  True]
[False  True] 40
```

| Call or field | Shape | Meaning |
| --- | --- | --- |
| `limited.min_cards` | int | The 40-card minimum |
| `limited.basics` | bool `[cards]` | Cards the pool does not limit |
| `pool.counts` | int `[cards]` | A `CardPool`'s counts; `managym.CardPool.from_counts(counts)` makes one |
| `limited.available(decks, max_cards=None, *, pools=None)` | int `[n, cards]`, bool `[n]` | Copies that can still be added, and whether each deck can stop |
| `limited.legal(decks, *, pools=None)` | bool `[n]` | Whether each deck passes the Limited rules, with no cap |

Pass the deck first in new code. The pool-first positional calls from 0.2.6
still work and emit a `DeprecationWarning` through the 0.2.x line.

`pools` and `decks` are integer arrays of shape `[n, cards]` with counts in
`0..=4_294_967_295`. A single `[cards]` row is not broadcast. For a non-basic,
`Limited.available` returns the remaining pool copies up to the slots left
under the cap. For a basic, it returns the slots left. A deck at the cap has no
copies available. The legal-pick mask is `available > 0`, so a builder masks its
logits with that and reads `can_stop` for its stop action. `legal` matches
`limited.issues(...) == []` and `can_stop` matches `legal`, row by row.

`available` takes decks a build could have reached: each non-basic within its
pool count, only pool cards and basics, and no more than `max_cards` cards.
Any other row, a negative count, a mismatched shape or a card axis of the
wrong length raises `ValueError`. Count errors identify the row. `legal` accepts
counts in the same range and reports an illegal deck as `False`. A pool row, and
`CardPool.from_counts`, may not hold tokens, rules fixtures or other cards
the world does not support; both forms raise `ValueError`, as the name form
does.

For admitted pools and reachable decks, a GPU builder can reproduce native offers with
`where(limited.basics, slots_left, minimum(pools - decks, slots_left))`.
`limited.basics` identifies the cards exempt from pool counts.
`build.available` and `build.can_stop` read one row of `limited.available`.
managym returns NumPy arrays and never imports torch.

Native world admission still applies when starting a game with the resulting
deck. Construction legality does not establish checkpoint compatibility or
playing strength. Ordinary custom-game setup retains its existing construction
rules; selecting a format rule is explicit.

## Constructed and set-level Limited

A four-copy Constructed format and a set-level Limited format can use the
same legal card list. With one slot left under the build cap, either format
offers at most one copy of each card.

```python
import json

import numpy as np
import managym
from managym.format import Constructed, Limited

names = [d["name"] for d in json.loads(managym.card_definitions_json())]
elves, forest, growth = map(names.index, ["Llanowar Elves", "Forest", "Giant Growth"])
cards = ["Llanowar Elves", "Lightning Bolt"]

constructed = Constructed(cards)
decks = np.zeros((3, managym.CARD_DEFINITION_COUNT), dtype=np.int32)
decks[0, elves] = 3
decks[1, elves], decks[1, forest] = 4, 56
decks[2, forest] = 59

copies, can_stop = constructed.available(decks)  # max_cards defaults to 60
print(copies[:, elves], copies[:, forest], can_stop)
print(constructed.legal(decks))

ok = managym.Deck({"Llanowar Elves": 4, "Forest": 56}, {"Lightning Bolt": 4})
over = managym.Deck({"Llanowar Elves": 3, "Forest": 57}, {"Llanowar Elves": 2})
print(constructed.issues(ok))
print([(i.code, i.card_name, i.section) for i in constructed.issues(over)])

set_limited = Limited(cards)
copies, can_stop = set_limited.available(np.zeros((1, len(names)), dtype=np.int32))
print(copies[0, elves], copies[0, forest], copies[0, growth], can_stop[0])
```

```text
[1 0 1] [57  0  1] [False  True False]
[False  True False]
[]
[('copy_limit', 'Llanowar Elves', None)]
60 60 0 False
```

### Constructing a format

`Constructed(cards)` defaults to a 60-card minimum, four copies per card,
and a 15-card sideboard. Set `min_cards` between 1 and 1,000 and
`max_copies` between 1 and 2,147,483,647 (use 1 for Singleton).
`max_sideboard` accepts a non-negative cap. Zero forbids sideboards and
`None` removes the format cap.
Basic lands are automatically legal and unlimited. Set `include_basics=False`
to forbid them. Listing a basic in `cards` with that option raises
`ValueError`. If *Hare Apparent* is legal, its printed ability allows any
number across the main deck and sideboard, including in Singleton. Deck and
sideboard size limits still apply. Pass additional legal names in `unlimited`
to exempt them from `max_copies`.

`Limited(cards)` requires at least 40 main-deck cards, includes all supported
basics, and has no copy limit or sideboard cap. Omitting `pools` / `pool` uses
the set's legal card list directly; passing `pools=` / `pool=` also checks
against that pool. Each non-basic, including *Hare Apparent*, uses a copy
from the pool. `available`, `legal`, `issues`, and `build` raise
`ValueError` if a supplied pool contains a card outside the format's list.
For unscoped `Limited()`, `available` and `legal` require `pools=`, and
`issues` requires `pool=`. Its `cards` and `unlimited` masks both contain
all world-eligible cards. Both constructors accept an empty list, duplicate
entries, or lists larger than 1,000 cards. Each name must resolve to an
eligible world definition. An invalid name raises `ValueError` identifying
the card. Pass card names in a sequence, even for a single card.

Pass the host set code to `Limited.of_boosters` to include its indexed bonus
sheets. For collated sets (`fdn`, `tla`, `fra`, `vow`, `hob`, `fin`),
`Limited.of_boosters` reads booster membership from the set's checked-in
collation and returns the admitted cards in it. For example, `["fra"]` includes
all 285 Reality Fracture cards and 10 Special Guests (295 total), `["fdn"]`
includes 276 Foundations Play Booster cards and 10 Special Guests (286 total),
`["tla"]` includes the 61 TLE Source Material cards (347 total), and `["hob"]`
includes all 193 Hobbit Play Booster cards. Uncollated sets use booster
membership from the printing records. For example, `["stx"]` includes supported
Mystical Archive cards. [Printing records](../managym/cards/src/printings/)

Standalone `spg` and unindexed sets such as `sos`, `msh`, `tmt`, and `trk`
raise `ValueError`. Use `Limited(cards)` with a verified card list for those
environments. See the [booster membership rules](../scripts/cards/limited_sheets.py).

`Constructed.of_sets` uses all supported printings in the listed sets,
including reprints such as *Lightning Strike* in TLA. It takes the same
construction options as `Constructed`, and excludes all basic lands when
`include_basics=False`.

Pass lowercase set codes. Both factories raise `ValueError` for an empty
sequence or a code outside their index. For an exact draft or sealed pool,
also pass `pools=` or `pool=` to the format's methods.

```python
tla_limited = Limited.of_boosters(["tla"])
fra_limited = Limited.of_boosters(["fra"])
tla_constructed = Constructed.of_sets(["tla"], max_copies=1)
assert tla_limited.issues({"Force of Negation": 1, "Island": 39}) == []
assert fra_limited.issues({"Necrodominance": 1, "Swamp": 39}) == []
assert tla_constructed.issues({"Lightning Strike": 1, "Mountain": 59}) == []
```

`managym.set_cards(["tla"])` returns the matching world pool records,
including the original key and Scryfall ID for each definition.

### Shared contract

| Call or field | Shape / type | Meaning |
| --- | --- | --- |
| `fmt.cards` | bool `[cards]` | Cards legal to play in this format |
| `fmt.unlimited` | bool `[cards]` | Legal cards with no format copy limit (equal to `cards` on `Limited`) |
| `fmt.basics` | bool `[cards]` | Basic lands supported by the world, including basics excluded by the format |
| `fmt.min_cards` | int | Minimum main-deck size |
| `fmt.max_copies` | int \| None | Default copy limit before card-specific exceptions, or `None` for Limited |
| `fmt.max_sideboard` | int \| None | Sideboard size cap, or `None` for uncapped |
| `fmt.available(decks, max_cards=None)` | int32 `[n, cards]`, bool `[n]` | Copies that can still be added to each main deck, and whether it can stop |
| `fmt.legal(decks)` | bool `[n]` | Whether each main deck passes the format rules, with no build cap |
| `fmt.issues(deck)` | `list[DeckIssue]` | Construction issues for a `dict[str, int]` main deck or a `managym.Deck` |
| `fmt.basic_cards()` | `list[str]` | Names of the installed world's basic lands |

### Clipped offers, errors and GPU masking

`available` and `legal` take integer main-deck arrays with counts in
`0..=4_294_967_295`. The build cap defaults to `max(fmt.min_cards, 60)`.
It must be in `fmt.min_cards..=1000`, including for an empty batch.

For a reachable deck, `available` clips each offer to the remaining slots.
Use `fmt.unlimited` for cards exempt from `fmt.max_copies`. In pool-based
Limited, use `fmt.basics` for the exemption mask and the pool remainder for
other cards. The singleton dimension in `slots_left` broadcasts the remaining
slots across each row.

```python
max_cards = 60
slots_left = max_cards - decks.sum(axis=1, keepdims=True)
for fmt in (constructed, set_limited):
    limit = fmt.max_copies or 0
    finite = np.minimum(limit - decks, slots_left)
    copies = np.where(fmt.unlimited, slots_left, np.where(fmt.cards, finite, 0))
    np.testing.assert_array_equal(copies, fmt.available(decks, max_cards)[0])
```

Malformed arrays raise `ValueError`. For valid arrays, `available` also
raises if a row exceeds a copy limit or the build cap, or contains an
ineligible card. Row-specific errors identify the row. `legal` returns
`False` for an illegal deck and ignores the build cap.

### Full-deck validation with `issues`

`issues` treats a dictionary as a main deck with an empty sideboard.
It returns an empty list exactly when the deck is legal. Pass a `managym.Deck`
to check sideboard eligibility and size, and to count copies across both
sections (CR 100.4a).

| Code | Meaning |
| --- | --- |
| `format_card` | Card is supported by the world but not legal in this format |
| `copy_limit` | Total copies exceed the applicable limit for the card. If both sections contain the card, `section` is `None`. Otherwise it names the section holding the card. |
| `format` | Main deck below `min_cards`, sideboard above `max_sideboard`, or total cards over the 1,000-card setup limit |
| `unknown`, `ambiguous`, `unsupported`, `count` | World admission errors (reported once, without also emitting `format_card`) |

## Opening booster packs

`managym.format.BoosterCollation` opens deterministic, realistic booster packs
and sealed pools from checked-in per-set collation tables (Play Boosters and
Draft Boosters, paper and MTG Arena), producing `CardPool` values ready for
`Limited.build` and `Limited.available`:

```python
from managym.format import BoosterCollation, Limited

col = BoosterCollation.of_set("tla", arena=True)
packs = col.open_packs(seed=7, count=24)      # 8 seats × 3 rounds
sealed = col.open_sealed(seed=7)              # 6 packs merged into one CardPool
build = Limited.of_boosters(["tla"]).build(sealed)

print(col.set, col.arena, col.pack_size, bool(col.cards[sealed.counts > 0].all()))
print(len(packs), [sum(p.cards.values()) for p in packs[:3]], sum(sealed.cards.values()))
print([q.cards for q in packs[:6]] == [q.cards for q in col.open_packs(seed=7, count=6)])
print(BoosterCollation.of_set("vow").pack_size, BoosterCollation.of_set("vow", arena=True).pack_size)
```

```text
tla True 14 True
24 [14, 14, 14] 84
True
15 14
```

| Call or field | Type | Meaning |
| --- | --- | --- |
| `BoosterCollation.sets()` | `list[str]` | Sorted set codes `of_set` opens (every card authored) |
| `BoosterCollation.of_set(set_code, *, arena=False)` | `BoosterCollation` | Paper (`arena=False`) or Arena (`arena=True`) booster collation for one lowercase set code |
| `col.set` | `str` | Lowercase set code |
| `col.arena` | `bool` | Whether this instance opens Arena packs (`True`) or paper packs (`False`) |
| `col.pack_size` | `int` | Cards in each opened pack (14 for Play Boosters and Arena `vow`; 15 for paper `vow`) |
| `col.cards` | bool `[cards]` | Cards this booster can produce over the engine's `card_def_id` axis |
| `col.open_packs(seed, count)` | `list[CardPool]` | Open `count` independent packs; pack `i` depends only on `(seed, i)` |
| `col.open_sealed(seed, packs=6)` | `CardPool` | Open `packs` packs and merge their counts into one pool |

### Paper vs. Arena, weighting, and determinism

- **Paper vs. Arena:** `arena=False` (the default) uses the set's paper Play
  or Draft Booster table; `arena=True` uses its MTG Arena table. The two can
  differ in pack size (`vow` is 15 cards on paper vs. 14 on Arena), bonus-sheet
  membership, wildcard and foil-replacement rarity weights, or common color
  balance. Sets whose paper and Arena tables collapse identically (`fra`, `hob`)
  produce identical packs for either flag.
- **Weights, bonus sheets, and foils:** Each pack samples a booster variant by
  weight, then samples each sheet by card weight (handling `fixed` paired sheets
  such as `fra`'s character pairs and five-color common balance where active).
  On color-balanced common sheets, colorless, monocolor, and multicolor cards
  keep their sheet rates. Colorless and multicolor draws are chosen by weight
  first, then monocolor draws fill in missing colors. This covers all five
  colors when there's room, and at least as many distinct colors as colored
  slots on tighter draws (such as 5-common Special Guests packs). Foil and
  foil-land sheets are sampled at their real weights so extra rares, mythics,
  and wildcards from foil slots occur at real rates. All cards are emitted as
  ordinary cards in `CardPool` without a foil flag.
- **Per-pack streams:** Pack `i` is drawn from its own RNG stream keyed by
  `(seed, i)`. Extending a pod (`open_packs(seed, 24)` vs.
  `open_packs(seed, 6)`) preserves earlier packs without reshuffling, and
  `open_sealed(seed, packs)` equals the sum of `open_packs(seed, packs)`.
- **Format alignment:** For every collated set, `Limited.of_boosters([set_code])`
  reads booster membership from the collation, so any pool opened by
  `BoosterCollation.of_set(set_code)` is legal under `Limited.of_boosters([set_code])`
  (including `hob`).

### Incomplete sets and errors

Pass a lowercase set code and a non-negative 64-bit integer `seed`.

- An unknown set code raises `ValueError`.
- A checked-in set whose collation still includes unadmitted cards (such as
  `fin` before its remaining cards are authored) is absent from
  `BoosterCollation.sets()`, and `BoosterCollation.of_set("fin")` raises
  `ValueError` naming the missing count and sample card names rather than
  dropping cards silently. `Limited.of_boosters(["fin"])` still accepts the
  set's admitted cards.
- `open_packs` accepts `count` from 0 to 100,000 (`ValueError` above that; a
  negative `seed` or `count` raises `OverflowError`). `open_sealed` requires `packs >= 1` and
  `packs * pack_size <= 1_000` (the setup card limit), raising `ValueError`
  otherwise.

Maintainer workflows for regenerating collation tables from a pinned MTGJSON v5
snapshot and validating Arena distributions against 17Lands live in
[Booster collation](../managym/cards/tests/cards/README.md#booster-collation).

## Limited pool corpora

The Torch-free `manabot.recipes.limited_pools` registry exposes nine frozen
17Lands trophy pool corpora (`FDN`, `VOW`, `FRA`, `TLA`, `FIN`, `TMT`, `MSH`,
`HOB`, and `SPM`), each with a fixed 90/10 train/held-out split. Restore a
corpus from the repository root:

```sh
uv run --extra artifacts python -m manabot.data fetch \
    experiments/data/hob/pools-v1/corpus.json
```

Load its splits, check legality against the set's Limited format, and filter to
pools the installed engine can play:

```python
from manabot import managym
from manabot.recipes.limited_pools import (
    POPULATIONS,
    deck,
    limited_format,
    playable_population_pools,
    read_population_pools,
)

print(POPULATIONS)
# ('FDN', 'VOW', 'FRA', 'TLA', 'FIN', 'TMT', 'MSH', 'HOB', 'SPM')

all_held = read_population_pools("HOB", "held_out")
held = playable_population_pools("HOB", "held_out")
train = playable_population_pools("HOB", "train")
fmt = limited_format("HOB")
assert all(
    fmt.issues(deck(pool).main, pool=managym.CardPool(pool.cards)) == []
    for pool in held[:16]
)
print(f"HOB: train={len(train)} held_out={len(held)}/{len(all_held)} playable")
```

```text
HOB: train=4833 held_out=536/536 playable
```

| Population | 17Lands source | Manifest path | `limited_format()` card pool |
| --- | --- | --- | --- |
| `FDN` | `FDN.PremierDraft` | `experiments/data/mtg540/pools-v1/corpus.json` | `Limited.of_boosters(["fdn"])` |
| `VOW` | `VOW.PremierDraft` | `experiments/data/vow/pools-v1/corpus.json` | `Limited.of_boosters(["vow"])` |
| `FRA` | `FRA.PremierDraft` | `experiments/data/fra/pools-v1/corpus.json` | `Limited.of_boosters(["fra"])` |
| `TLA` | `TLA.PremierDraft` | `experiments/data/mtg409/pools-v2/corpus.json` | `Limited.of_boosters(["tla"])` |
| `FIN` | `FIN.PremierDraft` | `experiments/data/fin/pools-v1/corpus.json` | `Limited.of_boosters(["fin"])` |
| `TMT` | `TMT.PremierDraft` (`Bespoke B?` → `Bespoke Bō`) | `experiments/data/tmt/pools-v1/corpus.json` | `Limited.of_boosters(["tmt"])` |
| `MSH` | `MSH.PremierDraft` | `experiments/data/msh/pools-v1/corpus.json` | eligible cards in `set_cards(["msh", "mar"])` |
| `HOB` | `HOB.PremierDraft` | `experiments/data/hob/pools-v1/corpus.json` | `Limited.of_boosters(["hob"])` |
| `SPM` | `OM1.PickTwoDraft` (Arena reskin mapped to `SPM`) | `experiments/data/spm/pools-v1/corpus.json` | eligible cards in `set_cards(["spm", "mar"])` |

Notes on specific populations:

- **`MSH` and `SPM` formats:** Neither set has a booster collation table yet, so
  `limited_format()` builds `managym.format.Limited` from eligible card entries
  in `managym.set_cards([set_code, "mar"])` so supported Marvel Universe (`MAR`)
  bonus-sheet cards appearing in real trophy decks stay legal.
- **`SPM` selection strength:** Arena runs *Spider-Man* as the `OM1`
  `PickTwoDraft` reskin, where trophies end at 4 wins (`<= 1` loss, `<= 5`
  matches) rather than 7 Premier wins. Do not read `SPM` and PremierDraft
  populations as equally filtered.
- **Registry helpers:** `corpus_input(pop)` returns the manifest-pinned
  `etude.spec.Input` and `corpus_path(pop)` resolves under `ETUDE_INPUTS_DIR`
  when set (otherwise the checkout path). `deck(pool)` constructs a
  `managym.Deck` with the human main deck and remaining pool cards as sideboard,
  and `unsupported_pool_cards(pool)` lists any card names the installed engine
  cannot play. Unknown population keys raise `KeyError`; missing files raise
  `FileNotFoundError`; manifest SHA-256 mismatches raise `ValueError`.

Each `PoolCorpus` is plain source data (`manabot.pools` imports nothing from the
engine or training, the file has no world field, and loading never downloads a
fresh 17Lands dump or launches training). Each `Pool` has:

| Field | Meaning |
| --- | --- |
| `id` | The 17Lands draft id |
| `cards` | Main deck plus sideboard, basic lands removed, repeated names counted together |
| `human_build` | The human's main deck, including its basics |
| `split` | `"train"` or `"held_out"` |

The human build is from the draft's trophy win (seventh win in `PremierDraft`,
fourth win in `PickTwoDraft`); provenance records which of the player's builds
that was. A 41-card human build stays 41 cards. Pool cards not in the human
build remain available outside its main deck. Two drafts with identical lists
remain two pools.

Every corpus retains **all** trophy drafts, including drafts containing
unauthored bonus-sheet cards (`FCA`, `MAR`, `OMB`). `read_population_pools(pop,
split)` returns the whole split in digest-verified corpus order with stable
positions. `playable_population_pools(pop, split)` filters to pools with no
`unsupported_pool_cards(pool)`; its positions shift whenever missing cards are
authored, while split membership never moves. **Use `pool.id` as the only
identity stable across engine changes, and state the playable pool count with
any result measured on a partially supported set (`FIN`, `MSH`, `SPM`).** A
run's own population is frozen in its record.

Each split ranks all drafts in the corpus by SHA256 of
`mtg-282-held-out-v1:<id>`, with the id as the tie-breaker, and holds out the
first `held_out_count` (`len(trophies) // 10` for all complete corpora; the
earlier 1,000-draft TLA pilot at `experiments/data/mtg282/pools-v2/corpus.json`
holds out 100). Consumers load that saved split rather than re-splitting at
runtime. Training draws from `"train"` pools; to evaluate a builder, play its
deck against the human build of the **same held-out pool** with a fixed
reference pilot, and evaluate pilot changes separately on fixed trophy lists.

To play human builds in self-play, name each deck by its pool:

```python
from manabot.training.decks import UniformDecks

population = UniformDecks(
    decks=tuple(managym.Deck(p.human_build) for p in train),
    entry_ids=tuple(p.id for p in train),
)
```

Add `decklists="closed"` to train without either player knowing the other's
list, or `decklists="mixed"` for a seeded 50/50 per-game draw; the default is open
([closed training](../manabot/README.md#closed-decklists)).

Limited games outgrow the default observation capacities; a run on these decks
stops with a typed capacity error within its first few dozen games. Copy
`OBSERVATION` and the `game_errors` policy (with `recover_capacity=True`) of
[`experiments/tla_frontier.py`](../experiments/tla_frontier.py).

### Deriving and publishing

To fetch and freeze a new 17Lands trophy corpus (`corpus-v1`), then derive its
90/10 `PoolCorpus` (`pools-v1`):

```sh
uv run python -m experiments.tla_corpus experiments/data/hob/corpus-v1 \
    --expansion HOB --all-trophies
uv run python -m experiments.tla_pools \
    experiments/data/hob/corpus-v1/corpus.json \
    experiments/data/hob/pools-v1/corpus.json \
    --held-out 536
```

`experiments.tla_corpus` supports `--event-type PremierDraft` (default: 7 wins,
at most 2 losses and 9 matches) and `--event-type PickTwoDraft` (4 wins, at most
1 loss and 5 matches, as used for Arena's `OM1` → `SPM` reskin). For Bo1 draw
rematches (`game_number > 1`), it retains one `GameEvidence` per `match_number`
from that match's highest `game_number` while still rejecting duplicate
`(match_number, game_number)` rows.

When a 17Lands dump needs card-name aliases (such as `TMT`'s `Bespoke B?` →
`Bespoke Bō` encoding fix or `OM1` → `SPM` reskin names), place `name_map.json`
(`{"source name": "canonical name"}`) in the source directory beside
`source.json` and `games.csv.gz`. The CLI loads `name_map.json` automatically
whenever it is present (including during offline rebuilds via `--source-dir`),
and fails before scanning rows if two CSV columns collide on one canonical name
or if any map key is absent from the CSV's `deck_`/`sideboard_` headers.

`experiments.tla_pools` reparses the source decklists and saves every trophy,
its split, and source provenance (digests, attribution, and license). A
malformed list fails derivation with its draft, line, and reason; unknown card
names are kept as recorded so playability remains a consumer filter. Neither
command overwrites an existing output file—choose a new versioned directory.

Publish derived corpora (including retained `source.json`, `games.csv.gz`,
optional `name_map.json`, and `pools-v1/corpus.json`) to the artifact store:

```sh
doppler run -p manabot -c prd -- uv run --extra artifacts python -m manabot.data publish \
    experiments/data/hob
```

Commit `experiments/data.manifest.json`, keeping the corpus bytes in the
artifact store rather than tracking them in Git. Fetching uses that manifest
and checks the restored bytes' digest; it requires artifact-store access or an
existing local cache. If a local file differs, preserve it separately and
restore the frozen file; do not edit the manifest to bless different bytes.
`PoolCorpus.read` checks that every pool has a valid split matching the hash
ranking and that its human build uses only its pool's cards plus basics.
