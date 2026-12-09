Read when the change touches coverage research snapshots (`.lf/wave/coverage/research/`): roadmaps, cube ledgers, the Arena TSV or their `tools/`.

# Coverage research snapshots

A snapshot is used by reading it and by reproducing it. Do both.

## Reproduce from the published inputs

Download the inputs the snapshot's `inventory.md` links into an ignored
directory such as `.runs/qa-fresh/` and compare their SHA-256 with the
published hashes. Scryfall's dated `data.scryfall.io` files stay available;
CubeCobra's `cube/api/cubelist/<id>` returns the live list, so a later list
edit legitimately changes its hash.

`catalog.json` needs the engine extension. A fresh worktree has none, and
`uv run` in a checkout without `.venv` creates one and starts a full release
engine build: do not run the export from another checkout. Instead borrow a
built `_managym.cpython-313-darwin.so` from a sibling worktree whose
`managym/cards/data` and `managym/cards/src` trees match the snapshot commit:

```sh
mkdir -p .runs/pkg && cp -R managym .runs/pkg/managym && rm -rf .runs/pkg/managym/target
cp ../<built-worktree>/managym/_managym.cpython-313-darwin.so .runs/pkg/managym/
cd .runs   # not the repo root: its managym/ would shadow PYTHONPATH
PYTHONPATH=pkg uv run --no-project --python 3.13 --with numpy python -c \
  'import managym; print(managym.world_identity()["card_digest"])'
```

Accept it only when the card digest equals the one `inventory.md` records,
then run the export the inventory gives. Compare the pool and the listed
sets with the original capture. Key order and unused extra sets can differ.

Run the verifier on that directory and on the captured inputs. Both runs
must exit 0. In a disposable copy of the checkout, change a roadmap table
count and run the verifier again. Restore the count and repeat with one
Arena TSV row. Each run should exit nonzero and identify the discrepancy.

## Read it

- Every `loopflow://…/task/MTG-n` link: `lf task status MTG-n --json`
  (`.task.state`, `.task.title`) and compare with what the prose claims.
- External links: `curl -L -A 'Mozilla/5.0' -w '%{http_code}'`, one second
  apart. The verifier checks local links only. Wizards article slugs drift;
  search the site for the article title to find the current address.

## Check only the local links

When a change touches files the verifier's link pass reads (the snapshot's
markdown, the Wave's `GOAL.md`) but no data, run `verify_links` alone. The
tools need Python 3.10+ (`typing.NotRequired`) and nothing else; run them with
`uv run --no-project --python 3.13` so no engine build starts:

```sh
D=$PWD/.lf/wave/coverage/research/coverage-2026-12
uv run --no-project --python 3.13 python -I -B -c "
import sys; sys.path.insert(0, '$D/tools')
import verify_roadmap as v
v.verify_links(open('$D/roadmap.md').read())"
```

For a negative control, mirror the root under `.runs/`: symlink every
top-level entry and `.lf/` child except `wave/coverage`, copy that, then break
one link in the copy. A plain copy of the Wave fails on its repo-relative
`../../../../../managym/` links before reaching yours.
