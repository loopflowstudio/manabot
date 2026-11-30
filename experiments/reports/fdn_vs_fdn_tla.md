# FDN vs FDN+TLA kickstarted self-play (800 updates on L4) and FDN bug-hunting

**Exploratory.** Compare FDN-only vs joint FDN+TLA self-play (`w160l8`, 800 updates, single paired seed `40902` packed on one two-slot L4, both kickstarted from the standing TLA champion `tla_trophies_colab_500k_v2/w160l8@40902` update 2000) on held-out FDN and TLA trophy deals, and stress-test the 517 FDN cards at scale to surface and file fixes for FDN engine, admission, and training issues.

## Frozen FDN 17Lands PremierDraft corpus

Built with the same pipeline and holdout split rule as TLA (`experiments/tla_corpus.py --expansion FDN --all-trophies`, `experiments/tla_pools.py`, `manabot.pools.held_out_ids` with `SPLIT_RULE = "mtg-282-held-out-v1"`), retaining full main decks and sideboards for closed-decklist play:

- **Source dump:** `https://data.17landscapes.com/analysis_data/game_data/game_data_public.FDN.PremierDraft.csv.gz` (`59,955,163` bytes, `last_modified: Sun, 22 Nov 2026 18:52:17 GMT`, SHA-256 `fcabe5abc61cd46cd355611dd0e1ccff10b428537c630104d7c5e8f1e090fe64`).
- **Population audit:** `791,159` draft/match rows across `135,418` drafts; `16,576` drafts had ≥7 wins; `16,554` satisfied `complete-premier-trophies-v1` (exactly 7 wins, ≤2 observed losses, final win, final match ≤9; `22` anomalous drafts excluded; loss distribution: `1,804` 0-loss, `5,378` 1-loss, `9,372` 2-loss).
- **Card admission:** `276 / 276` main-set FDN booster cards in the 17Lands dump are supported and eligible in `managym` (`517 / 517` cards in `managym.set_cards(["fdn"])` are `eligible`). Ten Foundations **Special Guests (`SPG`)** bonus-sheet cards present in 17Lands PremierDraft pools are not yet defined in `managym`: `Embercleave` (114 appearances), `Goblin Bushwhacker` (80), `Condemn` (71), `Paradise Druid` (58), `Fiend Artisan` (56), `Sphinx's Tutelage` (56), `Temporal Manipulation` (47), `Akroma's Memorial` (47), `Bloom Tender` (39), and `Grim Tutor` (36).
- **Frozen split (`experiments/data/mtg540/pools-v1/corpus.json`):** `10.0%` held out (`1,655` / `16,554`), matching TLA's `873` / `8,732` split ratio. Because split assignment precedes playability filtering, defining the 10 SPG cards later never moves any pool across splits.

| Split | Total FDN trophy pools | Playable FDN pools (`managym`) | Excluded (contains ≥1 SPG card) |
| --- | ---: | ---: | ---: |
| `train` | 14,899 | 14,374 (`96.48%`) | 525 (`3.52%`) |
| `held_out` | 1,655 | 1,584 (`95.71%`) | 71 (`4.29%`) |
| **Total** | **16,554** | **15,958 (`96.40%`)** | **596 (`3.60%`)** |

Native whole-deck admission (`UniformDecks.check()`) passed across all `15,958` playable FDN trophy decks (main deck + sideboard). Reproducing from the retained dump:

```bash
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg540/corpus-v1/games.csv.gz experiments/data/mtg540/corpus-v1/source.json
uv run python -m experiments.tla_corpus experiments/data/mtg540/corpus-v1 --source-dir experiments/data/mtg540/corpus-v1 --expansion FDN --all-trophies
uv run python -m experiments.tla_pools experiments/data/mtg540/corpus-v1/corpus.json experiments/data/mtg540/pools-v1/corpus.json --held-out 1655
```

## Setup and design assumptions

All training and evaluation jobs are declared in [`experiments/fdn_vs_fdn_tla.py`](../fdn_vs_fdn_tla.py).

- **Arms (packed onto one two-slot L4, seed `40902`, `800` updates ≈ `206k` games per arm):**
  - `fdn-only`: `14,374` playable FDN training pools (`UniformDecks`, `uniform-independent-v1`, closed decklists).
  - `fdn-tla`: `14,374` playable FDN + `7,859` playable TLA training pools (`22,233` pools total; `64.65%` FDN / `35.35%` TLA per seat).
- **Teacher & kickstarting:** Frozen TLA champion `tla_trophies_colab_500k_v2/w160l8@40902` update 2000 (`out/policies/00002000-raw.safetensors`, SHA-256 `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37`, `27,688,498` bytes; `89.0%` vs `native-v3`, `66.1%` vs `native-v4` on TLA held-out). Verified compatible with the current 1,209-card catalog via `model_interface`. Linear forward-KL kickstarting (`policy_weight=0.2`, `value_weight=0.0`, `fade_updates=400`, exact zero on updates `401..800`), following `experiments/reports/tla_trophies_kickstart.md`.
- **Recipe & architecture:** Standing `w160l8` TLA trophy stack (`hidden_dim=160`, 8 layers, 8 heads, `focus_film=True`, `stream_norm=True`, `OBSERVATION` v11, `tau_scale=0.1`, `IterationSchedule(steps=2000, reference_steps=10000)`, `streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, float32 CUDA, bucketed shapes, live tokens, raw checkpoints every `100` updates, `GameErrorPolicy(threshold=0.25, window=100, warmup=100, max_game_actions=40_000, recover_capacity=True)`).
- **Budget & machine sizing:** `max_hours=36.0`, `max_usd=10.50` per run (`$21.00` total, within `--max-usd 25`), `max_attempts=6`. Based on `tla_learning_utilization` (2× `w160l8` packed on L4 at `~92 s/update`, `~3.6 GiB` RSS and `~1.5 GiB` VRAM per process), 800 kickstarted updates take ~22 active hours (`~$4.30` total on Colab L4 at `$0.194/hr` or `~$15.20` total on RunPod L4 at `$0.69/hr`) with ample RAM/VRAM headroom.
- **Evaluations (`float32`, `native-v4` heuristic, paired crossed 4-leg deals, owned `mini-r2` at `$0.00`):**
  - Both FDN held-out (deals `54000..54159` over `1,584` playable pools) and TLA held-out (deals `40900..41059` over `873` playable pools):
    - Both arms vs `native-v4` heuristic across `u0..u800` (32 deals = 128 games/point; `160` deals = `640` games at `u800`).
    - `fdn-tla` vs `fdn-only` head-to-head at matched updates `u100..u800` (32 deals; `160` deals = `640` games at `u800`).
    - Both arms vs frozen TLA teacher anchor at `u200, u400, u600, u800` (32 deals; `160` deals = `640` games at `u800`).
    - Frozen TLA teacher vs `native-v4` heuristic anchor on 160 FDN held-out deals and 160 TLA held-out deals.
    - Half-training self-improvement (`u200..u800` vs `u/2`) on 32 FDN held-out deals.

### Assumptions recorded before launch

1. **Model size (`w160l8`, float32):** Uses the standing TLA champion architecture (`w160l8`, matching the teacher) rather than `w64` (which saturates on TLA alone) or experimental `bf16` (still being evaluated separately).
2. **Schedule horizon (`schedule_steps=2000`):** Matches `tla_trophies_colab` and `tla_learning_utilization` so learning-rate/tau decay stays healthy across `u0..u800` and either arm can resume seamlessly past `u800`.
3. **Joint pool weighting (`UniformDecks` concatenation):** `fdn-tla` draws seats independently from all playable FDN + TLA trophy pools (`64.65%` FDN / `35.35%` TLA, including cross-set FDN-vs-TLA games) without adding custom mixture machinery to the training loop.
4. **Kickstart fade (`policy_weight=0.2, fade_updates=400`):** Applies the default recommendation from `tla_trophies_kickstart.md` (linear decay over half the 800-update horizon).
5. **Exploratory single-seed design:** One paired seed (`40902`) per arm cannot separate seed variance; results are directional and paired with FDN bug-hunting rather than cited as a finding.

## Results

*Pending training and evaluation execution (`experiment-run`).*

## FDN bug-hunting and follow-up Tasks

| Category | Failure mode / observation | Status / Follow-up Task |
| --- | --- | --- |
| Deck admission | 10 Foundations Special Guests (`SPG`) bonus-sheet cards absent from `managym` (`596 / 16,554` = `3.60%` of 17Lands FDN PremierDraft trophy pools) | Recorded during corpus audit; track follow-up during `experiment-run` |
