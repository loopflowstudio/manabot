# Scene Architecture & Program Encoder Digest

Flat card-ID tokens (`v11`) learn TLA Limited fast, but every unseen card from a new Magic set starts as a blank embedding. **Scene** replaces flat card rows with a structured board graph plus a **program encoder** that reads each card's compiled rules behavior directly. Across six experiments in early December 2026, we tested whether Scene scales cleanly, how to encode card programs, whether explicit card-frame features help unseen-set transfer, and how to keep Scene fast in CUDA BF16.

## What this batch settled

| Question | Outcome | Key evidence |
| --- | --- | --- |
| **Program encoder: Transformer vs packed GRU** | **Promoted (Transformer)** | `tla_scene_scale`: **52.25%** [50.00, 54.49] head-to-head at u300 across all 4 seed pairings, **2.1–2.2 GiB** reserved VRAM vs GRU's **13.48 GiB** spike. `tla_scene_encoder_2x2` (modernized rotary Transformer, frames off): **51.76%** [48.44, 54.88] on TLA u300, **52.54%** [49.02, 56.05] zero-shot on FDN, **+3.52 pp** [−0.20, +7.43] vs `native-v4` at equal time, within 4.5% of GRU step speed (`1.24–1.61 GiB` VRAM, `$5.31` total for all 8 Blackwell runs). |
| **Explicit card frames (`card_frames=True`)** | **Kept opt-in (off by default)** | Hurt both encoders at equal time (`46.68%` GRU, `47.46%` Transformer vs frames off) and created a sharp negative interaction with the Transformer on unseen Foundations decks (**−5.27 pp** [−9.18, −1.56] vs GRU with frames on; **−7.81 pp** on TLA seed 73701), even though frames helped the GRU alone (+4.30 pp on FDN). |
| **Span pooling in token order** | **Promoted** | Exact span-sum reproducibility with `2.38e-7` max CUDA BF16 critic delta after Adam (`tla_scene_scale`). |
| **Chunked numeric readings** | **Promoted** | Cut L4 Scene collection prep **23–27%** across all six width/batch cells (`tla_scene_throughput`). |
| **Inductor compile, chunked GRU, explicit log-bias, direct key packing** | **Rejected** | All four failed strict collection-to-learner BF16 or FP32 gradient parity gates (`0.0029–0.0156` critic drift vs `0.002` bound) before timing could even be trusted (`tla_scene_throughput`). |
| **Scene v1 parity & mode/object stats** | **Diagnostic complete** | Verified Scene's writer/object graph semantics, mode-binding correctness, and object-count distributions across real TLA games (`tla_scene_parity`, `tla_scene_object_stats`, `scene_mode_binding`). |

## Beyond the numbers: how generalization and behavior changed

The big surprise wasn't TLA strength—at 300 updates, all four Scene `w160l8` arms still trailed `native-v4` (`18–24%`) and mature `v11` checkpoints. The surprise was **zero-shot transfer to Foundations (FDN)**, a set whose cards were completely absent from training:

- Both encoders immediately played recognizable Magic on unseen Foundations cards (`22–27%` vs `native-v4`, actually *higher* than their TLA win rate at u300!), proving the program encoder genuinely reads rules semantics rather than memorizing printing IDs.
- **Frames helped the GRU but hurt the Transformer.** The GRU benefited from explicit frame priors (+4.30 pp on FDN), while the rotary Transformer performed best *without* them—suggesting rotary self-attention already extracts structural layout from raw program spans and that bolted-on frame tokens interfered with attention routing.

## Why things worked (and what broke)

- **Why the packed GRU spiked to 13.48 GiB VRAM:** Variable-length card programs forced large packed recurrence buffers during backward passes at `w160l8`, tripping the 11 GiB guard on seed `40902` and blocking wider `w384l8` runs. The rotary Transformer runs in parallel with predictable `1.24–2.2 GiB` memory and comparable speed (`1.045×` warm s/update).
- **Why BF16 throughput shortcuts kept failing parity:** Turning off cuDNN TF32 cured the GRU's warm-vs-full printing cache drift (`< 1.2e-7`), but at `w160l8` and `w384l4`, tiny `1.19e-7` printing-vector differences still amplified through BF16 board attention and `value_node` projections up to `0.004–0.0156`. Until that amplification is solved cleanly in `MTG-744`, compiling or fusing Scene blocks masks real on-policy drift.

## Recommendations going forward

1. **Keep rotary Transformer + `card_frames=False` as the Scene default** for all new `SceneConfig` runs, with chunked readings enabled.
2. **Fix `w160l8+` BF16 critic parity (`MTG-744`) before scaling Scene to `w384l8` or re-testing `torch.compile`** on Scene blocks.
3. **Run dedicated-occupancy equal-time Scene vs `v11` comparisons** at longer horizons (`u800–u2000`) once BF16 critic parity is sealed, because 300 updates on a shared GPU only tells us early slope, not Scene's ceiling.
