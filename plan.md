# MTG-677 search sweep

The publication and ship review use [the search plan](../../scratch/search-sweep-plan.md), [the review tour](../../scratch/search-sweep-tour.yaml), and [the experiment report](../../experiments/reports/search_sweep.md).

The published description needs the CUDA results as well as the rollout controls. At the 1,000-rollout, depth-40 budget, width-64 CUDA compaction took 3.77–4.18 s on L4, versus 20.87–24.93 s padded, with all 120,080 traced Command indices matching. The bf16 champion took 6.99–8.48 s on compact full frontiers. The champion comparison at a shared 256-row cap sampled the same root offers and differed on 476 of 120,080 Command indices. These are single-decision bench timings. The arena strength trial used Quick's budget and preceded shared signed-value clipping. The paired gain was 8.3 percentage points with a 95% interval from −6.3 to +25.0. Link the current [sweep report](https://github.com/loopflowstudio/manabot/blob/ade0ca784cb9d50dcdca54805d601b8ce415c1c0/experiments/reports/search_sweep.md).

One forward covers each frontier up to 1,024 rows. Academy requires **Open** decklists. In Replay, **Search detail** shows which offers were searched and the completed rollout count. Locked Play-runtime p95 was 0.260 s for Quick and 1.777 s for Thorough on the four searched positions on M4 Max with the hosted width-64 checkpoint.
