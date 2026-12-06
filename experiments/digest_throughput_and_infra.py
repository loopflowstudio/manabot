"""Synthesis digest for training, evaluation, and GPU packing throughput."""

from etude.report import Include, Report, markdown_file


def report() -> Report:
    return Report(
        title="Training, Evaluation & GPU Packing Throughput Digest",
        summary=(
            "Nine systems and throughput studies multiplied Manabot's research velocity: packing "
            "6–8 runs on RunPod L40S (49.5k games/$) and RTX PRO 6000 Blackwell (118.8k games/hr), "
            "adding Inductor torch.compile (1.30–1.75× steady-state), Rust observation prep and "
            "deferred readbacks, native vectorized BF16 evaluation (~28k games/hr on L4, 27k on "
            "M4 Max), Etude's synchronous worker pool, and native-v4 heuristic (82% vs v3 at 4.37 µs)."
        ),
        tier="digest",
        verdict="promoted",
        tags=("perf", "eval", "gpu", "infra", "digest"),
        sources=(
            "gpu_packing_bench",
            "collection_overlap",
            "eval_throughput",
            "eval_precision_profile",
            "tla_compile",
            "tla_teacher_actor_rows",
            "etude_execution",
            "mini_baseline_backends",
            "native_heuristic_v4",
        ),
        revisit=(
            "Etude resource-vector packing replaces fixed slot counts on shared L40S/Blackwell rentals",
            "Scene BF16 critic parity (MTG-744) allows Inductor torch.compile to be turned on for Scene blocks as well as v11",
            "new GPU classes (B200/RTX 5090/L40S spot pricing) shift the games-per-dollar frontier",
        ),
        include=(
            Include(experiment="gpu_packing_bench"),
            Include(experiment="tla_compile"),
        ),
        evals=(),
        body=markdown_file("reports/digest_throughput_and_infra.md"),
    )
