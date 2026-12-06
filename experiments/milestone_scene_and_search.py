"""Era milestone retrospective: Scene Architecture & Imperfect-Information Search."""

from etude.report import Include, Report, markdown_file


def report() -> Report:
    return Report(
        title="Scene Architecture & Imperfect-Information Search",
        summary=(
            "Our December 2026 research wave attacked two limits of flat card-ID policies: "
            "generalizing across unseen Magic sets (Scene) and making stronger tactical decisions "
            "at play time (imperfect-information search + opponent belief models). Rotary "
            "Transformer program encoders beat packed GRUs with 6× lower VRAM and played "
            "recognizable zero-shot Magic on unseen Foundations cards; loosening flat mirror "
            "search beta from 1.0 to 0.02 jumped w384 from 56.2% raw to 68.8% (flat32) and "
            "73.7% (flat224) against native-v4; and live-trained belief models beat full-corpus "
            "EM across every reveal bucket."
        ),
        tier="milestone",
        verdict="promoted",
        tags=("milestone", "scene", "search", "belief", "retrospective"),
        sources=(
            "digest_scene_architecture",
            "digest_search",
            "digest_belief_modeling",
        ),
        revisit=(
            "Scene BF16 critic parity (MTG-744) unlocks wide w384l8 Scene training and Scene vs v11 equal-time benchmarks",
            "closed-decklist belief models are integrated directly into loose-beta flat mirror search",
            "value head calibration improves enough on contested mid-game boards for multi-ply critic trees to beat flat rollouts",
        ),
        include=(
            Include(experiment="search_beta_and_heuristic"),
            Include(experiment="tla_scene_scale"),
        ),
        evals=(),
        body=markdown_file("reports/milestone_scene_and_search.md"),
    )
