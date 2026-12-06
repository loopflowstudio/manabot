"""Synthesis digest for the Scene architecture and program-encoder batch."""

from etude.report import Curve, Include, Matches, Report, Score, markdown_file


def report() -> Report:
    return Report(
        title="Scene Architecture & Program Encoder Digest",
        summary=(
            "We moved Manabot's next-generation policy from flat card tokens to a structured Scene "
            "representation, chose a packed rotary Transformer over a packed GRU for card ability "
            "programs (52.25% head-to-head at u300, +3.52 pp vs native-v4 at equal time, 6× lower "
            "peak VRAM), kept explicit card frames opt-in after they hurt Transformer transfer by "
            "−5.27 pp on Foundations, and cut Scene collection prep 23–27% with chunked readings."
        ),
        tier="digest",
        verdict="promoted",
        tags=("scene", "arch", "tla", "fdn", "digest"),
        sources=(
            "tla_scene_scale",
            "tla_scene_encoder_2x2",
            "tla_scene_throughput",
            "tla_scene_parity",
            "tla_scene_object_stats",
            "scene_mode_binding",
        ),
        revisit=(
            "w160l8 on-policy CUDA BF16 critic parity drift (MTG-744) is fixed, unlocking Inductor compile and wide w384l8 Scene runs",
            "card frame fusion is redesigned or tested at w384+ / multi-set scale where frame priors may help rather than clash with rotary attention",
            "equal-time Scene vs v11 benchmarks run on dedicated (unshared) Blackwell occupancy",
        ),
        score=Score(
            table="plays", value="score", reference=0.5, range=(0.0, 1.0), unit="games"
        ),
        clock="updates",
        include=(
            Include(experiment="tla_scene_scale"),
            Include(experiment="tla_scene_encoder_2x2"),
        ),
        lead=Curve(
            title="Scene Transformer vs packed GRU on TLA (u300)",
            caption=(
                "Rotary Transformer edged packed GRU head-to-head on TLA (52.25% [50.00, 54.49]) "
                "and zero-shot Foundations (52.54%) while avoiding GRU's 13.48 GiB VRAM spike."
            ),
            matches=Matches(tag="encoder-u300"),
        ),
        evals=(
            Curve(
                title="Encoder head-to-head (u300)", matches=Matches(tag="encoder-u300")
            ),
            Curve(
                title="Scene vs native-v4 (u300)", matches=Matches(tag="native-v4-u300")
            ),
        ),
        body=markdown_file("reports/digest_scene_architecture.md"),
    )
