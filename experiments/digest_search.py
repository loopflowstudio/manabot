"""Synthesis digest for the imperfect-information search batch."""

from etude.report import Include, Matches, Matrix, Ranking, Report, Score, markdown_file


def report() -> Report:
    return Report(
        title="Imperfect-Information Search Digest",
        summary=(
            "Across six search studies on TLA, one simple change delivered almost the entire gain: "
            "loosening flat mirror regularization beta from 1.0 to 0.02 added +10.6 pp over the "
            "incumbent search (+12.5 pp over raw policy, reaching 68.8% vs native-v4 at flat32 and "
            "73.7% at flat224) at zero extra latency. More complex tree architectures, Jace S2 "
            "selective search, pruning, belief pooling, and stratified world sampling all failed to "
            "beat flat mirror search at matched decision time."
        ),
        tier="digest",
        verdict="kept",
        tags=("search", "eval", "tla", "digest"),
        sources=(
            "search_beta_and_heuristic",
            "search_world_sampling",
            "search_tree_architecture",
            "search_filtering",
            "search_sweep",
            "jace_vs_manabot_search",
        ),
        revisit=(
            "value head calibration improves substantially on contested undecided states (allowing critic-backed trees to beat rollout leaves)",
            "GPU-batched multi-world tree rollouts cut per-decision tree latency by 3× or more",
            "closed-decklist belief models are wired live into search world sampling (all six studies here used open-decklist worlds)",
        ),
        score=Score(
            table="plays", value="score", reference=0.5, range=(0.0, 1.0), unit="games"
        ),
        include=(
            Include(experiment="search_beta_and_heuristic"),
            Include(experiment="search_tree_architecture"),
        ),
        lead=Ranking(
            title="Loose-beta flat mirror search vs incumbent and raw policy (w384 vs native-v4)",
            by="arm",
            caption=(
                "Cutting mirror regularization beta from 1.0 to 0.02 lifted w384 vs native-v4 from "
                "56.3% raw / 58.1% old Quick to 68.8% at flat32 (+12.5 pp) and 73.7% at flat224."
            ),
            matches=Matches(tag="w384-heuristic"),
        ),
        evals=(
            Ranking(
                title="w384 model + search vs native-v4 (40 fresh deals)",
                by="arm",
                matches=Matches(tag="w384-heuristic"),
            ),
            Matrix(
                title="w384 confirmation duels (beta 0.02 vs 1.0)",
                rows="arm",
                columns="opposing_arm",
                matches=Matches(tag="w384-confirm"),
            ),
            Matrix(
                title="w64 confirmation duels (beta 0.02 vs 1.0)",
                rows="arm",
                columns="opposing_arm",
                matches=Matches(tag="w64-confirm"),
            ),
        ),
        ml=(),
        perf=(),
        body=markdown_file("reports/digest_search.md"),
    )
