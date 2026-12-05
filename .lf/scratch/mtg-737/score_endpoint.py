"""Score the frozen endpoint panels one arena and stage at a time."""

from dataclasses import replace
from pathlib import Path

from etude.controller.advance import advance
from etude.controller.experiment import read_experiment
from etude.storage import storage_from_uri

from experiments import tla_scene_encoder_2x2 as study


def main() -> None:
    definition = read_experiment(Path(study.__file__).resolve())
    source = storage_from_uri("r2://manabot/jobs")
    # Etude 0.5.1 deduplicates pending matches by key across the whole pass.
    # Equal-update TLA and FDN share keys but need separate arena evidence.
    for stage in ("equal-time", "fdn", "equal-update", "own-u50"):

        def jobs(state):
            return [
                job.model_copy(update={"workers": 4})
                for job in study.eval_jobs(state)
                if job.name == f"{study.STUDY}-{stage}"
            ]

        decisions = advance(replace(definition, eval=jobs), source=source, scoped=True)
        if len(decisions) != 1 or any(
            decision.failed
            or decision.stopped
            or decision.running
            or decision.new != decision.played
            for decision in decisions
        ):
            raise SystemExit(
                f"{stage} left unscored matches. Inspect the stored evidence."
            )


if __name__ == "__main__":
    main()
