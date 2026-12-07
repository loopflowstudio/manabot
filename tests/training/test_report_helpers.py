"""Report helpers name jobs, ask one question per chart."""

from pathlib import Path
import subprocess
import sys

from etude.page import build_page
from etude.reconciler.declarations import declare_experiment
from etude.reconciler.experiment import read_experiment
from etude.report import Curve, Matches, Report, Score, Series
from etude.storage import DirectoryStorage
from etude.train.read import read
import pytest

from experiments.tla_frontier import report
from manabot.backends.torch.policy import ActorCritic
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.recipes.builders import gray_ogre_self_play
from manabot.training.loops.self_play import CLOCKS, self_play
from manabot.training.panels import ML, MODULE_NORMS, self_play_report
from manabot.training.report import (
    against_earlier_self,
    against_fixed,
    behaviour_curves,
    head_to_head,
    job_labels,
)
from manabot.training.updates.health import health_module_of
from tests.fixtures.training_records import recording


def _model(*, width: int = 64, layers: int = 2) -> ModelConfig:
    return ModelConfig(hidden_dim=width, attention_layers=layers)


def test_labels_name_width_and_only_a_differing_depth() -> None:
    small = _model()
    large = _model(width=160, layers=8)

    assert job_labels({"w64": ("Small", small), "w160l8": ("Large", large)}) == {
        "w64": "Small (width 64)",
        "w160l8": "Large (width 160, 8 layers)",
    }
    assert job_labels({"a": ("Wide", _model(width=128))}) == {"a": "Wide (width 128)"}


def test_comparisons_draw_one_chart_per_question_across_jobs() -> None:
    earlier = against_earlier_self("Vs itself", tags=("half-w64", "half-w160"))
    fixed = against_fixed("Vs heuristic", tags=("heur-w64", "heur-w160"))
    pair = head_to_head(
        "Large vs Small", ("large u25 vs small u50", "large u50 vs small u100")
    )

    assert earlier.matches == (Matches(tag="half-w64"), Matches(tag="half-w160"))
    assert fixed.matches == (Matches(tag="heur-w64"), Matches(tag="heur-w160"))
    assert pair.matches == (
        Matches(seating="large u25 vs small u50"),
        Matches(seating="large u50 vs small u100"),
    )
    # They compose into an ordinary Etude report.
    behaviour = behaviour_curves(matches=Matches(tag="heur-w64"))
    assert len(behaviour) == 11
    assert all(
        c.matches == Matches(tag="heur-w64")
        and c.score is not None
        and c.score.table == "behaviour"
        and c.score.unit == "games"
        for c in behaviour
    )
    (turns,) = [c for c in behaviour if c.title == "Turns per game"]
    assert turns.score is not None and turns.score.range == (0.0, 30.0)
    assert all(
        c.score and c.score.range == (0.0, 1.0)
        for c in behaviour
        if c.title != "Turns per game"
    )
    Report(
        score=Score(table="games", value="score"),
        evals=(earlier, fixed, *behaviour, pair),
    )


def test_head_to_head_refuses_an_empty_selection() -> None:
    with pytest.raises(ValueError, match="at least one seating"):
        head_to_head("Large vs Small", ())


def test_frontier_selects_only_recorded_head_to_head_seatings() -> None:
    curves = {
        curve.title: curve for curve in report().evals if isinstance(curve, Curve)
    }
    hours = curves["Large vs Small at fixed training time"]
    updates = curves["Large vs Small at fixed # updates"]
    assert hours.matches == tuple(
        selection
        for name in (
            "w160l8 u25 vs w64 u50 at equal hours",
            "w160l8 u50 vs w64 u100 at equal hours",
            "w160l8 u75 vs w64 u175 at equal hours",
            "w160l8 u100 vs w64 u225 at equal hours",
            "w160l8 u150 vs w64 u350 at equal hours",
            "w160l8 u200 vs w64 u475 at equal hours",
            "w160l8 u300 vs w64 u700 at equal hours",
            "w160l8 u400 vs w64 u875 at equal hours",
            "w160l8 u600 vs w64 u1200 at equal hours",
            "w160l8 u800 vs w64 u1525 at equal hours",
            "w160l8 final u925 vs w64 u1700 at equal hours",
        )
        for selection in (Matches(seating=name), Matches(tag=name.replace(" ", "-")))
    )
    assert updates.matches == tuple(
        selection
        for update in (25, 50, 75, 100, 150, 200, 300, 400, 600, 800)
        for selection in (
            Matches(seating=f"w160l8 u{update} vs w64 u{update}"),
            Matches(tag=f"w160l8-u{update}-vs-w64-u{update}"),
        )
    )


def test_frontier_opens_ml_with_logged_learning_rates() -> None:
    rate, damping = report().ml[:2]
    assert isinstance(rate, Series) and rate.keys == ("learning_rate",)
    assert isinstance(damping, Series) and damping.keys == ("tau",)


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(ModelConfig(), id="default"),
        pytest.param(
            ModelConfig(
                hidden_dim=160,
                num_attention_heads=8,
                attention_layers=8,
                world="world",
                stream_norm=True,
                policy_film=True,
                focus_film=True,
                value_aggregation="attention_readout",
            ),
            id="w160l8",
        ),
    ],
)
def test_ml_report_plots_every_standing_module_on_log_scale(
    config: ModelConfig,
) -> None:
    policy = ActorCritic(ObservationSpace(), config)
    modules = {health_module_of(name) for name, _ in policy.named_parameters()}
    log_keys = {
        key
        for panel in self_play_report().ml
        if isinstance(panel, Series) and panel.scale == "log"
        for key in panel.keys
    }
    for measure in ("parameter", "gradient"):
        assert {
            f"numerical/module_{measure}_norm/{name}" for name in modules
        } <= log_keys
    assert "logit_z_loss" in log_keys
    assert "numerical/module_parameter_relative_delta_max" in log_keys
    titles = [panel.title for panel in ML]
    assert titles[titles.index("Relative parameter change") + 1] == (
        "Max module relative parameter change"
    )
    assert ML[-len(MODULE_NORMS) :] == MODULE_NORMS


def test_ml_shows_main1_pass_advantage_and_retention_after_retained_rows() -> None:
    panels = self_play_report().ml
    titles = [panel.title for panel in panels]
    panel = panels[titles.index("Retained rows") + 1]
    assert isinstance(panel, Series)
    assert panel.title == "Main-1 pass with castable spell"
    assert panel.keys == (
        "cast_timing/main1/advantage_mean",
        "cast_timing/main1/retention_rate",
    )


def test_ml_shows_actor_advantage_magnitude_near_retained_rows() -> None:
    panels = self_play_report().ml
    titles = [panel.title for panel in panels]
    panel = panels[titles.index("Retained rows") + 2]
    assert isinstance(panel, Series)
    assert panel.title == "Actor advantage magnitude"
    assert panel.keys == ("actor_advantage_abs_mean",)


def test_perf_draws_peak_vram_when_a_run_logged_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    # A pre-read recipe keeps the report compiler from reloading test imports.
    recipe = read_experiment(
        Path(__file__).resolve().parents[2] / "manabot/recipes/local.py"
    )
    declaration = declare_experiment(recipe, None)
    track = tmp_path / "track"
    storage = DirectoryStorage(track)
    with recording(
        experiment="local", run="cpu", clocks=("updates",), directory=track
    ) as run:
        run.log({"coordinates/rss_bytes": 2**30}, updates=1)

    page = build_page(recipe.name, declaration, storage)
    assert page.notes == ()
    assert "coordinates/rss_bytes" in page.training.metrics
    assert "coordinates/vram_peak_bytes" not in page.training.metrics

    with recording(
        experiment="local", run="gpu", clocks=("updates",), directory=track
    ) as run:
        run.log({"coordinates/vram_peak_bytes": 512_000_000}, updates=1)

    page = build_page(recipe.name, declaration, storage)
    assert page.notes == ()
    perf = page.report.perf
    rss = [panel.title for panel in perf].index("Process memory")
    assert perf[rss + 1] == Series(
        title="Peak VRAM", keys=("coordinates/vram_peak_bytes",), unit="bytes"
    )
    (trace,) = page.training.series["updates"]["coordinates/vram_peak_bytes"]
    assert next(run.name for run in page.training.runs if run.key == trace.owner) == "gpu"
    assert list(trace.mean) == [512_000_000]


def test_local_report_draws_sparse_combat_probe_readings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    track = tmp_path / "track"
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "run"))
    with recording(
        experiment="local", run="probe", seed=197, clocks=CLOCKS, directory=track
    ) as run:
        self_play(gray_ogre_self_play(horizon=10), run, updates=10)
    recorded = read(track, "local", "probe")
    for key in ("combat/attack/gap", "time/combat_probe"):
        assert list(recorded.points(key, "updates").x) == [5, 10]

    # Render in the CLI's process so Etude can reload the recipe's neighbours.
    root = Path(__file__).resolve().parents[2]
    out = tmp_path / "report"
    subprocess.run(
        [
            str(Path(sys.executable).with_name("etude")),
            "report",
            str(root / "manabot/recipes/local.py"),
            "--source",
            str(track),
            "--out",
            str(out),
        ],
        cwd=root,
        check=True,
    )
    (page,) = out.rglob("*.html")
    html = page.read_text()
    for label in (
        "Attack and block log-odds",
        "Attack gap shift under board edits",
        "Block gap shift under board edits",
        "time/combat_probe",
        "Head and readout parameter norms",
        "Object and record encoder gradient norms",
        "Attention layer parameter norms",
        "Max module relative parameter change",
        "Policy logit z-loss",
    ):
        assert label in html
