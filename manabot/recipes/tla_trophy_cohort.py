"""Frozen control checkpoints for each standing TLA trophy recipe version.

Pins carry the training clock and content identity, so trial declarations can
pair checkpoints without opening the control runs or fetching policy weights.
"""

from argparse import ArgumentParser
from dataclasses import dataclass

from etude.checkpoints import CheckpointRecord, CheckpointRef
from etude.eval.records import CheckpointPlayer
from etude.records import ArtifactRef
from etude.report import Include

from manabot.recipes.tla_trophy import RECIPE_VERSION, Preset


@dataclass(frozen=True)
class ControlCheckpoint:
    updates: int
    training_seconds: float
    sha256: str
    size_bytes: int

    @property
    def file(self) -> str:
        return f"out/policies/{self.updates:08d}-raw.safetensors"

    @property
    def at(self) -> dict[str, float]:
        return {
            "updates": float(self.updates),
            "training_seconds": self.training_seconds,
        }


@dataclass(frozen=True)
class ControlRun:
    experiment: str
    run: str
    seed: int
    commit: str
    machine: str
    slots: int
    checkpoints: tuple[ControlCheckpoint, ...]

    @property
    def uri(self) -> str:
        return f"r2://manabot/jobs/{self.experiment}/{self.run}"

    def record(self, updates: int) -> CheckpointRecord:
        for ordinal, checkpoint in enumerate(self.checkpoints, start=2):
            if checkpoint.updates == updates:
                return CheckpointRecord(
                    run=self.run,
                    line=self.run,
                    experiment=self.experiment,
                    ordinal=ordinal,
                    artifact=ArtifactRef(
                        uri=f"{self.uri}/{checkpoint.file}",
                        sha256=checkpoint.sha256,
                        size_bytes=checkpoint.size_bytes,
                    ),
                    file=checkpoint.file,
                    at=checkpoint.at,
                )
        raise ValueError(f"{self.experiment}/{self.run} has no pin at u{updates}")

    def player(self, updates: int) -> CheckpointPlayer:
        record = self.record(updates)
        return CheckpointPlayer(
            name=f"{self.run}-u{updates}",
            checkpoint=CheckpointRef(
                address=record.artifact.uri,
                artifact=record.artifact,
                at=record.at,
            ),
        )


@dataclass(frozen=True)
class CombatSaturationCeiling:
    attack: float
    block: float


@dataclass(frozen=True)
class Cohort:
    version: str
    medium: tuple[ControlRun, ...]
    large: tuple[ControlRun, ...]
    anchors: tuple[CheckpointPlayer, ...]
    saturation_ceiling: CombatSaturationCeiling
    heuristic_version: str
    heuristic_tournaments: tuple[Include, ...]

    @property
    def teacher(self) -> CheckpointPlayer:
        return self.anchors[-1]

    def controls(self, preset: Preset) -> tuple[ControlRun, ...]:
        match preset.name:
            case "medium":
                return self.medium
            case "large":
                return self.large
            case "small":
                raise ValueError(
                    f"{self.version}: small has no controls and supports no learning claim"
                )


MEDIUM_40901 = ControlRun(
    experiment="tla_learning_utilization",
    run="control@40901",
    seed=40901,
    commit="c7209b4711a0",
    machine="Colab L4",
    slots=2,
    checkpoints=(
        ControlCheckpoint(
            50,
            4953.771571818999,
            "c014f3db243cbc68f11159ce94f801d691af782368d1eaa54c0514fa51de55df",
            33997170,
        ),
        ControlCheckpoint(
            100,
            9482.468710596993,
            "df7a33ec8f9fa5d9817beff955ecf7681e01618f24e79f51d25e7c66008c3573",
            33997178,
        ),
        ControlCheckpoint(
            150,
            13763.506447536985,
            "676a96db09532824d7030dc28c93e61aff87de975f0bb0c64b698731d55f4d4b",
            33997178,
        ),
        ControlCheckpoint(
            200,
            18464.32919809099,
            "aa1a2c959b86301086b8429bc503a836e6b6d69a0517363568133e3007b04334",
            33997178,
        ),
        ControlCheckpoint(
            250,
            22831.846164096976,
            "aca693695a1c4deaab8dd611b13c7773edeb0e1168afa217807a87a9784cfc1b",
            33997178,
        ),
        ControlCheckpoint(
            300,
            27629.105838078976,
            "c63f863c42b4548f298335a647bcc76be59bc4342cf4a6b2722f3da5473a24a9",
            33997178,
        ),
        ControlCheckpoint(
            350,
            33339.57587724398,
            "2bbdd4bc0b711790039235a73d3d2737f4f22a058dc8e05fb169e6ed396aca20",
            33997178,
        ),
        ControlCheckpoint(
            400,
            37783.20362328094,
            "ad0d3d2b1bbf6305c7f343aeb1edfef45d1721505f60f91ed109f22c0be48d7d",
            33997178,
        ),
    ),
)

MEDIUM_40902 = ControlRun(
    experiment="tla_learning_utilization",
    run="control@40902",
    seed=40902,
    commit="c7209b4711a0",
    machine="Colab L4",
    slots=2,
    checkpoints=(
        ControlCheckpoint(
            50,
            5262.162825241001,
            "fd646a5909f407fd1b206cbf1bcbf86627e2513a3d81933b02e3e017c66d123c",
            33997170,
        ),
        ControlCheckpoint(
            100,
            9638.217604263005,
            "bd6a75cadf2247ed2e29aa6f431bc7ecfc1e9e9271363777e3403bf92bd70e23",
            33997178,
        ),
        ControlCheckpoint(
            150,
            13945.598506288005,
            "ee4bd1779ccca20984f936e7d625599cd919618c520de4574dbd264e8c9b752f",
            33997178,
        ),
        ControlCheckpoint(
            200,
            18436.240489035994,
            "60a7a9ed891d43a763bedfa63844a36db7274b61e195484c8a227b6fd4cc54e9",
            33997178,
        ),
        ControlCheckpoint(
            250,
            22678.43788885797,
            "d7d68b1e538da6aeb99747e71ba65a4eef2db0737013b036368cf6b2e398a534",
            33997178,
        ),
        ControlCheckpoint(
            300,
            27008.105643144947,
            "63819343fa9cd30050acdd75e501655d00cc897baef6da63c6c018076e8efb24",
            33997178,
        ),
        ControlCheckpoint(
            350,
            31256.531627288947,
            "bead50c912498dcc1dd101858108824c9b0935134bd38b112479695aba4dfe2b",
            33997178,
        ),
        ControlCheckpoint(
            400,
            35882.97247368191,
            "1ab592e33e099fc829c3e5c3c6e60e9dddc1931d967f79c4e3c3cfbf787b5c65",
            33997178,
        ),
    ),
)

# This run shared its L4 with w64 through u1643.
LARGE_40902 = ControlRun(
    experiment="tla_trophies_colab_500k_v2",
    run="w160l8@40902",
    seed=40902,
    commit="82c5d1d1b7cf",
    machine="Colab L4",
    slots=2,
    checkpoints=(
        ControlCheckpoint(
            100,
            8133.4117765480005,
            "701b50a563536d332c94a11f3adcb3bcd1f52950f4915691b9e63fc646476674",
            27688490,
        ),
        ControlCheckpoint(
            200,
            16696.699308453004,
            "87e0fd5bd0cf040e66b1566ba4d12b145e7fa895ce524d04a1d5b8e39c5535be",
            27688490,
        ),
        ControlCheckpoint(
            300,
            25764.986263347047,
            "d414237d04b0e0e8d92b3fc37b22ccdd8a75e732a1efe66381587773acbc7b10",
            27688490,
        ),
        ControlCheckpoint(
            400,
            35425.393019771014,
            "a82d42180fb725cb9767848d927f95a8eb8bba2cf7e2ee98f648365ac70f7611",
            27688490,
        ),
        ControlCheckpoint(
            500,
            44913.33507843809,
            "35f4ab39bc2bc5fa4f1524169a73c4233092fd9ccff1bac8c24fede2c06cec0d",
            27688490,
        ),
        ControlCheckpoint(
            600,
            55088.06691866308,
            "9b561ce417375a63f27773d5b219d81bd555083b9e92a78ddc804cf22da0575b",
            27688490,
        ),
        ControlCheckpoint(
            700,
            65214.164929033,
            "04842b51ad20e16292a2f90416b4e31b6f51863d318940e1973d5ffeb27990ea",
            27688490,
        ),
        ControlCheckpoint(
            800,
            75761.29871511507,
            "fca986c4c24b3b0c1604a4bf9a36c0441ffc6e781f6017e245910f9dbecf54a9",
            27688490,
        ),
        ControlCheckpoint(
            900,
            86330.01711959098,
            "bd93c99b08885f762da71dbd6c59b60dfb625c4dbdec9d96db36594f1d6f396f",
            27688498,
        ),
        ControlCheckpoint(
            1000,
            96613.19645891206,
            "97d9d2f3b065b0d2a97a7a86e64908f7a0f00022afe7a5e9be97aee5a6a2e744",
            27688498,
        ),
        ControlCheckpoint(
            1100,
            107015.41760889007,
            "9fd79d6847b78400f1d4175f38722e3f8b44d593dafd507ce9418fcf759b222a",
            27688498,
        ),
        ControlCheckpoint(
            1200,
            117676.3193239301,
            "e185b29eef195811db7d8d194712379d2fc25d8f03577d51142e96d7e54eddcd",
            27688498,
        ),
        ControlCheckpoint(
            1300,
            129580.50279975613,
            "d51d4b3f3c36f98d28797f64dbb15c200214b088e32b53bc770b5a7a0bf8b646",
            27688498,
        ),
        ControlCheckpoint(
            1400,
            140891.5762788051,
            "561c63ad38e9286d224fd4925d1a96b85326df957e58f261f50a0b08d95d831c",
            27688498,
        ),
        ControlCheckpoint(
            1500,
            152503.93488233502,
            "cec4494b0f67348967d5620e25146e0e54a43c13892a065c83548f97092ad8b3",
            27688498,
        ),
        ControlCheckpoint(
            1600,
            164749.55806377914,
            "7c7560c3e8d87fbb3cee3513c0fa84eb299f09c952f9722d4f0d71ecdcbf3873",
            27688498,
        ),
        ControlCheckpoint(
            1700,
            175492.898603767,
            "804ff3cfd775b8adb31fdf01c7216fd1c8a51017100e189473f999399be5cab3",
            27688498,
        ),
        ControlCheckpoint(
            1800,
            185368.50174454792,
            "924273b4c6f8043b708d7437c79c8134b3a346e33d3ac2eb3ff58507a92bcc4b",
            27688498,
        ),
        ControlCheckpoint(
            1900,
            195683.12488219579,
            "34458e73cec7d8cf145deae3adaef3eaa9e4bd9b0b50dd35a7fe277a2cf47e74",
            27688498,
        ),
        ControlCheckpoint(
            2000,
            206865.68850009897,
            "26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37",
            27688498,
        ),
    ),
)


COHORTS = {
    "tla-v1": Cohort(
        version="tla-v1",
        medium=(MEDIUM_40901, MEDIUM_40902),
        large=(LARGE_40902,),
        anchors=(LARGE_40902.player(2000),),
        # Worst medium control seed's u351–400 mean, per combat probe.
        saturation_ceiling=CombatSaturationCeiling(attack=0.151, block=0.111),
        heuristic_version="native-v3",
        heuristic_tournaments=(
            Include(
                experiment="tla_learning_utilization",
                tournaments=(
                    "tla-util-held-out-32-control",
                    "tla-util-held-out-extra-128-control-u400",
                ),
            ),
            Include(
                experiment="tla_trophies_colab_500k_v2",
                tournaments=("tla-trophies-colab-held-out-32-w160l8",),
            ),
        ),
    ),
}


def cohort(version: str = RECIPE_VERSION) -> Cohort:
    if version not in COHORTS:
        raise ValueError(f"no TLA trophy control cohort for {version!r}")
    return COHORTS[version]


def main() -> None:
    from etude.storage import storage_from_uri
    from etude.train.read import read

    parser = ArgumentParser(
        description="Read the trained checkpoints of one control run."
    )
    parser.add_argument("storage")
    parser.add_argument("experiment")
    parser.add_argument("run")
    args = parser.parse_args()
    data = read(storage_from_uri(args.storage), args.experiment, args.run)
    for record in data.checkpoints:
        updates = int(record.at["updates"])
        if updates == 0:
            continue
        artifact = record.artifact
        if artifact.sha256 is None or artifact.size_bytes is None:
            raise ValueError(
                f"missing checkpoint digest or byte size for {artifact.uri}"
            )
        pin = ControlCheckpoint(
            updates, record.at["training_seconds"], artifact.sha256, artifact.size_bytes
        )
        if record.file != pin.file:
            raise ValueError(f"unexpected checkpoint path for {artifact.uri}")
        print(
            f"ControlCheckpoint({pin.updates}, {pin.training_seconds!r}, "
            f"{pin.sha256!r}, {pin.size_bytes}),  # {artifact.uri}"
        )


if __name__ == "__main__":
    main()
