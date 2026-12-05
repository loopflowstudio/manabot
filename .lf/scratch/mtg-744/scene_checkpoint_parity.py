"""Compare Scene CPU scores on the same checkpoint across source revisions."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.checkpoint import BACKEND
from manabot.backends.torch.learner import Learner
from manabot.backends.torch.rl import policy_logs
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.scene.rows import PackedScenes, SceneRows
from manabot.verify.scene_modes import choose, pay
from manabot.verify.text_observation import priority_root
from managym._managym import _Scene, _scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "compare"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--card-frames", action="store_true")
    args = parser.parse_args()
    checkpoint = args.directory / "scene.safetensors"
    reference = args.directory / "scene-scores.npz"
    tables = args.directory / "native-rows.npz"

    if args.action == "capture":
        env = priority_root(("Opt", "Unsummon"), ("Island", "Island", "Hill Giant"))
        opening = _scene(env, card_frames=args.card_frames)
        choose(env, "(Opt)")
        pay(env)
        native = _Scene.pack([_scene(env, card_frames=args.card_frames), opening])
        args.directory.mkdir(parents=True, exist_ok=True)
        columns = {
            key: np.frombuffer(data, dtype=np.uint8) for key, data in native.items()
        }
        np.savez(tables, **columns)
    else:
        with np.load(tables) as saved:
            native = {key: saved[key].tobytes() for key in saved.files}
    packed = PackedScenes.from_tables(native)
    rows = SceneRows((packed.row(0), packed.row(1)), 64)
    with BACKEND.runtime.scoped(1, "float32", "cpu"):
        if args.action == "capture":
            torch.manual_seed(609)
            model = ScenePolicy(16, 2, depth=2, card_frames=args.card_frames)
            learner = Learner(model, "cpu", minibatch_rows=len(rows))
            inputs = on_device(model.prepare_admitted(rows), "cpu")
            with learner.forward_precision():
                logits, values = model.forward_distribution(inputs)
            logs = policy_logs(logits, inputs.legal, check_numerics=True)
            learner.step(values.square().mean() - logs[:, 0].mean(), 1.0)
            assert all(
                torch.count_nonzero(block.forward_message.weight) > 0
                and torch.count_nonzero(block.reverse_message.weight) > 0
                for block in model.blocks
            )
            BACKEND.save_policy(
                model, model.observation_space, checkpoint, player_configs=None
            )

        restored, _ = BACKEND.load_policy(checkpoint)
        assert isinstance(restored, ScenePolicy)
        assert restored.config.card_frames == args.card_frames
        with torch.no_grad():
            inputs = on_device(restored.prepare(rows, inference=True), "cpu")
            logits, values = restored.forward_distribution(inputs)
        actual = {"logits": logits.numpy(), "values": values.numpy()}
        if args.action == "capture":
            np.savez(reference, **actual)
        else:
            with np.load(reference) as expected:
                for key, values in actual.items():
                    np.testing.assert_array_equal(
                        values.view(np.uint32), expected[key].view(np.uint32)
                    )
        print(f"checkpoint {sha256(checkpoint.read_bytes()).hexdigest()}")
        print(f"native rows {sha256(tables.read_bytes()).hexdigest()}")
        for key, values in actual.items():
            print(f"{key} {sha256(values.tobytes()).hexdigest()}")


if __name__ == "__main__":
    main()
