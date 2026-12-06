"""Registered Learn cohort over the existing live, headless and replay owners."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from conformance.authored_match_parity import (
    ROOT,
    _canonical_bytes,
    _checkpoint,
    _equal,
    _run_engine,
    _sha256,
)
from conformance.authored_match_receipt import (
    AUTHORITY_RECEIPT_PATH,
    _ledger,
    play_fixed_authored_match,
)
from conformance.authority_probe import ConformanceGameSession
import managym
from managym.academy.recording import Recording
from managym.academy.trace import GameConfig

MAX_COMMANDS = 10_000


def source_identity():
    paths = {
        AUTHORITY_RECEIPT_PATH.relative_to(ROOT).as_posix(),
        "content/semantic/current/setups.json",
        "content/semantic/current/learning_schema.json",
        "managym/Cargo.lock",
        "managym/Cargo.toml",
        "managym/state/Cargo.toml",
        "managym/cards/Cargo.toml",
        "scripts/verify-authored-match-parity",
        "tests/academy/test_authored_match_parity.py",
        "tests/model/test_world.py",
        "tests/model/test_semantic_cards.py",
        "tests/semantic/test_learn_contract.py",
        "tests/academy/test_learn_setup.py",
        "tests/academy/test_learn_evidence.py",
        "pyproject.toml",
        "uv.lock",
    }
    for folder in (
        "conformance",
        "manabot/model",
        "manabot/env",
        "manabot/semantic",
        "manabot/infra",
        "manabot/sim",
        "managym",
    ):
        paths.update(
            path.relative_to(ROOT).as_posix() for path in (ROOT / folder).rglob("*.py")
        )
    paths.update(
        path.relative_to(ROOT).as_posix()
        for folder in (
            "src",
            "state/src",
            "cards/src",
            "cards/sets",
            "cards/shared",
            "cards/tokens",
        )
        for path in (ROOT / "managym" / folder).rglob("*")
        if path.suffix == ".rs" or path.name == "Cargo.toml"
    )
    rows = [
        {"path": path, "sha256": _sha256((ROOT / path).read_bytes())}
        for path in sorted(paths)
    ]
    return {"files": rows, "sha256": _sha256(_canonical_bytes(rows))}


def registration():
    engine = managym.Env(seed=0)
    configs = [
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", key)
        for key in ("ur_lessons", "gw_allies")
    ]
    engine.reset(configs)
    return {
        "engine_extension_sha256": _sha256(
            Path(managym._managym.__file__).read_bytes()
        ),
        "source": source_identity(),
        "manifest": engine.content_pack_manifest(),
        "setups": [{"deck": p.decklist, "sideboard": p.sideboard} for p in configs],
        "policy": "DeterministicServerOfferPolicy; independent per-seat Random(deal_seed)",
        "max_commands": MAX_COMMANDS,
        "attempts": [
            {"seed": seed, "reverse": reverse}
            for seed in range(8)
            for reverse in (False, True)
        ],
        "claim": "automated same-Command parity; no human completion, strength or runtime-budget claim",
    }


def verify_attempt(result):
    if result["status"] != "passed":
        raise ValueError(f"attempt failed: {result.get('error')}")
    config = GameConfig(**result["config"])
    keys = ["ur_lessons", "gw_allies"]
    if result["reverse"]:
        keys.reverse()
    expected = [
        managym.authored_deck_setup("ur-lessons-vs-gw-allies", key) for key in keys
    ]
    _equal("registration", 0, "seed", result["seed"], config.seed)
    _equal(
        "registration",
        0,
        "setups",
        [(p.decklist, p.sideboard) for p in expected],
        [(p.decklist, p.sideboard) for p in config.to_rust()],
    )
    tape = result["tape"]
    if not 0 < len(tape) <= MAX_COMMANDS:
        raise ValueError("attempt violates registered Command cap")
    recording = Recording("learn", result["recording"])
    commands = [event["decision"]["command"] for event in recording.payload["events"]]
    _equal("persisted", 0, "commands", [row["command"] for row in tape], commands)
    replay_tape = [
        {**row, "command": command} for row, command in zip(tape, commands, strict=True)
    ]
    for surface, commands in (("headless", tape), ("replay", replay_tape)):
        actual, _ = _run_engine(surface, commands, config=config, decision_memory=True)
        _equal(
            surface, 0, "all_checkpoints", result["checkpoints"], actual["checkpoints"]
        )


def attempt(seed, reverse):
    result = {"seed": seed, "reverse": reverse, "status": "failed", "tape": []}
    with TemporaryDirectory() as temporary:
        session = ConformanceGameSession(
            Path(temporary),
            id_factory=lambda kind: f"learn-{seed}-{int(reverse)}-{kind}",
        )
        try:
            session, _ = play_fixed_authored_match(
                seed=seed, reverse=reverse, max_commands=MAX_COMMANDS, session=session
            )
            tape, _ = _ledger(session, {})
            result["tape"] = tape
            result["config"] = asdict(session.trace.config)
            result["recording"] = session.attempt_store.load(session.match_id)
            result["checkpoints"] = [_checkpoint(session.checkpoints[0], "live", 0, [])]
            for ordinal, transition in enumerate(session.authority_transitions):
                root = (
                    session.env
                    if ordinal + 1 == len(tape)
                    else session.checkpoints[ordinal + 1]
                )
                result["checkpoints"].append(
                    _checkpoint(root, "live", ordinal + 1, transition.semantic_events)
                )
            result["status"] = "passed"
            verify_attempt(result)
        except Exception as error:
            result["status"] = "failed"
            result["error"] = f"{type(error).__name__}: {error}"
            if not result["tape"]:
                result["partial_commands"] = [
                    event.decision["command"]
                    for event in session.trace.events
                    if event.decision
                ]
        finally:
            session.close(end_reason="evidence_complete")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("register", "run", "verify"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    path = directory / "registration.json"
    if args.operation == "register":
        directory.mkdir(parents=True, exist_ok=True)
        with path.open("x") as output:
            json.dump(registration(), output, indent=2, sort_keys=True)
        return
    registered = json.loads(path.read_text())
    if registered != registration():
        raise ValueError(
            "registered source/world/setup differs; retain this cohort and register a new one"
        )
    results = []
    for row in registered["attempts"]:
        receipt = (
            directory / f"seed-{row['seed']}-reverse-{int(row['reverse'])}.json.gz"
        )
        if args.operation == "run":
            if receipt.exists():
                raise ValueError(f"refusing to overwrite registered attempt: {receipt}")
            result = attempt(**row)
            receipt.write_bytes(gzip.compress(_canonical_bytes(result), mtime=0))
        else:
            result = json.loads(gzip.decompress(receipt.read_bytes()))
            _equal("registration", 0, "attempt", row, {key: result[key] for key in row})
            verify_attempt(result)
        results.append(
            {
                **row,
                "status": result["status"],
                "error": result.get("error"),
                "commands": len(result["tape"]),
                "sha256": _sha256(receipt.read_bytes()),
            }
        )
        print(json.dumps(results[-1]), flush=True)
    summary = {
        "registration_sha256": _sha256(path.read_bytes()),
        "attempts": results,
        "passed": sum(row["status"] == "passed" for row in results),
        "total": len(registered["attempts"]),
    }
    if args.operation == "run":
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
    if summary["passed"] != summary["total"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
