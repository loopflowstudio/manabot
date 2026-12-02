"""Reject inconsistent versions across the paired Python and Rust release."""

import argparse
from pathlib import Path
import re
import tomllib

ROOT = Path(__file__).resolve().parents[2]


def check_workspace(manifest: Path, version: str) -> None:
    root = tomllib.loads(manifest.read_text())
    workspace = root["workspace"]
    workspace_version = workspace["package"]["version"]
    if workspace_version != version:
        raise ValueError(
            f"release versions must match: {manifest.relative_to(ROOT)} [workspace.package]"
        )

    manifests = [manifest]
    for pattern in workspace["members"]:
        members = sorted(manifest.parent.glob(f"{pattern}/Cargo.toml"))
        if not members:
            raise ValueError(f"workspace member missing: {pattern}/Cargo.toml")
        manifests.extend(members)
    for path in manifests:
        package = tomllib.loads(path.read_text())["package"]
        package_version = package.get("version")
        if package_version == {"workspace": True}:
            package_version = workspace_version
        if package_version != version:
            raise ValueError(f"release versions must match: {path.relative_to(ROOT)}")


def check(tag: str | None) -> None:
    bot = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    version = bot["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("release versions must be X.Y.Z")
    engine = tomllib.loads((ROOT / "managym/pyproject.toml").read_text())["project"]
    if engine["version"] != version:
        raise ValueError("release versions must match: managym/pyproject.toml")
    check_workspace(ROOT / "managym/Cargo.toml", version)
    if f"managym=={version}" not in bot["dependencies"]:
        raise ValueError("manabot must require its exact managym version")
    if tag is not None and tag != f"v{version}":
        raise ValueError(f"expected tag v{version}, got {tag}")
    notes = ROOT / "release" / f"v{version}" / "NOTES.md"
    if not notes.is_file() or not notes.read_text().strip():
        raise ValueError(f"release notes missing or empty: {notes.relative_to(ROOT)}")
    print(f"validated release v{version}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag")
    check(parser.parse_args().tag)
