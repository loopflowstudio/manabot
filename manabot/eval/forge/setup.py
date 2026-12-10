"""Provision the pinned Forge distribution and compile its out-of-tree controller."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

VERSION = "2.0.16"
ARCHIVE = f"forge-installer-{VERSION}.tar.bz2"
RELEASE = (
    f"https://github.com/Card-Forge/forge/releases/download/forge-{VERSION}/{ARCHIVE}"
)
# Published digest of the desktop tarball in the GitHub release asset metadata.
SHA256 = "feb1338c2f4a8c62e9289b6270caa7fcc38f2441d5ec4d7cff237c2c1a3b15d0"
JAR = f"forge-gui-desktop-{VERSION}-jar-with-dependencies.jar"
JAVA_SOURCES = Path(__file__).with_name("java")


def cache_dir() -> Path:
    return Path.home() / ".cache" / "manabot" / "forge" / VERSION


def jdk_bin() -> Path:
    home = os.environ.get("JAVA_HOME")
    candidates = (
        [Path(home) / "bin"]
        if home
        else [Path(path).parent for path in (shutil.which("javac"),) if path]
        + [
            Path(prefix) / "opt/openjdk@17/libexec/openjdk.jdk/Contents/Home/bin"
            for prefix in ("/opt/homebrew", "/usr/local")
        ]
    )
    for bin_dir in candidates:
        if not (bin_dir / "java").is_file():
            continue
        try:
            version = (
                subprocess.check_output(
                    [bin_dir / "javac", "-version"], stderr=subprocess.STDOUT, text=True
                )
                .splitlines()[-1]
                .removeprefix("javac ")
                .partition(".")[0]
            )
        except (OSError, subprocess.CalledProcessError):
            continue
        if version.isdecimal() and int(version) >= 17:
            return bin_dir
    raise RuntimeError(
        "Forge needs JDK 17 or newer. Set JAVA_HOME or brew install openjdk@17."
    )


def _extract(archive: Path, destination: Path) -> None:
    def data_only(member: tarfile.TarInfo, path: str) -> tarfile.TarInfo | None:
        if (
            not (member.isfile() or member.isdir())
            or member.name.startswith("/")
            or ".." in Path(member.name).parts
        ):
            raise tarfile.FilterError(f"Unsafe Forge archive member: {member.name!r}")
        return tarfile.data_filter(member, path)

    with tarfile.open(archive, mode="r|bz2") as bundle:
        bundle.extractall(destination, filter=data_only)


def _distribution(cache: Path) -> Path:
    dist = cache / "dist"
    if (dist / JAR).is_file() and (dist / "res").is_dir():
        return dist
    with TemporaryDirectory(dir=cache, prefix="download-") as directory:
        tmp = Path(directory)
        archive = tmp / ARCHIVE
        with urlopen(RELEASE, timeout=60) as release, archive.open("wb") as output:
            shutil.copyfileobj(release, output)
        with archive.open("rb") as downloaded:
            digest = hashlib.file_digest(downloaded, "sha256").hexdigest()
        if digest != SHA256:
            raise RuntimeError(f"Forge {VERSION} release digest mismatch: {digest}")
        unpack = tmp / "unpack"
        _extract(archive, unpack)
        (jar,) = unpack.rglob(JAR)
        if not (jar.parent / "res").is_dir():
            raise RuntimeError(
                "Forge archive has no desktop resources alongside the JAR"
            )
        jar.parent.rename(dist)
    return dist


def _classes(cache: Path, sources: list[Path]) -> Path:
    digest = hashlib.sha256(SHA256.encode())
    for source in sources:
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return cache / f"classes-{digest.hexdigest()[:16]}"


def card_catalog_path() -> Path:
    return cache_dir() / f"cards-{SHA256[:16]}.json"


def bridge_command(java: Path, dist: Path, classes: Path, home: Path) -> list[str]:
    return [
        str(java),
        "-Xmx1536m",
        f"-Duser.home={home}",
        "-cp",
        os.pathsep.join(map(str, (classes, dist / JAR))),
        "BridgeRunner",
    ]


def provision() -> Path:
    bin_dir = jdk_bin()
    cache = cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    dist = _distribution(cache)
    sources = sorted(JAVA_SOURCES.glob("*.java"))
    classes = _classes(cache, sources)
    if not classes.is_dir():
        with TemporaryDirectory(dir=cache, prefix="compile-") as directory:
            compiled = Path(directory) / "classes"
            compiled.mkdir()
            subprocess.run(
                [
                    bin_dir / "javac",
                    "--release",
                    "17",
                    "-proc:none",
                    "-cp",
                    dist / JAR,
                    "-d",
                    compiled,
                    *sources,
                ],
                check=True,
            )
            compiled.rename(classes)
    catalog = card_catalog_path()
    if not catalog.is_file():
        with TemporaryDirectory(dir=cache, prefix="catalog-") as directory:
            home = Path(directory)
            staged = home / "cards.json"
            subprocess.run(
                [
                    *bridge_command(bin_dir / "java", dist, classes, home),
                    "--card-catalog",
                    str(staged),
                ],
                cwd=dist,
                timeout=60,
                check=True,
            )
            staged.replace(catalog)
    return dist


def launch_files() -> tuple[Path, Path, Path]:
    cache = cache_dir()
    dist = cache / "dist"
    classes = _classes(cache, sorted(JAVA_SOURCES.glob("*.java")))
    if not (dist / JAR).is_file() or not (classes / "BridgeRunner.class").is_file():
        raise RuntimeError(
            "Run uv run python -m manabot.eval.forge.setup to provision the bridge."
        )
    return jdk_bin() / "java", dist, classes


if __name__ == "__main__":
    print(provision())
