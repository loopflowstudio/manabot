"""Build and atomically install the checkout's release extension."""

import os
from pathlib import Path
from shutil import which
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


def install_extension_from_wheel(root: Path, wheel_directory: Path) -> None:
    extension = Path("managym") / f"_managym{sysconfig.get_config_var('EXT_SUFFIX')}"
    wheels = list(wheel_directory.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("The build must produce one wheel for this interpreter.")
    try:
        with ZipFile(wheels[0]) as wheel:
            staged = Path(wheel.extract(extension.as_posix(), wheel_directory))
    except (BadZipFile, KeyError) as error:
        raise ValueError(f"Cannot read {extension} from the wheel.") from error
    # Keep the wheel staging directory on the checkout filesystem so replacing
    # the extension preserves any existing process's memory-mapped copy.
    staged.replace(root / extension)


def maturin_command(
    root: Path,
    wheel_directory: Path | str,
    *,
    platform: str = sys.platform,
    maturin: str | None = None,
) -> list[str]:
    if maturin is None:
        maturin = which("maturin")
    prefix = (
        [maturin]
        if maturin is not None
        else ["uv", "run", "--project", str(root), "--extra", "play", "maturin"]
    )
    command = [
        *prefix,
        "build",
        "--locked",
        "--release",
        "--interpreter",
        sys.executable,
    ]
    if platform.startswith("linux"):
        command.extend(["--compatibility", "linux"])
    command.extend(["--out", str(wheel_directory)])
    return command


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cache = root / ".cache"
    cache.mkdir(exist_ok=True)
    env = {**os.environ, "CARGO_BUILD_JOBS": os.environ.get("CARGO_BUILD_JOBS", "2")}
    with TemporaryDirectory(dir=cache, prefix="managym-extension-") as directory:
        subprocess.run(
            maturin_command(root, directory),
            cwd=root / "managym",
            env=env,
            check=True,
        )
        install_extension_from_wheel(root, Path(directory))


if __name__ == "__main__":
    main()
