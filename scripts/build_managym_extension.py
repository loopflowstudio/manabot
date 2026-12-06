"""Build and atomically install the checkout's release extension."""

from pathlib import Path
from shutil import copyfileobj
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
    staged = wheel_directory / extension.name
    try:
        with ZipFile(wheels[0]) as wheel, wheel.open(extension.as_posix()) as source:
            with staged.open("wb") as target:
                copyfileobj(source, target)
    except (BadZipFile, KeyError) as error:
        raise ValueError(f"Cannot read {extension} from the wheel.") from error
    # Keep the wheel staging directory on the checkout filesystem so replacing
    # the extension preserves any existing process's memory-mapped copy.
    staged.replace(root / extension)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cache = root / ".cache"
    cache.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=cache, prefix="managym-extension-") as directory:
        subprocess.run(
            [
                "maturin",
                "build",
                "--locked",
                "--release",
                "--interpreter",
                sys.executable,
                "--compatibility",
                "linux",
                "--out",
                directory,
            ],
            cwd=root / "managym",
            check=True,
        )
        install_extension_from_wheel(root, Path(directory))


if __name__ == "__main__":
    main()
