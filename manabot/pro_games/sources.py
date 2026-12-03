"""Fetch immutable source extracts into a local, atomic disk cache."""

from __future__ import annotations

from collections.abc import Callable
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
from typing import cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from pydantic import JsonValue

from manabot.infra.files import atomic_output
from manabot.pro_games.schema import VideoSource


def cached(destination: Path, fetch: Callable[[], bytes]) -> bytes:
    if destination.exists():
        return destination.read_bytes()
    result = fetch()
    if not result:
        raise ValueError(f"empty source response for {destination.name}")
    with atomic_output(destination) as output:
        output.write(result)
    return result


def http(url: str, cache: Path, *, interval: float = 0.0) -> bytes:
    def fetch() -> bytes:
        request = Request(
            url,
            headers={
                "Accept": "application/json, text/plain;q=0.9, */*;q=0.1",
                "User-Agent": "Manabot-Pro-Games/1.0 (+https://manabot.gg)",
            },
        )
        for delay in (2.0, 5.0, None):
            try:
                with urlopen(request, timeout=30) as response:
                    result = response.read()
            except HTTPError as error:
                if error.code != 429 or delay is None:
                    raise
                retry_after = error.headers.get("Retry-After", "")
                time.sleep(
                    max(delay, int(retry_after)) if retry_after.isdigit() else delay
                )
            else:
                if interval:
                    time.sleep(interval)
                return result
        raise AssertionError("request retry did not return or raise")

    return cached(cache / "http" / sha256(url.encode()).hexdigest(), fetch)


def run_source(args: list[str], *, timeout: int = 120) -> bytes:
    run = subprocess.run(
        args, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout
    )
    if run.returncode:
        raise ValueError(f"{args[0]} exited with status {run.returncode}")
    return run.stdout


def video_metadata(source: VideoSource, cache: Path) -> dict[str, JsonValue]:
    payload = cached(
        cache / "video" / f"{source.video}.json",
        lambda: run_source(
            [
                "yt-dlp",
                "--no-playlist",
                "--dump-single-json",
                "--",
                source.url,
            ]
        ),
    )
    return cast(dict[str, JsonValue], json.loads(payload))


def captions(source: VideoSource, cache: Path) -> tuple[tuple[int, str], ...]:
    def fetch() -> bytes:
        meta = video_metadata(source, cache)
        for track in ("subtitles", "automatic_captions"):
            languages = meta.get(track)
            if not isinstance(languages, dict):
                continue
            for option in cast(list[dict[str, str]], languages.get("en", [])):
                if option.get("ext") == "json3":
                    return http(option["url"], cache)
        return b'{"events":[]}'

    payload = cached(cache / "captions" / f"{source.video}.json", fetch)
    rows = cast(list[dict[str, JsonValue]], json.loads(payload)["events"])
    selected: list[tuple[int, str]] = []
    for row in rows:
        when = cast(int, row.get("tStartMs", -1000)) // 1000
        if source.start_s <= when <= source.end_s:
            words = "".join(
                seg.get("utf8", "")
                for seg in cast(list[dict[str, str]], row.get("segs", []))
            ).strip()
            if words:
                selected.append((when, words))
    return tuple(selected)


def frames(
    source: VideoSource, seconds: tuple[int, ...], cache: Path
) -> tuple[Path, ...]:
    directory = cache / "frames" / source.video
    results = tuple(directory / f"{second}.jpg" for second in seconds)
    if any(second < source.start_s or second > source.end_s for second in seconds):
        raise ValueError("keyframe outside the VOD range")
    if all(path.exists() for path in results):
        return results
    video = (
        run_source(
            [
                "yt-dlp",
                "--no-playlist",
                "-f",
                "bestvideo[height<=720]/best[height<=720]",
                "-g",
                "--",
                source.url,
            ]
        )
        .decode()
        .splitlines()[0]
    )
    for second, path in zip(seconds, results, strict=True):
        cached(
            path,
            lambda: run_source(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-ss",
                    str(second),
                    "-i",
                    video,
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "mjpeg",
                    "-",
                ]
            ),
        )
    return results


def look(
    source: VideoSource,
    cache: Path,
    *,
    start_s: int | None,
    end_s: int | None,
    every: int,
) -> tuple[Path, tuple[Path, ...]]:
    """Cache a view of the inclusive range and return its caption and image paths."""
    start = source.start_s if start_s is None else start_s
    end = source.end_s if end_s is None else end_s
    if not source.start_s <= start <= end <= source.end_s:
        raise ValueError(
            f"look range must be inside {source.start_s}–{source.end_s}s and in order"
        )
    if every < 1:
        raise ValueError("--every must be a positive number of seconds")
    seconds = (*range(start, end, every), end)
    paths = frames(source, seconds, cache)
    caption_path = cache / "looks" / source.video / f"{start}-{end}.captions.json"

    def extract_captions() -> bytes:
        rows = [row for row in captions(source, cache) if start <= row[0] <= end]
        return (json.dumps(rows, ensure_ascii=False, indent=2) + "\n").encode()

    cached(caption_path, extract_captions)
    return caption_path, paths
