"""Reproducible, resumable downloads of the DREAMS Spindles and Sleep-EDF Expanded data."""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import logging
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from spindlebench import paths

log = logging.getLogger(__name__)

PHYSIONET_URL = "https://physionet.org/files/sleep-edfx/1.0.0/"
ZENODO_URL = "https://zenodo.org/api/records/2650142/files/"
DREAMS_FILES = (
    "DatabaseSpindles.rar",
    "readme.txt",
    "Dreams License.txt",
    "The DREAMS Databases and Assessment Algorithm.pdf",
)
SLEEP_EDF_FILES = ("ST-subjects.xls", "SC-subjects.xls", "SHA256SUMS.txt", "RECORDS")
TELEMETRY_FOLDER = "sleep-telemetry"
CASSETTE_FOLDER = "sleep-cassette"
NIGHT_FILES = {
    TELEMETRY_FOLDER: r"ST7\d{3}[A-Z0-9]{2}-(?:PSG|Hypnogram)\.edf",
    CASSETTE_FOLDER: r"SC4\d{3}[A-Z0-9]{2}-(?:PSG|Hypnogram)\.edf",
}
A7_EXAMPLE_URL = (
    "https://raw.githubusercontent.com/swarby/A7_LacourseSpindleDetector/"
    "e67b6372c96b4d242ba96c18eb6b68d3266bf605/"
)
A7_EXAMPLE_FILES = (
    "input/EEGvector.mat",
    "input/sleepStaging.mat",
    "input/artifactVector.mat",
    "output/EventDetection_example.txt",
    "output/detectionInfo_example.mat",
    "output/nremClassifier_example.mat",
    "LICENSE",
)
CHUNK = 1 << 20

Opener = Callable[..., object]


@dataclass(frozen=True)
class Source:
    url: str
    destination: Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remote_size(url: str, opener: Opener = urllib.request.urlopen) -> int | None:
    request = urllib.request.Request(url, method="HEAD")
    with opener(request, timeout=120) as response:
        length = response.headers.get("Content-Length")
    return int(length) if length else None


def download_file(
    url: str,
    destination: Path,
    retries: int = 5,
    backoff: float = 2.0,
    opener: Opener = urllib.request.urlopen,
) -> Path:
    """Fetch `url` into `destination`, resuming a `.part` file with HTTP ranges when possible."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            total = remote_size(url, opener)
            if destination.exists() and (total is None or destination.stat().st_size == total):
                return destination
            have = partial.stat().st_size if partial.exists() else 0
            if total is not None and have > total:
                partial.unlink()
                have = 0
            request = urllib.request.Request(url)
            if have:
                request.add_header("Range", f"bytes={have}-")
            with opener(request, timeout=120) as response:
                mode = "ab" if have and getattr(response, "status", 200) == 206 else "wb"
                with open(partial, mode) as handle:
                    shutil.copyfileobj(response, handle, CHUNK)
            if total is None or partial.stat().st_size == total:
                partial.replace(destination)
                log.info(
                    "downloaded %s (%.1f MB)", destination.name, destination.stat().st_size / 1e6
                )
                return destination
            last_error = OSError(f"incomplete download of {url}")
        except OSError as error:
            last_error = error
        log.warning("attempt %d for %s failed: %r", attempt + 1, destination.name, last_error)
        time.sleep(min(60.0, backoff * (attempt + 1)))
    raise RuntimeError(f"could not download {url}") from last_error


def download_many(sources: Iterable[Source], workers: int = 4, **kwargs) -> list[Path]:
    """Download every source with a thread pool; raise once if any file failed."""
    sources = list(sources)
    done, failed = [], []
    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {
            pool.submit(download_file, source.url, source.destination, **kwargs): source
            for source in sources
        }
        for future in cf.as_completed(futures):
            try:
                done.append(future.result())
            except RuntimeError as error:
                failed.append(futures[future].destination.name)
                log.error("%s", error)
    if failed:
        raise RuntimeError(f"{len(failed)} downloads failed: {sorted(failed)}")
    return sorted(done)


def parse_listing(html: str, pattern: str = NIGHT_FILES[TELEMETRY_FOLDER]) -> list[str]:
    """File names linked from a PhysioNet directory listing."""
    names = re.findall(rf'href="({pattern})"', html)
    return sorted(set(names))


def read_checksums(path: Path, prefix: str = "") -> dict[str, str]:
    """Map file name to SHA-256 from a `hash  name` file, keeping names under `prefix`."""
    sums = {}
    for line in Path(path).read_text(encoding="utf8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].startswith(prefix):
            sums[parts[1][len(prefix) :]] = parts[0]
    return sums


def verify_checksums(folder: Path, sums: dict[str, str]) -> list[str]:
    """Names whose file is missing or whose hash differs from the expected one."""
    folder = Path(folder)
    return sorted(
        name
        for name, digest in sums.items()
        if not (folder / name).exists() or sha256(folder / name) != digest
    )


def rar_extractors(archive: Path, destination: Path) -> list[list[str]]:
    """Candidate command lines able to unpack a RAR archive, in order of preference."""
    candidates = [
        ("bsdtar", ["-xf", str(archive), "-C", str(destination)]),
        ("tar", ["-xf", str(archive), "-C", str(destination)]),
        ("7z", ["x", "-y", f"-o{destination}", str(archive)]),
        ("unar", ["-f", "-o", str(destination), str(archive)]),
        ("unrar", ["x", "-o+", str(archive), str(destination) + "/"]),
    ]
    commands = []
    for program, arguments in candidates:
        executable = shutil.which(program)
        if executable:
            commands.append([executable, *arguments])
    return commands


def extract_rar(archive: Path, destination: Path) -> Path:
    """Unpack with the first available tool (Windows' bsdtar-based tar handles RAR natively)."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    errors = []
    for command in rar_extractors(archive, destination):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 0 and any(destination.iterdir()):
            return destination
        errors.append(f"{Path(command[0]).name}: {result.stderr.strip()[:200]}")
    raise RuntimeError(
        "no tool could extract the RAR archive; install bsdtar, 7-Zip, unar or unrar. "
        + "; ".join(errors)
    )


def flatten(folder: Path) -> None:
    """Move files out of a single nested directory left behind by the archive layout."""
    folder = Path(folder)
    entries = list(folder.iterdir())
    if len(entries) == 1 and entries[0].is_dir():
        nested = entries[0]
        for item in nested.iterdir():
            item.replace(folder / item.name)
        nested.rmdir()


def dreams_sources(root: Path) -> list[Source]:
    return [
        Source(ZENODO_URL + urllib.parse.quote(name) + "/content", Path(root) / name)
        for name in DREAMS_FILES
    ]


def download_dreams(root: Path | None = None, workers: int = 4, **kwargs) -> Path:
    """Fetch the DREAMS Spindles archive from Zenodo and unpack it into `extracted/`."""
    root = Path(root) if root is not None else paths.dreams_dir()
    download_many(dreams_sources(root), workers=workers, **kwargs)
    extracted = root / "extracted"
    if not (extracted / "excerpt1.txt").exists():
        extract_rar(root / "DatabaseSpindles.rar", extracted)
        flatten(extracted)
    return extracted


def sleep_edf_sources(
    root: Path, listing: str | None = None, folder: str = TELEMETRY_FOLDER
) -> list[Source]:
    root = Path(root)
    sources = [Source(PHYSIONET_URL + name, root / name) for name in SLEEP_EDF_FILES]
    if listing is None:
        with urllib.request.urlopen(PHYSIONET_URL + folder + "/", timeout=120) as response:
            listing = response.read().decode("utf8", "replace")
    names = sorted(
        parse_listing(listing, NIGHT_FILES[folder]),
        key=lambda name: ("Hypnogram" not in name, name),
    )
    sources += [Source(f"{PHYSIONET_URL}{folder}/{name}", root / folder / name) for name in names]
    return sources


def download_sleep_edf(
    root: Path | None = None, workers: int = 8, folder: str = TELEMETRY_FOLDER, **kwargs
) -> Path:
    """Fetch one study's nights (PSG + hypnogram) and verify them against SHA256SUMS.

    The default telemetry study holds 44 nights (about 1.1 GB).
    """
    root = Path(root) if root is not None else paths.sleep_edf_dir()
    download_many(sleep_edf_sources(root, folder=folder), workers=workers, **kwargs)
    target = root / folder
    sums = read_checksums(root / "SHA256SUMS.txt", prefix=f"{folder}/")
    present = {name: digest for name, digest in sums.items() if (target / name).exists()}
    mismatched = verify_checksums(target, present)
    if mismatched:
        raise RuntimeError(f"checksum mismatch for {mismatched}")
    log.info("verified %d files in %s", len(present), folder)
    return target


def download_sleep_cassette(root: Path | None = None, workers: int = 8, **kwargs) -> Path:
    """Fetch the 153 drug-free cassette nights (about 7.1 GB) and verify them."""
    return download_sleep_edf(root, workers=workers, folder=CASSETTE_FOLDER, **kwargs)


def a7_example_sources(root: Path) -> list[Source]:
    return [Source(A7_EXAMPLE_URL + name, Path(root) / name) for name in A7_EXAMPLE_FILES]


def download_a7_example(root: Path | None = None, workers: int = 4, **kwargs) -> Path:
    """Fetch the 60 s example and reference output shipped with the A7 MATLAB code (GPL-3.0)."""
    root = Path(root) if root is not None else paths.a7_example_dir()
    download_many(a7_example_sources(root), workers=workers, **kwargs)
    return root
