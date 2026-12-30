"""Fetch the pinned official S3 mirror in resumable parts and verify every member."""

import csv
import datetime
import hashlib
import shutil
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip"
ROOT = Path("data/raw")
ARCHIVE = ROOT / "official.zip"
SIZE = 1839504686
STEP = 16000000


def fetch(i):
    start = i * STEP
    end = min(SIZE, start + STEP) - 1
    dest = ROOT / f"part{i:04}"
    if not dest.exists() or dest.stat().st_size != end - start + 1:
        subprocess.run(
            [
                "curl",
                "--retry",
                "5",
                "-fsS",
                "--max-time",
                "300",
                "-r",
                f"{start}-{end}",
                URL,
                "-o",
                str(dest),
            ],
            check=True,
        )
    if dest.stat().st_size != end - start + 1:
        raise IOError(dest)
    return dest


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    Path("data/metadata").mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        with ThreadPoolExecutor(8) as pool:
            parts = list(pool.map(fetch, range((SIZE + STEP - 1) // STEP)))
        with ARCHIVE.with_suffix(".tmp").open("wb") as out:
            for p in parts:
                with p.open("rb") as f:
                    shutil.copyfileobj(f, out)
        ARCHIVE.with_suffix(".tmp").rename(ARCHIVE)
    archive_hash = digest(ARCHIVE)
    if (
        archive_hash
        != "2d98687a9c69c8df03dbd69e0c569b3363981a0f667861c279c747d4aec29812"
    ):
        raise IOError("Unexpected archive digest. Check version and partial downloads.")
    downloaded = max(
        (p.stat().st_mtime for p in ROOT.glob("part[0-9][0-9][0-9][0-9]")),
        default=ARCHIVE.stat().st_mtime,
    )
    stamp = datetime.datetime.fromtimestamp(
        downloaded, datetime.timezone.utc
    ).isoformat()
    with (
        zipfile.ZipFile(ARCHIVE) as z,
        open("data/metadata/source_manifest.csv", "w") as f,
    ):
        w = csv.writer(f)
        w.writerow(["version", "url", "utc", "path", "bytes", "sha256"])
        w.writerow(
            ["1.0.3", URL, stamp, ARCHIVE.name, ARCHIVE.stat().st_size, archive_hash]
        )
        listing = next(x for x in z.namelist() if x.endswith("/SHA256SUMS.txt"))
        checks = {
            line.split()[1].removeprefix("./"): line.split()[0]
            for line in z.read(listing).decode().splitlines()
        }
        for x in z.infolist():
            if x.is_dir():
                continue
            rel = x.filename.split("/", 1)[1]
            dest = ROOT / rel
            if not dest.resolve().is_relative_to(ROOT.resolve()):
                raise ValueError(rel)
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(z.read(x))
            sha = digest(dest)
            if rel == "SHA256SUMS.txt":
                if dest.read_bytes() != z.read(listing):
                    raise IOError(rel)
            elif checks.pop(rel, None) != sha:
                raise IOError(rel)
            w.writerow(["1.0.3", URL, stamp, rel, dest.stat().st_size, sha])
        if checks:
            raise IOError(list(checks)[:5])


if __name__ == "__main__":
    main()
