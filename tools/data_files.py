"""The data files the tests and worked example 06 download, each from a pinned commit and checked by SHA-256
(tools/data_files.json); one routine for all of them (v2.12.31). Not part of the packaged skill.

Why: raw.githubusercontent.com answered "503 Backend.max_conn reached" to five CI jobs of the pull request of
v2.12.30. The test tried twice, 5 seconds apart, and three jobs failed all the same; the example did not try again. With
the longer waits of v2.12.31 the first run of the main branch still lost a job: 503 to six requests in more than 5
minutes. Since v2.12.32 each file has a second source, the copy jsDelivr serves of the same commit.

    python tools/data_files.py          # download what the cache folder lacks; exit code 1 if a file cannot be had

The folder is ECONOMETRICS_TEST_DATA, or econometrics-test-data in the temporary folder. The sources of a file are asked
one after the other, with no wait between them; the first that gives the file with the SHA-256 of the list ends it. An answer that may pass (HTTP
408, 429 or 5xx, no connection, a timeout) is tried again after each of `waits` seconds: long ones on GitHub Actions,
where a job that fails costs a new run, and one short one elsewhere, so that a computer with no network does not wait.
A source with any other HTTP error (404: the file is not there), or that gives a file with another SHA-256, is not asked
again; the other one still is. A file with another SHA-256 is never used.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

FILES = json.loads((Path(__file__).resolve().parent / "data_files.json").read_text(encoding="utf-8"))["files"]
WAITS_CI, WAITS = (5, 15, 45, 90, 180), (5,)


class DataUnavailable(RuntimeError):
    """The file could not be downloaded, or what came is not the file."""


def in_ci() -> bool:
    return os.environ.get("GITHUB_ACTIONS", "").lower() == "true"


def _may_pass(e: Exception) -> bool:
    if isinstance(e, urllib.error.HTTPError):                       # a subclass of URLError: read its code first
        return e.code in (408, 429) or e.code >= 500
    return True


def download(urls, sha256: str, waits=None, opener=None, sleep=time.sleep) -> bytes:
    """The checked bytes of a file from the first of `urls` (a list, or one URL) that gives it. While the error of some
    source may pass, those sources are asked again after each of `waits` seconds; the others are not. A failure is said on
    stderr, with the source that gave the file in the end. A source that takes the connection and never answers costs 60 s
    per try; one that never takes it, 60 s for each address of its host."""
    waits = (WAITS_CI if in_ci() else WAITS) if waits is None else waits
    opener = opener or urllib.request.urlopen
    left = [urls] if isinstance(urls, str) else list(urls)
    why = dict.fromkeys(left, "not asked")
    for wait in (*waits, None):
        for url in list(left):
            try:
                with opener(url, timeout=60) as r:
                    blob = r.read()
            except Exception as e:  # noqa: BLE001  (no network, a proxy, a cut answer: the data are not available)
                why[url] = f"{type(e).__name__}: {e}"
                if not _may_pass(e):
                    left.remove(url)
                continue
            digest = hashlib.sha256(blob).hexdigest()
            if digest == sha256:
                failed = [f"{u}: {w}" for u, w in why.items() if w != "not asked"]
                if failed:
                    print("; ".join(failed) + f"; the file came from {url}", file=sys.stderr)
                return blob
            why[url] = f"SHA-256 {digest} differs from the fixed one"
            left.remove(url)
        if wait is None or not left:
            break
        print("; ".join(f"{u}: {w}" for u, w in why.items()) + f"; trying again in {wait} s", file=sys.stderr)
        sleep(wait)
    raise DataUnavailable("; ".join(f"{u}: {w}" for u, w in why.items()))


def fetch(name: str, **kw):
    """The path of the file in the cache folder, downloaded once; with a cache that cannot be written, or a copy
    that cannot be read or deleted, the checked bytes in memory (io.BytesIO). kw: the arguments of `download`."""
    spec = FILES[name]
    folder = Path(os.environ.get("ECONOMETRICS_TEST_DATA") or Path(tempfile.gettempdir()) / "econometrics-test-data")
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError:
        folder = Path(tempfile.mkdtemp(prefix="econometrics-test-data-"))      # the folder given cannot be created
    path = folder / f"{spec['sha256'][:16]}-{name}"
    try:
        if path.exists():
            if hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]:
                return path
            path.unlink()                                                      # a damaged or edited copy
    except OSError:                                                            # it cannot be looked at, read or deleted
        return io.BytesIO(download(spec["urls"], spec["sha256"], **kw))
    blob = download(spec["urls"], spec["sha256"], **kw)
    tmp = path.with_suffix(f".part{os.getpid()}")                              # two test files may run at once
    try:
        tmp.write_bytes(blob)
        tmp.replace(path)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink()                                                       # a full disk: no partial file is left
        return io.BytesIO(blob)
    return path


def read(name: str, **kw) -> bytes:
    """The checked bytes of the file, whether `fetch` has it on the disk or in memory."""
    got = fetch(name, **kw)
    return got.read_bytes() if isinstance(got, Path) else got.getvalue()


def main() -> int:
    for name in FILES:
        try:
            got = fetch(name)
        except DataUnavailable as e:
            print(f"UNAVAILABLE {name}: {e}")
            return 1
        print(f"ok {name}: {got if isinstance(got, Path) else 'in memory only: the cache folder cannot be written'}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")            # the folder may have a sign a cp1252 console lacks
    sys.exit(main())
