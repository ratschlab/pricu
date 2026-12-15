"""Download the raw files of a data source from PhysioNet.

The source config gives the versioned project ``url``
(``https://physionet.org/files/<project>/<version>``) and the tables' ``files``
(or HiRID's ``zip_file`` archives) below it. Open sources download anonymously;
after a 401/403, credentials are sent preemptively as HTTP Basic auth, over
HTTPS only.
"""

from __future__ import annotations

import base64
import getpass
import hashlib
import http.client
import os
import re
import shutil
import ssl
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import IO, TypeVar

import certifi

from pricu._log import _output
from pricu.config.loader import SourceVersionError
from pricu.config.models import SourceConfig, TableConfig
from pricu.data.marker import import_lock, new_marker, read_marker, write_marker
from pricu.data.paths import _cli_data_dir, as_path, is_table_imported, resolve_src_dir

__all__ = ["DownloadError", "DownloadWarning", "download_src"]

CHECKSUM_FILE = "SHA256SUMS.txt"
LICENSE_FILE = "LICENSE.txt"
USER_ENV_VARS = ("PHYSIONET_USER", "RICU_PHYSIONET_USER")
PASSWORD_ENV_VARS = ("PHYSIONET_PASSWORD", "RICU_PHYSIONET_PASS")

# PhysioNet sends a Basic-auth challenge only to wget-like clients, so use the
# User-Agent ricu uses. Credentials are also sent preemptively.
_USER_AGENT = "Wget/1.21 (compatible; Python urllib)"
_CHUNK = 1 << 20
_TIMEOUT = 60
_ATTEMPTS = 3
_BACKOFF = 2.0  # seconds, multiplied by the attempt number
_STAGING_DIR = ".pricu_download"
_PROGRESS_EVERY = 15.0  # seconds between byte counts for a long transfer
_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+|\*)")

# Manual instructions for sources that download_src cannot fetch.
_MANUAL: dict[str, str] = {
    "aumc": (
        "AmsterdamUMCdb is not distributed through PhysioNet. Request access from the "
        "data provider (https://amsterdammedicaldatascience.nl/), download and unzip "
        "the CSV files by hand, and place them in {dir}. Then check the folder and "
        "write its marker with `pricu mark {key}{dd}`."
    ),
}

T = TypeVar("T")


class DownloadError(RuntimeError):
    """A download failed (network errors after retries, unsafe or incomplete archive)."""


class DownloadWarning(UserWarning):
    """A downloaded file could not be verified, or failed verification."""


class _Credentials:
    """PhysioNet credentials, held only as the Basic-auth header value."""

    __slots__ = ("header",)

    def __init__(self, user: str, password: str) -> None:
        token = base64.b64encode(f"{user}:{password}".encode()).decode("ascii")
        self.header = f"Basic {token}"

    def __repr__(self) -> str:
        return "<credentials hidden>"

    __str__ = __repr__


class _SameHostRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects, re-attaching credentials only for the same HTTPS host.

    ``Authorization`` is added as an unredirected header, so urllib drops it on
    every redirect; it is put back only when scheme and host are unchanged.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        auth = req.unredirected_hdrs.get("Authorization")
        if new is not None and auth is not None:
            old, dst = urllib.parse.urlsplit(req.full_url), urllib.parse.urlsplit(newurl)
            if dst.scheme == "https" and (dst.scheme, dst.netloc) == (old.scheme, old.netloc):
                new.add_unredirected_header("Authorization", auth)
        return new


def _ssl_context() -> ssl.SSLContext:
    """Verify against certifi's CA bundle, or ``SSL_CERT_FILE`` / ``SSL_CERT_DIR`` if set."""
    cafile = os.environ.get("SSL_CERT_FILE") or None
    capath = os.environ.get("SSL_CERT_DIR") or None
    if cafile is None and capath is None:
        cafile = certifi.where()
    return ssl.create_default_context(cafile=cafile, capath=capath)


def _build_opener() -> urllib.request.OpenerDirector:
    # Disable HTTP debug logging to keep the Authorization header private.
    return urllib.request.build_opener(
        urllib.request.HTTPHandler(debuglevel=0),
        urllib.request.HTTPSHandler(debuglevel=0, context=_ssl_context()),
        _SameHostRedirect(),
    )


def _env_first(names: tuple[str, ...]) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _landing_page(url: str) -> str:
    return url.replace("/files/", "/content/", 1)


def _safe_relpath(name: str) -> str:
    """Normalise a relative POSIX path; raise on anything that could escape a directory."""
    path = PurePosixPath(name)
    parts = [p for p in path.parts if p not in ("", ".")]
    if not parts or path.is_absolute() or ".." in parts or "\\" in name or ":" in parts[0]:
        raise DownloadError(f"Unsafe file path {name!r}")
    return "/".join(parts)


class _Client:
    """Fetches files below one base URL, asking for credentials when needed."""

    def __init__(self, base_url: str, source: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.source = source
        self.creds: _Credentials | None = None
        self.opener = _build_opener()

    def url(self, rel: str) -> str:
        return f"{self.base_url}/{urllib.parse.quote(rel)}"

    def open(self, rel: str, start: int = 0) -> http.client.HTTPResponse:
        url = self.url(rel)
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        if start:
            req.add_header("Range", f"bytes={start}-")
        if self.creds is not None:
            if urllib.parse.urlsplit(url).scheme != "https":
                raise DownloadError(
                    f"Refusing to send credentials for '{self.source}' over a non-HTTPS "
                    f"connection ({self.base_url})."
                )
            req.add_unredirected_header("Authorization", self.creds.header)
        try:
            resp: http.client.HTTPResponse = self.opener.open(req, timeout=_TIMEOUT)
        except urllib.error.HTTPError as exc:
            if exc.code not in (401, 403):
                raise
            exc.close()
            if self.creds is None:
                if urllib.parse.urlsplit(url).scheme != "https":
                    raise PermissionError(
                        f"'{self.source}' requires credentials, which are only sent over "
                        f"HTTPS; {self.base_url} is not an HTTPS URL."
                    ) from None
                self.creds = self._ask_credentials()
                return self.open(rel, start)
            raise PermissionError(self._denied_message(exc.code, exc.filename or url)) from None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, ssl.SSLCertVerificationError):
                raise DownloadError(
                    f"TLS certificate verification failed for {self.base_url}: "
                    f"{exc.reason.verify_message}. If you are behind a proxy that "
                    "re-signs TLS traffic, point SSL_CERT_FILE to its CA bundle."
                ) from None
            raise
        return resp

    def _ask_credentials(self) -> _Credentials:
        user = _env_first(USER_ENV_VARS)
        password = _env_first(PASSWORD_ENV_VARS)
        if (user is None or password is None) and sys.stdin is not None and sys.stdin.isatty():
            _output(
                f"'{self.source}' requires PhysioNet credentials ({_landing_page(self.base_url)})."
            )
            if user is None:
                user = input("PhysioNet username: ").strip()
            if password is None:
                password = getpass.getpass("PhysioNet password: ")
        if not user or not password:
            raise PermissionError(
                f"'{self.source}' requires PhysioNet credentials "
                f"({_landing_page(self.base_url)}). Set {USER_ENV_VARS[0]} and "
                f"{PASSWORD_ENV_VARS[0]} in the environment, or run interactively to be "
                "prompted. Access needs a credentialed PhysioNet account that has signed "
                "the project's data use agreement."
            )
        return _Credentials(user, password)

    def _denied_message(self, code: int, failed_url: str) -> str:
        page = _landing_page(self.base_url)
        host = urllib.parse.urlsplit(failed_url).netloc
        if host != urllib.parse.urlsplit(self.base_url).netloc:
            return (
                f"The download of '{self.source}' ({page}) was redirected to {host}, which "
                f"answered HTTP {code}. Credentials are only sent to the original host."
            )
        if code == 401:
            return (
                f"PhysioNet rejected the username or password for '{self.source}' ({page}). "
                f"Check {USER_ENV_VARS[0]} / {PASSWORD_ENV_VARS[0]}."
            )
        return (
            f"PhysioNet denied access to '{self.source}' ({page}) for this account (HTTP "
            f"{code}). The account must be credentialed and must have signed the data use "
            "agreement on the project page. Some projects need a separate approval on top "
            "of that (HiRID: request access on its project page and wait for approval)."
        )


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code >= 500 or exc.code == 429
    return isinstance(
        exc, urllib.error.URLError | http.client.HTTPException | ConnectionError | TimeoutError
    )


def _with_retries(what: str, fn: Callable[[], T], verbose: bool) -> T:
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            return fn()
        except Exception as exc:
            if not _is_retryable(exc):
                raise
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()  # an HTTPError holds the open response
            if attempt == _ATTEMPTS:
                raise DownloadError(
                    f"Failed to download {what} after {_ATTEMPTS} attempts: {exc}"
                ) from exc
            _output(f"  {what}: {exc}; retrying", verbose=verbose)
            time.sleep(_BACKOFF * attempt)
    raise AssertionError("unreachable")


def _fetch_checksums(client: _Client, verbose: bool) -> dict[str, str] | None:
    def get() -> bytes:
        with client.open(CHECKSUM_FILE) as resp:
            return resp.read()

    try:
        text = _with_retries(CHECKSUM_FILE, get, verbose).decode("utf-8")
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code == 404:
            return None
        raise DownloadError(
            f"Failed to download {client.url(CHECKSUM_FILE)}: HTTP {exc.code} {exc.reason}"
        ) from None
    sums: dict[str, str] = {}
    for line in text.splitlines():
        fields = line.strip().split(maxsplit=1)
        if len(fields) == 2:
            sums[fields[1].lstrip("*").removeprefix("./")] = fields[0].lower()
    return sums


def _mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 100_000 else f"{n / 1e3:.0f} kB"


class _Progress:
    """Report a transfer's start, with its size if known, then its bytes so far.

    Byte counts appear at most every ``_PROGRESS_EVERY`` seconds, so only long
    transfers show them.
    """

    def __init__(self, label: str, verbose: bool) -> None:
        self.label = label
        self.verbose = verbose
        self.next = 0.0

    def start(self, done: int, total: int | None) -> None:
        size = f" ({_mb(total)})" if total is not None else ""
        resume = f", resuming at {_mb(done)}" if done else ""
        _output(f"{self.label}{size}{resume}", verbose=self.verbose)
        self.next = time.monotonic() + _PROGRESS_EVERY

    def update(self, done: int, total: int | None) -> None:
        if self.verbose and time.monotonic() >= self.next:
            of = f" of {_mb(total)}" if total is not None else ""
            _output(f"    {_mb(done)}{of}", verbose=self.verbose)
            self.next = time.monotonic() + _PROGRESS_EVERY


def _content_range(value: str | None) -> tuple[int, int | None] | None:
    """Parse ``bytes <first>-<last>/<total|*>`` into ``(first, total)``; None if invalid."""
    m = _CONTENT_RANGE.fullmatch((value or "").strip())
    if m is None:
        return None
    first, last = int(m[1]), int(m[2])
    total = None if m[3] == "*" else int(m[3])
    if last < first or (total is not None and last >= total):
        return None
    return first, total


def _stream_to_part(
    client: _Client, rel: str, part: Path, progress: _Progress
) -> tuple[str, bool, bool]:
    """Download ``rel`` into ``part``, resuming a partial file.

    Returns the file's SHA-256, whether its size was checked against the size
    the server announced, and whether the transfer resumed a partial file.
    A partial response that does not continue exactly where ``part`` ends is
    discarded and the file is fetched from the start.
    """
    start = part.stat().st_size if part.exists() else 0
    try:
        resp = client.open(rel, start)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and start:  # stale partial file: start over
            exc.close()
            part.unlink()
            return _stream_to_part(client, rel, part, progress)
        raise
    with resp:
        length = resp.length  # Content-Length of this response, if sent
        total = length
        if resp.status == 206:
            rng = _content_range(resp.headers.get("Content-Range"))
            if rng is None or rng[0] != start:
                if not start:
                    raise DownloadError(f"Unexpected partial response for {client.url(rel)}")
                resp.close()
                part.unlink()  # misaligned: appending would corrupt the file
                return _stream_to_part(client, rel, part, progress)
            total = rng[1]
            if total is None and length is not None:
                total = start + length
        else:
            start = 0  # Rewrite the file when the server returns a full response.
        progress.start(start, total)
        digest = hashlib.sha256()
        if start:
            with part.open("rb") as fh:
                while block := fh.read(_CHUNK):
                    digest.update(block)
        done = start
        with part.open("ab" if start else "wb") as out:
            while block := resp.read(_CHUNK):
                digest.update(block)
                out.write(block)
                done += len(block)
                progress.update(done, total)
    size = part.stat().st_size
    if total is not None and size < total:
        raise http.client.IncompleteRead(b"", total - size)  # retried, resumes
    if total is not None and size > total:
        part.unlink()
        raise DownloadError(f"{client.url(rel)}: received {size} bytes, expected {total}")
    return digest.hexdigest(), total is not None, start > 0


def _download_file(
    client: _Client,
    rel: str,
    dest: Path,
    checksums: dict[str, str] | None,
    force: bool,
    progress: _Progress,
) -> None:
    """Download one file atomically: ``<dest>.part`` is renamed once complete.

    If the checksum does not match and the transfer resumed a partial file or
    its size could not be checked, the file is fetched once more from scratch
    before the mismatch is reported.
    """
    part = dest.with_name(dest.name + ".part")
    if force:
        part.unlink(missing_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = checksums.get(rel) if checksums is not None else None

    def fetch() -> tuple[str, bool, bool]:
        return _with_retries(
            rel, lambda: _stream_to_part(client, rel, part, progress), progress.verbose
        )

    try:
        digest, size_checked, resumed = fetch()
        if expected is not None and digest != expected and (resumed or not size_checked):
            _output(f"  {rel}: checksum mismatch; downloading it again", verbose=progress.verbose)
            part.unlink()
            digest, _, _ = fetch()
    except urllib.error.HTTPError as exc:
        exc.close()
        raise DownloadError(
            f"Failed to download {client.url(rel)}: HTTP {exc.code} {exc.reason}"
        ) from None
    # stacklevel=3: _download_file -> download_src -> its caller
    if checksums is not None and expected is None:
        warnings.warn(
            f"'{rel}' of '{client.source}' is not listed in {CHECKSUM_FILE}; "
            "the file was not verified.",
            DownloadWarning,
            stacklevel=3,
        )
    elif expected is not None and expected != digest:
        warnings.warn(
            f"Checksum mismatch for '{rel}' of '{client.source}': expected SHA-256 "
            f"{expected}, got {digest}. The file was kept at {dest}; delete it and run "
            "download_src again to fetch it anew.",
            DownloadWarning,
            stacklevel=3,
        )
    os.replace(part, dest)


def _extract(archive: Path, wanted: set[str], dest_dir: Path) -> None:
    """Extract the ``wanted`` regular files of a tar archive into ``dest_dir``.

    Reads the archive as a stream, rejects any member path that could escape
    ``dest_dir`` and writes each file through a ``.part`` file and a rename.
    """
    remaining = set(wanted)
    with tarfile.open(archive, mode="r|*") as tar:
        for member in tar:
            try:
                name = _safe_relpath(member.name)
            except DownloadError:
                raise DownloadError(
                    f"Refusing to extract {archive.name}: unsafe member path {member.name!r}"
                ) from None
            if name not in remaining:
                continue
            if not member.isfile():
                raise DownloadError(f"{archive.name}: member {name!r} is not a regular file")
            src = tar.extractfile(member)
            if src is None:
                raise DownloadError(f"{archive.name}: cannot read member {name!r}")
            target = dest_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            try:
                with src, part.open("wb") as out:
                    shutil.copyfileobj(src, out, _CHUNK)
                os.replace(part, target)
            finally:
                part.unlink(missing_ok=True)
            remaining.discard(name)
    if remaining:
        raise DownloadError(
            f"{len(remaining)} expected file(s) missing from {archive.name}: "
            f"{sorted(remaining)[:5]}"
        )


def _tables_to_fetch(
    src_cfg: SourceConfig,
    tables: Sequence[str] | None,
    force: bool,
    base: Path,
) -> list[TableConfig]:
    names = list(tables) if tables is not None else list(src_cfg.tables)
    unknown = [t for t in names if t not in src_cfg.tables]
    if unknown:
        raise ValueError(
            f"Table(s) {unknown} not in source '{src_cfg.name}'. Available: {list(src_cfg.tables)}"
        )
    todo = []
    for name in names:
        tbl = src_cfg.tables[name]
        done = is_table_imported(base, tbl) or all((base / f).exists() for f in tbl.files)
        if force or not done:
            todo.append(tbl)
    return todo


def _remove_empty_dirs(root: Path) -> None:
    """Remove ``root`` and the directories below it that are empty."""
    if not root.is_dir():
        return
    dirs = sorted((p for p in root.rglob("*") if p.is_dir()), reverse=True)  # children first
    for d in [*dirs, root]:
        try:
            d.rmdir()
        except OSError:
            pass


def _finish_stalled(src_cfg: SourceConfig, base: Path, tables: Sequence[str] | None) -> None:
    """Finalize an interrupted download once all files are present.

    Check the headers before moving the folder from ``downloading`` to ``raw``.
    """
    from pricu.data.importer import raw_inputs, raw_structure_errors

    with import_lock(base):
        marker = read_marker(base, src_cfg)
        if marker is None or marker["state"] != "downloading":
            return
        if _tables_to_fetch(src_cfg, tables, False, base):
            return  # a file went missing after the earlier check, so it needs downloading again
        names = list(tables) if tables is not None else list(src_cfg.tables)
        present = [
            src_cfg.tables[n]
            for n in names
            if raw_inputs(base, src_cfg.tables[n], src_cfg) is not None
        ]
        errors = [e for tbl in present for e in raw_structure_errors(base, tbl, src_cfg)]
        if errors:
            raise SourceVersionError(
                f"Downloaded files of {src_cfg.key} lack configured columns:\n  "
                + "\n  ".join(errors)
            )
        marker["state"] = "raw"
        write_marker(base, marker)


def download_src(
    source: str | SourceConfig,
    data_dir: str | os.PathLike[str] | None = None,
    *,
    tables: str | Sequence[str] | None = None,
    force: bool = False,
    verbose: bool = True,
) -> Path:
    """Download the raw files of a source version into ``<data_dir>/<name>/v<token>/``.

    That is where :func:`~pricu.import_src` reads them. ``source`` is a key:
    ``"miiv@2.2"``, or ``"miiv"`` for the latest supported version. Access,
    credentials and manual downloads are described under *Getting the data*
    in the docs. Credentials are sent over HTTPS only and never logged.
    Downloads honour ``HTTPS_PROXY`` / ``NO_PROXY``; ``SSL_CERT_FILE`` /
    ``SSL_CERT_DIR`` replace certifi's CA bundle when set. Tables already
    imported, or with all raw files present, are skipped.

    Each file is written to ``<name>.part`` and renamed when complete (with the
    announced size, if any); an interrupted download resumes from it. Files are
    checked against the project's ``SHA256SUMS.txt``: a resumed or unsized file
    that fails is downloaded once more; a remaining mismatch or a missing
    checksum gives a :class:`DownloadWarning` and the file is kept (as in
    ricu). The headers of the downloaded files are then checked for the
    configured columns. The folder's marker is ``downloading`` until the
    download completes, then ``raw``. One download or import runs in a folder
    at a time.

    Args:
        source: Source key or configuration.
        data_dir: Base data directory (see :func:`~pricu.attach_src`).
        tables: Table name(s) to download. ``None``: all.
        force: Download even files that exist and tables that are imported.
        verbose: Report progress.

    Returns:
        The version folder, ``<data_dir>/<name>/v<token>``.

    Raises:
        ValueError: The source has no download URL (manual download), or an
            unknown table was requested.
        PermissionError: Credentials are needed but unavailable, or the server
            denied access.
        DownloadError: A file could not be downloaded or an archive is unsafe.
        SourceVersionError: The folder holds unmarked data or data outside a
            version folder, or a downloaded file lacks a configured column.
    """
    from pricu.data.importer import raw_structure_errors

    data_dir = as_path(data_dir)
    resolved = resolve_src_dir(source, data_dir, "download")
    src_cfg, base = resolved.cfg, resolved.src_dir
    name = src_cfg.name
    if isinstance(tables, str):
        tables = [tables]

    if src_cfg.url is None:
        hint = _MANUAL.get(name, "Download the files by hand and place them in {dir}.")
        if src_cfg.version is not None and name not in _MANUAL:
            hint += " Then check the folder and write its marker with `pricu mark {key}{dd}`."
        raise ValueError(
            f"Source '{name}' cannot be downloaded automatically. "
            + hint.format(dir=base, key=src_cfg.key, dd=_cli_data_dir(data_dir))
            + "\n\nExpected files:\n"
            + "\n".join(f"  {f}" for t in src_cfg.tables.values() for f in t.files)
        )

    todo = _tables_to_fetch(src_cfg, tables, force, base)
    if not todo:
        _output(
            f"'{src_cfg.key}': all requested tables are already downloaded or imported",
            verbose=verbose,
        )
        if src_cfg.version is not None:
            _finish_stalled(src_cfg, base, tables)
        return base

    plain: list[str] = []
    archives: dict[str, set[str]] = {}
    for tbl in todo:
        files = [_safe_relpath(f) for f in tbl.files if force or not (base / f).exists()]
        if tbl.zip_file is not None:
            archives.setdefault(_safe_relpath(tbl.zip_file), set()).update(files)
        else:
            plain.extend(f for f in files if f not in plain)

    versioned = src_cfg.version is not None
    _output(f"Downloading '{src_cfg.key}' from {src_cfg.url} into {base}", verbose=verbose)
    # The checksum list is the first request, so it checks access (and asks for
    # credentials) before the folder is created or marked: a denied download
    # leaves nothing behind.
    client = _Client(src_cfg.url, name)
    checksums = _fetch_checksums(client, verbose)
    with import_lock(base):
        marker = read_marker(base, src_cfg)
        if versioned and (marker is None or marker["state"] == "downloading"):
            # A new folder, or one whose download stopped: downloading until done.
            marker = marker or new_marker(src_cfg, "downloading")
            write_marker(base, marker)

        if checksums is None:
            warnings.warn(
                f"No {CHECKSUM_FILE} at {src_cfg.url}; the downloaded files of '{name}' "
                "cannot be verified.",
                DownloadWarning,
                stacklevel=2,
            )
        elif LICENSE_FILE in checksums and (force or not (base / LICENSE_FILE).exists()):
            plain.append(LICENSE_FILE)

        jobs = [(rel, base / rel) for rel in plain]
        staging = base / _STAGING_DIR
        jobs += [(rel, staging / rel) for rel in archives]
        n_downloaded = total = 0
        for i, (rel, dest) in enumerate(jobs, 1):
            label = f"  [{i}/{len(jobs)}] {rel}"
            if dest.exists() and not force and rel in archives:
                _output(f"{label} (already downloaded)", verbose=verbose)
            else:
                _download_file(client, rel, dest, checksums, force, _Progress(label, verbose))
                n_downloaded += 1
                total += dest.stat().st_size
            if rel in archives:
                _output(f"    extracting {len(archives[rel])} file(s)", verbose=verbose)
                _extract(dest, archives[rel], base)
                dest.unlink()
        # Keep partial archives so their downloads can resume.
        _remove_empty_dirs(staging)

        errors = [e for tbl in todo for e in raw_structure_errors(base, tbl, src_cfg)]
        if errors:
            raise SourceVersionError(
                f"Downloaded files of {src_cfg.key} lack configured columns:\n  "
                + "\n  ".join(errors)
            )
        if versioned and marker is not None and marker["state"] == "downloading":
            marker["state"] = "raw"
            write_marker(base, marker)

    _output(
        f"Downloaded {n_downloaded} file(s), {_mb(total)}, for '{src_cfg.key}' into {base}",
        verbose=verbose,
    )
    return base
