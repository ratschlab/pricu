"""Tests for ``pricu.data.download``.

Offline tests serve synthetic files with a local ``http.server`` or use a fake opener
for the HTTPS-only credential paths. No test reads clinical data. The ``network`` test
downloads the MIMIC-IV demo and checks only file names and sizes.
"""

from __future__ import annotations

import base64
import contextlib
import email.message
import hashlib
import http.client
import io
import os
import subprocess
import sys
import tarfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import certifi
import pytest

import pricu
import pricu.__main__ as cli
from pricu.config.loader import SourceVersionError, list_available_sources, load_src_cfg
from pricu.config.models import SourceConfig
from pricu.data import download as dl
from pricu.data.download import DownloadError, DownloadWarning, download_src
from pricu.data.marker import new_marker, read_marker, write_marker

PREFIX = "/files/toy/1.0/"
CRED_VARS = (*dl.USER_ENV_VARS, *dl.PASSWORD_ENV_VARS)
USER, PASSWORD = "alice-user-7f3c", "pa55-9d1e-secret"
TOKEN = base64.b64encode(f"{USER}:{PASSWORD}".encode()).decode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class _State:
    files: dict[str, bytes] = field(default_factory=dict)
    status: dict[str, int] = field(default_factory=dict)  # path -> forced HTTP status
    truncate: dict[str, int] = field(default_factory=dict)  # path -> responses to cut short
    transient: dict[str, list[int]] = field(default_factory=dict)  # path -> statuses, once each
    redirect: dict[str, str] = field(default_factory=dict)  # path -> Location
    no_length: set[str] = field(default_factory=set)  # paths sent without Content-Length
    ignore_range: bool = False
    misaligned_range: bool = False  # answer a Range request with a 206 from byte 0
    requests: list[tuple[str, dict[str, str]]] = field(default_factory=list)

    def gets(self, path: str) -> list[dict[str, str]]:
        return [h for p, h in self.requests if p == path]


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802
        st = self.server.state
        path = urllib.parse.unquote(self.path.removeprefix(PREFIX))
        st.requests.append((path, dict(self.headers.items())))
        if path in st.redirect:
            self.send_response(302)
            self.send_header("Location", st.redirect[path])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if st.transient.get(path):
            self.send_error(st.transient[path].pop(0))
            return
        if path in st.status:
            self.send_error(st.status[path])
            return
        if path not in st.files:
            self.send_error(404)
            return
        body = st.files[path]
        start = 0
        rng = self.headers.get("Range")
        if rng and not st.ignore_range:
            start = int(rng.removeprefix("bytes=").rstrip("-"))
            if start >= len(body):
                self.send_error(416)
                return
            if st.misaligned_range:
                start = 0
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        else:
            self.send_response(200)
        chunk = body[start:]
        if path not in st.no_length:  # else the body ends when the connection closes
            self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        if st.truncate.get(path, 0) > 0:
            st.truncate[path] -= 1
            self.wfile.write(chunk[: len(chunk) // 2])
            self.close_connection = True
            return
        self.wfile.write(chunk)


class _Server(ThreadingHTTPServer):
    state: _State


@pytest.fixture
def server() -> Iterator[tuple[str, _State]]:
    httpd = _Server(("127.0.0.1", 0), _Handler)
    httpd.state = _State()
    thread = threading.Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}{PREFIX.rstrip('/')}", httpd.state
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture(autouse=True)
def _no_creds_no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in CRED_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(dl, "_BACKOFF", 0.0)
    monkeypatch.setattr(sys, "stdin", io.StringIO())  # not a TTY: never prompt


def _cfg(url: str, tables: dict[str, Any] | None = None, name: str = "toy") -> SourceConfig:
    tables = tables or {"a": {"files": "a.csv"}, "b": {"files": ["sub/b.csv.gz"]}}
    return SourceConfig.model_validate(
        {
            "name": name,
            "url": url,
            "id_cfg": {"icustay": {"id": "id", "position": 1}},
            "tables": tables,
        }
    )


def _publish(st: _State, files: dict[str, bytes], sums: dict[str, str] | None = None) -> None:
    st.files.update(files)
    sums = sums if sums is not None else {k: _sha(v) for k, v in files.items()}
    st.files["SHA256SUMS.txt"] = "".join(f"{h}  {k}\n" for k, h in sums.items()).encode()


@pytest.fixture
def toy(server: tuple[str, _State]) -> tuple[SourceConfig, _State, dict[str, bytes]]:
    url, st = server
    files = {"a.csv": os.urandom(300_000), "sub/b.csv.gz": os.urandom(5_000)}
    _publish(st, files)
    return _cfg(url), st, files


class TestDownload:
    def test_happy_path(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        with warnings.catch_warnings():
            warnings.simplefilter("error", DownloadWarning)
            out = download_src(cfg, tmp_path, verbose=False)
        assert out == tmp_path / "toy"
        for rel, data in files.items():
            assert (out / rel).read_bytes() == data
        assert not list(out.rglob("*.part"))
        assert not (out / ".pricu_download").exists()

    def test_data_dir_as_str(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        out = download_src(cfg, str(tmp_path), verbose=False)
        assert out == tmp_path / "toy"
        assert all((out / rel).read_bytes() == data for rel, data in files.items())

    def test_license_fetched_when_listed(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        _publish(st, {**files, "LICENSE.txt": b"license text"})
        out = download_src(cfg, tmp_path, verbose=False)
        assert (out / "LICENSE.txt").read_bytes() == b"license text"

    def test_progress_lines(self, toy: Any, tmp_path: Path, caplog: Any) -> None:
        caplog.set_level("INFO", logger="pricu")
        download_src(toy[0], tmp_path)
        assert "[1/2] a.csv (0.3 MB)" in caplog.text
        assert "Downloaded 2 file(s), 0.3 MB" in caplog.text

    def test_progress_line_before_transfer(self, toy: Any, tmp_path: Path, caplog: Any) -> None:
        cfg, st, _ = toy
        st.truncate["a.csv"] = 99  # never completes
        caplog.set_level("INFO", logger="pricu")
        with pytest.raises(DownloadError):
            download_src(cfg, tmp_path)
        assert "[1/2] a.csv (0.3 MB)" in caplog.text
        assert "[1/2] a.csv (0.3 MB), resuming at " in caplog.text  # the retries

    def test_periodic_byte_count(
        self, toy: Any, tmp_path: Path, caplog: Any, monkeypatch: Any
    ) -> None:
        monkeypatch.setattr(dl, "_PROGRESS_EVERY", 0.0)
        caplog.set_level("INFO", logger="pricu")
        download_src(toy[0], tmp_path)
        assert "    0.3 MB of 0.3 MB" in caplog.text
        caplog.clear()
        download_src(toy[0], tmp_path, force=True, verbose=False)
        assert "of 0.3 MB" not in caplog.text  # only when verbose

    def test_skip_if_present_then_force(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, _ = toy
        download_src(cfg, tmp_path, verbose=False)
        n = len(st.requests)
        download_src(cfg, tmp_path, verbose=False)
        assert len(st.requests) == n  # nothing requested, not even the checksums
        download_src(cfg, tmp_path, force=True, verbose=False)
        assert len(st.gets("a.csv")) == 2

    def test_only_missing_files_of_a_table(self, server: Any, tmp_path: Path) -> None:
        url, st = server
        files = {"x/1.csv": b"1" * 10, "x/2.csv": b"2" * 10}
        _publish(st, files)
        cfg = _cfg(url, {"x": {"files": list(files)}})
        (tmp_path / "toy" / "x").mkdir(parents=True)
        (tmp_path / "toy" / "x" / "1.csv").write_bytes(b"1" * 10)
        download_src(cfg, tmp_path, verbose=False)
        assert st.gets("x/1.csv") == [] and len(st.gets("x/2.csv")) == 1

    def test_imported_table_skipped(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, _ = toy
        (tmp_path / "toy").mkdir()
        (tmp_path / "toy" / "a.parquet").write_bytes(b"")
        download_src(cfg, tmp_path, verbose=False)
        assert st.gets("a.csv") == [] and len(st.gets("sub/b.csv.gz")) == 1

    def test_tables_selection(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, _ = toy
        download_src(cfg, tmp_path, tables=["b"], verbose=False)
        assert st.gets("a.csv") == []
        with pytest.raises(ValueError, match="zzz"):
            download_src(cfg, tmp_path, tables=["zzz"], verbose=False)

    def test_tables_as_string(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, _ = toy
        download_src(cfg, tmp_path, tables="b", verbose=False)
        assert st.gets("a.csv") == [] and len(st.gets("sub/b.csv.gz")) == 1

    def test_default_data_dir(self, toy: Any, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setenv("PRICU_DATA_PATH", str(tmp_path / "base"))
        assert download_src(toy[0], verbose=False) == tmp_path / "base" / "toy"


class TestChecksums:
    def test_mismatch_warns_and_keeps_file(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        _publish(st, files, {"a.csv": "0" * 64, "sub/b.csv.gz": _sha(files["sub/b.csv.gz"])})
        with pytest.warns(DownloadWarning, match="Checksum mismatch for 'a.csv'") as rec:
            out = download_src(cfg, tmp_path, verbose=False)
        assert len(rec) == 1
        assert (out / "a.csv").read_bytes() == files["a.csv"]

    def test_missing_checksum_file_warns(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        del st.files["SHA256SUMS.txt"]
        with pytest.warns(DownloadWarning, match="No SHA256SUMS.txt"):
            out = download_src(cfg, tmp_path, verbose=False)
        assert (out / "a.csv").read_bytes() == files["a.csv"]

    def test_missing_entry_warns(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        _publish(st, files, {"a.csv": _sha(files["a.csv"])})
        with pytest.warns(DownloadWarning, match="'sub/b.csv.gz' of 'toy' is not listed"):
            download_src(cfg, tmp_path, verbose=False)

    @pytest.mark.parametrize("case", ["mismatch", "missing entry", "missing file"])
    def test_warning_points_at_caller(self, toy: Any, tmp_path: Path, case: str) -> None:
        cfg, st, files = toy
        if case == "mismatch":
            _publish(st, files, {"a.csv": "0" * 64, "sub/b.csv.gz": _sha(files["sub/b.csv.gz"])})
        elif case == "missing entry":
            _publish(st, files, {"a.csv": _sha(files["a.csv"])})
        else:
            del st.files["SHA256SUMS.txt"]
        with pytest.warns(DownloadWarning) as rec:
            download_src(cfg, tmp_path, verbose=False)
        assert [w.filename for w in rec] == [__file__]

    @pytest.mark.parametrize("sep", [" ", "  ", " *"])
    def test_checksum_file_formats(self, server: Any, tmp_path: Path, sep: str) -> None:
        # PhysioNet writes "<hash> <path>" (one space); sha256sum writes two,
        # or " *" in binary mode. Paths may have subdirectories.
        url, st = server
        files = {"hosp/admissions.csv.gz": b"h" * 50, "icu/icustays.csv.gz": b"i" * 50}
        st.files.update(files)
        st.files["SHA256SUMS.txt"] = "".join(
            f"{_sha(v)}{sep}{k}\n" for k, v in files.items()
        ).encode()
        cfg = _cfg(
            url,
            {"adm": {"files": "hosp/admissions.csv.gz"}, "icu": {"files": "icu/icustays.csv.gz"}},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", DownloadWarning)
            out = download_src(cfg, tmp_path, verbose=False)
        assert (out / "hosp/admissions.csv.gz").read_bytes() == files["hosp/admissions.csv.gz"]

    def test_checksum_file_http_error(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, _ = toy
        st.status["SHA256SUMS.txt"] = 400
        with pytest.raises(DownloadError, match="SHA256SUMS.txt: HTTP 400"):
            download_src(cfg, tmp_path, verbose=False)


class TestRobustness:
    def test_resume_partial_file(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        part = tmp_path / "toy" / "a.csv.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(files["a.csv"][:1000])
        with warnings.catch_warnings():
            warnings.simplefilter("error", DownloadWarning)
            out = download_src(cfg, tmp_path, verbose=False)
        assert st.gets("a.csv")[0]["Range"] == "bytes=1000-"
        assert (out / "a.csv").read_bytes() == files["a.csv"]
        assert not part.exists()

    def test_server_ignoring_range_restarts(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        st.ignore_range = True
        part = tmp_path / "toy" / "a.csv.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"garbage")
        with warnings.catch_warnings():
            warnings.simplefilter("error", DownloadWarning)
            out = download_src(cfg, tmp_path, verbose=False)
        assert st.gets("a.csv")[0]["Range"] == "bytes=7-"
        assert len(st.gets("a.csv")) == 1  # the 200 body is the whole file: rewritten
        assert (out / "a.csv").read_bytes() == files["a.csv"]

    def test_misaligned_partial_response_restarts(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        st.misaligned_range = True  # 206 from byte 0, whatever was asked
        part = tmp_path / "toy" / "a.csv.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(files["a.csv"][:1000])
        with warnings.catch_warnings():
            warnings.simplefilter("error", DownloadWarning)
            out = download_src(cfg, tmp_path, verbose=False)
        first, second = st.gets("a.csv")
        assert first["Range"] == "bytes=1000-" and "Range" not in second
        assert (out / "a.csv").read_bytes() == files[
            "a.csv"
        ]  # The result contains one complete copy.

    @pytest.mark.parametrize(
        ("header", "parsed"),
        [
            ("bytes 10-99/100", (10, 100)),
            ("bytes 10-99/*", (10, None)),
            ("bytes 10-100/100", None),  # last byte past the total
            ("bytes 10-5/100", None),
            ("bytes */100", None),
            (None, None),
        ],
    )
    def test_content_range_parsing(self, header: str | None, parsed: Any) -> None:
        assert dl._content_range(header) == parsed

    def test_resumed_garbage_is_fetched_again(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        part = tmp_path / "toy" / "a.csv.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"x" * 1000)  # a partial file that is not a prefix of a.csv
        with warnings.catch_warnings():
            warnings.simplefilter("error", DownloadWarning)
            out = download_src(cfg, tmp_path, verbose=False)
        first, second = st.gets("a.csv")
        assert first["Range"] == "bytes=1000-" and "Range" not in second
        assert (out / "a.csv").read_bytes() == files["a.csv"]

    def test_truncated_body_without_length_is_fetched_again(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        st.no_length.add("a.csv")
        st.truncate["a.csv"] = 1  # looks complete: the connection just closes
        with warnings.catch_warnings():
            warnings.simplefilter("error", DownloadWarning)
            out = download_src(cfg, tmp_path, verbose=False)
        assert [("Range" in h) for h in st.gets("a.csv")] == [False, False]
        assert (out / "a.csv").read_bytes() == files["a.csv"]

    def test_truncated_body_without_length_warns_once_retried(
        self, toy: Any, tmp_path: Path
    ) -> None:
        cfg, st, files = toy
        st.no_length.add("a.csv")
        st.truncate["a.csv"] = 99
        with pytest.warns(DownloadWarning, match="Checksum mismatch for 'a.csv'") as rec:
            out = download_src(cfg, tmp_path, verbose=False)
        assert len(rec) == 1 and len(st.gets("a.csv")) == 2  # one retry from scratch
        assert (out / "a.csv").stat().st_size == len(files["a.csv"]) // 2  # kept (ricu)

    def test_stale_part_larger_than_file(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        part = tmp_path / "toy" / "sub" / "b.csv.gz.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"x" * 10_000)  # server answers 416
        out = download_src(cfg, tmp_path, verbose=False)
        assert (out / "sub/b.csv.gz").read_bytes() == files["sub/b.csv.gz"]

    def test_force_discards_partial_file(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        part = tmp_path / "toy" / "a.csv.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"garbage")
        download_src(cfg, tmp_path, force=True, verbose=False)
        assert "Range" not in st.gets("a.csv")[0]

    def test_dropped_connection_is_retried_and_resumed(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        st.truncate["a.csv"] = 1
        out = download_src(cfg, tmp_path, verbose=False)
        reqs = st.gets("a.csv")
        assert len(reqs) == 2 and reqs[1]["Range"] == "bytes=150000-"
        assert (out / "a.csv").read_bytes() == files["a.csv"]

    def test_failure_leaves_no_final_file(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, _ = toy
        st.truncate["a.csv"] = 99
        with pytest.raises(DownloadError, match="a.csv after 3 attempts"):
            download_src(cfg, tmp_path, verbose=False)
        assert not (tmp_path / "toy" / "a.csv").exists()
        assert (tmp_path / "toy" / "a.csv.part").exists()  # kept for resuming

    def test_missing_file_on_server(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, _ = toy
        del st.files["a.csv"]
        with pytest.raises(DownloadError, match="a.csv: HTTP 404"):
            download_src(cfg, tmp_path, verbose=False)
        assert not (tmp_path / "toy" / "a.csv").exists()

    def test_server_error_is_retried(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, _ = toy
        st.status["a.csv"] = 503
        with pytest.raises(DownloadError, match="after 3 attempts"):
            download_src(cfg, tmp_path, verbose=False)
        assert len(st.gets("a.csv")) == 3

    def test_too_many_requests_is_retried(self, toy: Any, tmp_path: Path) -> None:
        cfg, st, files = toy
        st.transient["a.csv"] = [429]
        out = download_src(cfg, tmp_path, verbose=False)
        assert len(st.gets("a.csv")) == 2
        assert (out / "a.csv").read_bytes() == files["a.csv"]


class TestManualSources:
    def test_aumc_manual(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="AmsterdamUMCdb") as exc:
            download_src("aumc", tmp_path, verbose=False)
        msg = str(exc.value)
        assert "numericitems.csv" in msg and str(tmp_path / "aumc") in msg

    def test_mark_command_keeps_the_data_dir(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError) as exc:
            download_src("aumc@1.0.2", data_dir=tmp_path, verbose=False)
        assert f"pricu mark aumc@1.0.2 --data-dir {tmp_path}" in str(exc.value)

    def test_bundled_urls_and_file_names_are_safe(self) -> None:
        for name in list_available_sources():
            cfg = load_src_cfg(name)
            if cfg.url is None:
                continue
            assert cfg.url.startswith("https://"), name
            # /content/ is the HTML landing page; the files are below /files/
            assert "/files/" in cfg.url and "/content/" not in cfg.url, name
            for tbl in cfg.tables.values():
                for f in [*tbl.files, *([tbl.zip_file] if tbl.zip_file else [])]:
                    dl._safe_relpath(f)

    @pytest.mark.parametrize("bad", ["../x", "/etc/x", "a/../../x", "C:/x", "a\\b", "", "."])
    def test_unsafe_paths_rejected(self, bad: str) -> None:
        with pytest.raises(DownloadError):
            dl._safe_relpath(bad)

    def test_safe_path_normalised(self) -> None:
        assert dl._safe_relpath("./a//b.csv") == "a/b.csv"


# --- credentials -------------------------------------------------------------


class _FakeResp(io.BytesIO):
    def __init__(self, data: bytes, status: int = 200) -> None:
        super().__init__(data)
        self.status = status
        self.length = len(data)


class _FakeOpener:
    """Stands in for urllib's opener so HTTPS requests can be inspected offline."""

    def __init__(self, respond: Callable[[urllib.request.Request], _FakeResp]) -> None:
        self.respond = respond
        self.requests: list[urllib.request.Request] = []

    def open(self, req: urllib.request.Request, timeout: float | None = None) -> _FakeResp:
        self.requests.append(req)
        return self.respond(req)


def _http_error(
    req: urllib.request.Request, code: int, url: str | None = None
) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url or req.full_url, code, "denied", email.message.Message(), io.BytesIO()
    )


def _auth(req: urllib.request.Request) -> str | None:
    return req.unredirected_hdrs.get("Authorization") or req.headers.get("Authorization")


HTTPS_URL = "https://physionet.example/files/toy/1.0"


def _install(
    monkeypatch: Any, respond: Callable[[urllib.request.Request], _FakeResp]
) -> _FakeOpener:
    opener = _FakeOpener(respond)
    monkeypatch.setattr(dl, "_build_opener", lambda: opener)
    return opener


def _set_creds(monkeypatch: Any) -> None:
    monkeypatch.setenv("PHYSIONET_USER", USER)
    monkeypatch.setenv("PHYSIONET_PASSWORD", PASSWORD)


def _assert_no_secret(*texts: str) -> None:
    for text in texts:
        for secret in (USER, PASSWORD, TOKEN):
            assert secret not in text


class TestCredentials:
    DATA = b"credentialed bytes"

    def _gated(self, granted: int = 200) -> Callable[[urllib.request.Request], _FakeResp]:
        sums = f"{_sha(self.DATA)}  a.csv\n".encode()

        def respond(req: urllib.request.Request) -> _FakeResp:
            if _auth(req) != f"Basic {TOKEN}":
                raise _http_error(req, 403)
            if granted != 200:
                raise _http_error(req, granted)
            return _FakeResp(sums if req.full_url.endswith("SHA256SUMS.txt") else self.DATA)

        return respond

    def test_env_credentials_sent_preemptively(self, monkeypatch: Any, tmp_path: Path) -> None:
        _set_creds(monkeypatch)
        opener = _install(monkeypatch, self._gated())
        out = download_src(_cfg(HTTPS_URL, {"a": {"files": "a.csv"}}), tmp_path, verbose=False)
        assert (out / "a.csv").read_bytes() == self.DATA
        first, *rest = opener.requests
        assert _auth(first) is None  # anonymous probe first
        assert rest and all(_auth(r) == f"Basic {TOKEN}" for r in rest)
        # unredirected: urllib does not copy it to a redirect target
        assert all("Authorization" not in r.headers for r in rest)
        assert all(USER not in r.full_url and PASSWORD not in r.full_url for r in rest)
        assert first.get_header("User-agent", "").startswith("Wget/")

    def test_ricu_env_names(self, monkeypatch: Any, tmp_path: Path) -> None:
        monkeypatch.setenv("RICU_PHYSIONET_USER", USER)
        monkeypatch.setenv("RICU_PHYSIONET_PASS", PASSWORD)
        _install(monkeypatch, self._gated())
        download_src(_cfg(HTTPS_URL, {"a": {"files": "a.csv"}}), tmp_path, verbose=False)

    def test_no_credentials_available(self, monkeypatch: Any, tmp_path: Path) -> None:
        _install(monkeypatch, self._gated())
        with pytest.raises(PermissionError, match="PHYSIONET_USER and PHYSIONET_PASSWORD"):
            download_src(_cfg(HTTPS_URL), tmp_path, verbose=False)

    def test_denied_download_leaves_no_folder(self, monkeypatch: Any, tmp_path: Path) -> None:
        cfg = SourceConfig.model_validate(
            {**_cfg(HTTPS_URL).model_dump(exclude_unset=True), "version": "1.0"}
        )
        _install(monkeypatch, self._gated())
        with pytest.raises(PermissionError, match="PHYSIONET_USER and PHYSIONET_PASSWORD"):
            download_src(cfg, tmp_path, verbose=False)
        assert not (tmp_path / "toy").exists()

    def test_prompt_only_on_tty(self, monkeypatch: Any, tmp_path: Path) -> None:
        class _Tty(io.StringIO):
            def isatty(self) -> bool:
                return True

        monkeypatch.setattr(sys, "stdin", _Tty())
        monkeypatch.setattr("builtins.input", lambda prompt="": USER)
        monkeypatch.setattr(dl.getpass, "getpass", lambda prompt="": PASSWORD)
        _install(monkeypatch, self._gated())
        out = download_src(_cfg(HTTPS_URL, {"a": {"files": "a.csv"}}), tmp_path, verbose=False)
        assert (out / "a.csv").exists()

    @pytest.mark.parametrize(
        ("code", "name", "phrase"),
        [
            (401, "miiv", "rejected the username or password"),
            (403, "miiv", "must have signed the data use agreement"),
            (403, "hirid", "HiRID: request access on its project page"),
        ],
    )
    def test_denied_messages_hide_secrets(
        self,
        monkeypatch: Any,
        tmp_path: Path,
        caplog: Any,
        capsys: Any,
        code: int,
        name: str,
        phrase: str,
    ) -> None:
        _set_creds(monkeypatch)
        _install(monkeypatch, self._gated(granted=code))
        caplog.set_level("DEBUG")
        with pytest.raises(PermissionError, match=phrase) as exc:
            download_src(_cfg(HTTPS_URL, name=name), tmp_path)
        err = exc.value
        assert "https://physionet.example/content/toy/1.0" in str(err)
        chain = [err, err.__cause__, err.__context__]
        out = capsys.readouterr()
        _assert_no_secret(*(repr(e) for e in chain), *(str(e) for e in chain))
        _assert_no_secret(caplog.text, out.out, out.err)

    def test_credentials_never_sent_over_http(
        self, server: Any, monkeypatch: Any, tmp_path: Path
    ) -> None:
        url, st = server
        st.status["SHA256SUMS.txt"] = 401
        _set_creds(monkeypatch)
        with pytest.raises(PermissionError, match="only sent over HTTPS") as exc:
            download_src(_cfg(url), tmp_path, verbose=False)
        assert all("Authorization" not in h for _, h in st.requests)
        _assert_no_secret(str(exc.value), repr(exc.value))

    def test_denied_after_cross_host_redirect(self, monkeypatch: Any, tmp_path: Path) -> None:
        _set_creds(monkeypatch)

        def respond(req: urllib.request.Request) -> _FakeResp:
            # the opener followed a redirect to another host, which refused
            raise _http_error(req, 401, "https://elsewhere.example/files/toy/1.0/x")

        _install(monkeypatch, respond)
        with pytest.raises(PermissionError, match="redirected to elsewhere.example") as exc:
            download_src(_cfg(HTTPS_URL), tmp_path, verbose=False)
        assert "rejected the username" not in str(exc.value)

    def test_credentials_repr_hidden(self) -> None:
        creds = dl._Credentials(USER, PASSWORD)
        _assert_no_secret(repr(creds), str(creds))

    @pytest.mark.parametrize(
        ("target", "kept"),
        [
            ("https://physionet.example/files/other", True),
            ("https://elsewhere.example/files/other", False),
            ("http://physionet.example/files/other", False),
        ],
    )
    def test_redirect_keeps_auth_only_on_same_https_host(self, target: str, kept: bool) -> None:
        req = urllib.request.Request(f"{HTTPS_URL}/a.csv")
        req.add_unredirected_header("Authorization", f"Basic {TOKEN}")
        new = dl._SameHostRedirect().redirect_request(
            req, io.BytesIO(), 302, "Found", http.client.HTTPMessage(), target
        )
        assert new is not None
        assert (_auth(new) is not None) is kept

    def test_real_opener_drops_auth_on_redirect(self, tmp_path: Path) -> None:
        # Distinct ports let the fixture exercise same-origin and cross-origin
        # redirects. Credentials stay omitted over plain HTTP in both cases.
        servers = [_Server(("127.0.0.1", 0), _Handler) for _ in range(2)]
        for srv in servers:
            srv.state = _State(files={"a.csv": b"payload"})
            threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
        try:
            a, b = (f"http://127.0.0.1:{srv.server_address[1]}{PREFIX}" for srv in servers)
            servers[0].state.redirect = {"self": f"{a}a.csv", "other": f"{b}a.csv"}
            opener = dl._build_opener()
            for path in ("self", "other"):
                req = urllib.request.Request(a + path)
                req.add_unredirected_header("Authorization", f"Basic {TOKEN}")
                with opener.open(req, timeout=10) as resp:
                    assert resp.read() == b"payload"
            first, second = servers
            assert all("Authorization" in h for h in [*first.state.gets("self")])
            assert all("Authorization" in h for h in [*first.state.gets("other")])
            followed = first.state.gets("a.csv") + second.state.gets("a.csv")
            assert len(followed) == 2
            assert all("Authorization" not in h for h in followed)
        finally:
            for srv in servers:
                srv.shutdown()
                srv.server_close()


class TestTls:
    @pytest.fixture
    def contexts(self, monkeypatch: Any) -> list[dict[str, Any]]:
        calls: list[dict[str, Any]] = []
        real = dl.ssl.create_default_context

        def spy(**kwargs: Any) -> Any:
            calls.append(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(dl.ssl, "create_default_context", spy)
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.delenv("SSL_CERT_DIR", raising=False)
        return calls

    def test_verifies_certificates_and_hostname(self, contexts: list[Any]) -> None:
        ctx = dl._ssl_context()
        assert ctx.verify_mode == dl.ssl.CERT_REQUIRED and ctx.check_hostname
        assert contexts == [{"cafile": certifi.where(), "capath": None}]

    def test_ssl_cert_file_overrides_bundle(
        self, contexts: list[Any], monkeypatch: Any, tmp_path: Path
    ) -> None:
        bundle = tmp_path / "proxy-ca.pem"
        bundle.write_bytes(Path(certifi.where()).read_bytes())
        monkeypatch.setenv("SSL_CERT_FILE", str(bundle))
        ctx = dl._ssl_context()
        assert ctx.verify_mode == dl.ssl.CERT_REQUIRED and ctx.check_hostname
        assert contexts == [{"cafile": str(bundle), "capath": None}]

    def test_ssl_cert_dir_overrides_bundle(
        self, contexts: list[Any], monkeypatch: Any, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
        dl._ssl_context()
        assert contexts == [{"cafile": None, "capath": str(tmp_path)}]

    def test_opener_handlers_never_debug(self, monkeypatch: Any) -> None:
        monkeypatch.setattr(http.client.HTTPConnection, "debuglevel", 1)
        opener = dl._build_opener()
        handlers = [
            h
            for h in getattr(opener, "handlers", [])
            if isinstance(h, urllib.request.AbstractHTTPHandler)
        ]
        assert {type(h) for h in handlers} >= {
            urllib.request.HTTPHandler,
            urllib.request.HTTPSHandler,
        }
        assert all(getattr(h, "_debuglevel", None) == 0 for h in handlers)


# --- HiRID-style tar archives ------------------------------------------------


def _tar(members: dict[str, bytes], special: dict[str, bytes] | None = None) -> bytes:
    """A .tar.gz of regular files plus ``special`` members (name -> tar type)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, kind in (special or {}).items():
            info = tarfile.TarInfo(name)
            info.type = kind
            info.linkname = "/etc/passwd" if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE) else ""
            tar.addfile(info)
    return buf.getvalue()


ARCHIVE_TABLES = {
    "general": {"files": "general_table.csv", "zip_file": "reference_data.tar.gz"},
    "ordinal": {"files": "ordinal_vars_ref.csv", "zip_file": "reference_data.tar.gz"},
    "obs": {
        "files": ["obs/csv/part-0.csv", "obs/csv/part-1.csv"],
        "zip_file": "raw_stage/obs_csv.tar.gz",
    },
}


class TestArchives:
    def test_extracts_to_importer_layout(self, server: Any, tmp_path: Path) -> None:
        url, st = server
        ref = {"general_table.csv": b"g", "./ordinal_vars_ref.csv": b"o", "unused.csv": b"u"}
        obs = {"obs/csv/part-0.csv": b"p0", "obs/csv/part-1.csv": b"p1"}
        _publish(st, {"reference_data.tar.gz": _tar(ref), "raw_stage/obs_csv.tar.gz": _tar(obs)})
        with warnings.catch_warnings():
            warnings.simplefilter("error", DownloadWarning)
            out = download_src(_cfg(url, ARCHIVE_TABLES), tmp_path, verbose=False)
        assert (out / "general_table.csv").read_bytes() == b"g"
        assert (out / "ordinal_vars_ref.csv").read_bytes() == b"o"
        assert (out / "obs/csv/part-1.csv").read_bytes() == b"p1"
        assert not (out / "unused.csv").exists()
        assert not (out / ".pricu_download").exists()  # archives removed
        assert len(st.gets("reference_data.tar.gz")) == 1  # shared archive fetched once
        n = len(st.requests)
        download_src(_cfg(url, ARCHIVE_TABLES), tmp_path, verbose=False)
        assert len(st.requests) == n

    def test_path_traversal_rejected(self, server: Any, tmp_path: Path) -> None:
        url, st = server
        evil = _tar({"general_table.csv": b"g", "../evil.csv": b"x"})
        _publish(st, {"reference_data.tar.gz": evil})
        tables = {"general": ARCHIVE_TABLES["general"]}
        data = tmp_path / "data"
        with pytest.raises(DownloadError, match="unsafe member path '../evil.csv'"):
            download_src(_cfg(url, tables), data, verbose=False)
        assert not (data / "evil.csv").exists() and not (tmp_path / "evil.csv").exists()

    @pytest.mark.parametrize("name", ["/abs/evil.csv", "a/../../evil.csv"])
    def test_unsafe_members_rejected(self, tmp_path: Path, name: str) -> None:
        archive = tmp_path / "a.tar.gz"
        archive.write_bytes(_tar({name: b"x"}))
        with pytest.raises(DownloadError, match="unsafe member path"):
            dl._extract(archive, {"evil.csv"}, tmp_path / "out")
        assert not list(tmp_path.rglob("evil.csv"))

    @pytest.mark.parametrize(
        "kind",
        [tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.CHRTYPE, tarfile.FIFOTYPE, tarfile.DIRTYPE],
        ids=["symlink", "hardlink", "char-device", "fifo", "directory"],
    )
    def test_special_member_rejected(self, tmp_path: Path, kind: bytes) -> None:
        archive = tmp_path / "a.tar.gz"
        archive.write_bytes(_tar({}, special={"general_table.csv": kind}))
        with pytest.raises(DownloadError, match="not a regular file"):
            dl._extract(archive, {"general_table.csv"}, tmp_path / "out")
        assert not (tmp_path / "out" / "general_table.csv").exists()

    def test_cleanup_keeps_other_partial_archives(self, server: Any, tmp_path: Path) -> None:
        url, st = server
        ref = _tar({"general_table.csv": b"g"})
        _publish(st, {"reference_data.tar.gz": ref, "raw_stage/obs_csv.tar.gz": b"unused"})
        staging = tmp_path / "toy" / ".pricu_download"
        other = staging / "raw_stage" / "obs_csv.tar.gz.part"
        other.parent.mkdir(parents=True)
        other.write_bytes(b"partial")  # an interrupted download of another archive
        out = download_src(_cfg(url, ARCHIVE_TABLES), tmp_path, tables="general", verbose=False)
        assert (out / "general_table.csv").read_bytes() == b"g"
        assert other.read_bytes() == b"partial"
        assert not (staging / "reference_data.tar.gz").exists()

    def test_summary_counts_only_downloaded_files(
        self, server: Any, tmp_path: Path, caplog: Any
    ) -> None:
        url, st = server
        ref = _tar({"general_table.csv": b"g", "ordinal_vars_ref.csv": b"o"})
        obs = _tar({"obs/csv/part-0.csv": b"p0", "obs/csv/part-1.csv": b"p1"})
        _publish(st, {"reference_data.tar.gz": ref, "raw_stage/obs_csv.tar.gz": obs})
        staging = tmp_path / "toy" / ".pricu_download"
        staging.mkdir(parents=True)
        (staging / "reference_data.tar.gz").write_bytes(ref)  # downloaded, not extracted
        caplog.set_level("INFO", logger="pricu")
        out = download_src(_cfg(url, ARCHIVE_TABLES), tmp_path)
        assert "reference_data.tar.gz (already downloaded)" in caplog.text
        assert "Downloaded 1 file(s)" in caplog.text
        assert st.gets("reference_data.tar.gz") == []
        assert (out / "ordinal_vars_ref.csv").read_bytes() == b"o"
        assert not staging.exists()

    def test_member_missing_from_archive(self, tmp_path: Path) -> None:
        archive = tmp_path / "a.tar.gz"
        archive.write_bytes(_tar({"other.csv": b"x"}))
        with pytest.raises(DownloadError, match="missing from a.tar.gz"):
            dl._extract(archive, {"general_table.csv"}, tmp_path / "out")


# --- command line ------------------------------------------------------------


class TestCli:
    @pytest.fixture
    def calls(self, monkeypatch: Any) -> list[tuple[Any, ...]]:
        rec: list[tuple[Any, ...]] = []
        monkeypatch.setattr(cli, "download_src", lambda *a, **k: rec.append((a, k)))
        return rec

    def test_parses_sources_and_options(self, calls: list[Any], tmp_path: Path) -> None:
        argv = ["download", "mimic_demo", "eicu_demo", "--data-dir", str(tmp_path), "--force"]
        assert cli.main(argv) == 0
        assert calls == [
            (("mimic_demo", tmp_path), {"tables": None, "force": True}),
            (("eicu_demo", tmp_path), {"tables": None, "force": True}),
        ]

    def test_tables(self, calls: list[Any]) -> None:
        assert cli.main(["download", "miiv_demo", "--tables", "patients", "icustays"]) == 0
        assert calls == [
            (("miiv_demo", None), {"tables": ["patients", "icustays"], "force": False})
        ]

    @pytest.mark.parametrize(
        "argv", [[], ["download"], ["download", "a", "b", "--tables", "t"], ["upload", "a"]]
    )
    def test_usage_errors(self, calls: list[Any], argv: list[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        assert exc.value.code == 2 and calls == []

    def test_error_exit_code(self, monkeypatch: Any, capsys: Any) -> None:
        def fail(*a: Any, **k: Any) -> None:
            raise PermissionError("access denied")

        monkeypatch.setattr(cli, "download_src", fail)
        assert cli.main(["download", "miiv"]) == 1
        assert "pricu: error: access denied" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "exc",
        [
            DownloadError("checksums: HTTP 400"),
            urllib.error.URLError("no route"),
            FileNotFoundError("no such dir"),
        ],
    )
    def test_errors_without_traceback(self, monkeypatch: Any, capsys: Any, exc: Any) -> None:
        def fail(*a: Any, **k: Any) -> None:
            raise exc

        monkeypatch.setattr(cli, "download_src", fail)
        assert cli.main(["download", "miiv_demo"]) == 1
        err = capsys.readouterr().err
        assert err.startswith("pricu: error: ") and "Traceback" not in err

    def test_ctrl_c(self, monkeypatch: Any, capsys: Any) -> None:
        def interrupt(*a: Any, **k: Any) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(cli, "download_src", interrupt)
        assert cli.main(["download", "miiv_demo"]) == 130
        assert capsys.readouterr().err == "pricu: interrupted; rerun the same command to resume\n"

    def test_aumc_error_via_cli(self, tmp_path: Path, capsys: Any) -> None:
        assert cli.main(["download", "aumc", "--data-dir", str(tmp_path)]) == 1
        assert "AmsterdamUMCdb" in capsys.readouterr().err

    def test_python_m_pricu(self) -> None:
        r = subprocess.run(
            [sys.executable, "-m", "pricu", "download", "--help"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert r.returncode == 0 and "--data-dir" in r.stdout


def test_exported_from_top_level() -> None:
    assert pricu.download_src is download_src
    assert pricu.DownloadError is DownloadError and pricu.DownloadWarning is DownloadWarning
    assert {"download_src", "DownloadError", "DownloadWarning"} <= set(pricu.__all__)


# --- network (opt-in: pytest -m network) ------------------------------------


@pytest.mark.network
def test_download_miiv_demo(tmp_path: Path) -> None:
    """Download the MIMIC-IV demo and check file names and sizes only."""
    cfg = load_src_cfg("miiv_demo")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DownloadWarning)
        out = download_src("miiv_demo", tmp_path, verbose=False)
    expected = {f for tbl in cfg.tables.values() for f in tbl.files}
    for rel in expected:
        assert (out / rel).stat().st_size > 0, rel
    assert (out / "LICENSE.txt").exists()
    assert not list(out.rglob("*.part"))
    assert download_src("miiv_demo", tmp_path, verbose=False) == out  # no-op rerun


class TestVersionFolder:
    @staticmethod
    def _versioned(url: str) -> SourceConfig:
        return SourceConfig.model_validate(
            {
                "name": "toy",
                "version": "1.0",
                "url": url,
                "id_cfg": {"icustay": {"id": "id", "position": 1}},
                "tables": {
                    "a": {"files": "a.csv", "cols": {"id": {"name": "id", "spec": "col_integer"}}}
                },
            }
        )

    def test_marker_raw_after_download(self, server: Any, tmp_path: Path) -> None:
        url, st = server
        _publish(st, {"a.csv": b"id\n1\n"})
        out = download_src(self._versioned(url), tmp_path, verbose=False)
        assert out == tmp_path / "toy" / "v1_0"
        marker = read_marker(out)
        assert marker is not None and marker["state"] == "raw"

    def test_missing_column_keeps_downloading(self, server: Any, tmp_path: Path) -> None:
        url, st = server
        _publish(st, {"a.csv": b"other\n1\n"})
        with pytest.raises(SourceVersionError, match=r"a: column\(s\) \['id'\] missing from a.csv"):
            download_src(self._versioned(url), tmp_path, verbose=False)
        marker = read_marker(tmp_path / "toy" / "v1_0")
        assert marker is not None and marker["state"] == "downloading"

    def test_stalled_downloading_folder_moves_to_raw(self, tmp_path: Path) -> None:
        # Recover the download state from the existing files without a network request.
        cfg = self._versioned("https://example.invalid/toy/1.0/")
        folder = tmp_path / "toy" / "v1_0"
        folder.mkdir(parents=True)
        (folder / "a.csv").write_text("id\n1\n")
        write_marker(folder, new_marker(cfg, "downloading"))
        assert download_src(cfg, tmp_path, verbose=False) == folder
        marker = read_marker(folder)
        assert marker is not None and marker["state"] == "raw"

    def test_stalled_folder_with_a_missing_column_stays_downloading(self, tmp_path: Path) -> None:
        cfg = self._versioned("https://example.invalid/toy/1.0/")
        folder = tmp_path / "toy" / "v1_0"
        folder.mkdir(parents=True)
        (folder / "a.csv").write_text("other\n1\n")
        write_marker(folder, new_marker(cfg, "downloading"))
        with pytest.raises(SourceVersionError, match=r"column\(s\) \['id'\] missing from a.csv"):
            download_src(cfg, tmp_path, verbose=False)
        marker = read_marker(folder)
        assert marker is not None and marker["state"] == "downloading"

    def test_stalled_folder_whose_file_vanished_stays_downloading(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = self._versioned("https://example.invalid/toy/1.0/")
        folder = tmp_path / "toy" / "v1_0"
        folder.mkdir(parents=True)
        (folder / "a.csv").write_text("id\n1\n")
        write_marker(folder, new_marker(cfg, "downloading"))
        real_lock = dl.import_lock

        @contextlib.contextmanager
        def file_vanishes_first(base: Path) -> Iterator[None]:
            (folder / "a.csv").unlink()  # after the no-download decision, before the lock
            with real_lock(base):
                yield

        monkeypatch.setattr(dl, "import_lock", file_vanishes_first)
        download_src(cfg, tmp_path, verbose=False)
        marker = read_marker(folder)
        assert marker is not None and marker["state"] == "downloading"
