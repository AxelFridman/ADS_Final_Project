import functools
import hashlib
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from spindlebench.datasets import download


class RangeHandler(SimpleHTTPRequestHandler):
    requests: ClassVar[list[str]] = []

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        RangeHandler.requests.append(f"HEAD {self.path}")
        super().do_HEAD()

    def do_GET(self):
        RangeHandler.requests.append(f"GET {self.path} {self.headers.get('Range')}")
        target = Path(self.translate_path(self.path))
        header = self.headers.get("Range")
        if header is None or not target.is_file():
            super().do_GET()
            return
        start = int(header.split("=")[1].split("-")[0])
        payload = target.read_bytes()[start:]
        self.send_response(206)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def server(tmp_path):
    served = tmp_path / "served"
    served.mkdir()
    RangeHandler.requests = []
    handler = functools.partial(RangeHandler, directory=str(served))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield served, f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()
    httpd.server_close()


def test_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"abc" * 1000)
    assert download.sha256(path) == hashlib.sha256(b"abc" * 1000).hexdigest()


def test_download_file_fetches_new_files(server, tmp_path):
    served, url = server
    (served / "data.bin").write_bytes(bytes(range(256)) * 100)
    target = download.download_file(url + "data.bin", tmp_path / "out" / "data.bin")
    assert target.read_bytes() == bytes(range(256)) * 100
    assert not (tmp_path / "out" / "data.bin.part").exists()


def test_download_file_resumes_partial_files_with_ranges(server, tmp_path):
    served, url = server
    payload = bytes(range(256)) * 100
    (served / "data.bin").write_bytes(payload)
    destination = tmp_path / "data.bin"
    (tmp_path / "data.bin.part").write_bytes(payload[:1000])
    download.download_file(url + "data.bin", destination)
    assert destination.read_bytes() == payload
    assert "GET /data.bin bytes=1000-" in RangeHandler.requests


def test_download_file_skips_complete_files(server, tmp_path):
    served, url = server
    (served / "data.bin").write_bytes(b"x" * 50)
    destination = tmp_path / "data.bin"
    destination.write_bytes(b"x" * 50)
    download.download_file(url + "data.bin", destination)
    assert RangeHandler.requests == ["HEAD /data.bin"]


def test_download_file_gives_up_after_retries(server, tmp_path):
    _, url = server
    with pytest.raises(RuntimeError):
        download.download_file(
            url + "missing.bin", tmp_path / "missing.bin", retries=2, backoff=0.0
        )


def test_download_many_reports_failures(server, tmp_path):
    served, url = server
    (served / "a.bin").write_bytes(b"a")
    sources = [
        download.Source(url + "a.bin", tmp_path / "a.bin"),
        download.Source(url + "b.bin", tmp_path / "b.bin"),
    ]
    with pytest.raises(RuntimeError, match=r"b\.bin"):
        download.download_many(sources, workers=2, retries=1, backoff=0.0)
    assert (tmp_path / "a.bin").read_bytes() == b"a"


def test_parse_listing_keeps_unique_telemetry_files():
    html = (
        '<a href="ST7011J0-PSG.edf">x</a><a href="ST7011JP-Hypnogram.edf">y</a>'
        '<a href="ST7011J0-PSG.edf">x</a><a href="SC4001E0-PSG.edf">z</a><a href="../">up</a>'
    )
    assert download.parse_listing(html) == ["ST7011J0-PSG.edf", "ST7011JP-Hypnogram.edf"]


def test_checksums_are_read_with_prefix_and_verified(tmp_path):
    folder = tmp_path / "sleep-telemetry"
    folder.mkdir()
    (folder / "good.edf").write_bytes(b"good")
    (folder / "bad.edf").write_bytes(b"tampered")
    sums_file = tmp_path / "SHA256SUMS.txt"
    sums_file.write_text(
        f"{hashlib.sha256(b'good').hexdigest()} sleep-telemetry/good.edf\n"
        f"{hashlib.sha256(b'bad').hexdigest()} sleep-telemetry/bad.edf\n"
        f"{hashlib.sha256(b'gone').hexdigest()} sleep-telemetry/gone.edf\n"
        f"{hashlib.sha256(b'other').hexdigest()} sleep-cassette/other.edf\n"
    )
    sums = download.read_checksums(sums_file, prefix="sleep-telemetry/")
    assert set(sums) == {"good.edf", "bad.edf", "gone.edf"}
    assert download.verify_checksums(folder, sums) == ["bad.edf", "gone.edf"]


def test_sources_point_to_the_published_locations(tmp_path):
    dreams = download.dreams_sources(tmp_path)
    assert dreams[0].url.endswith("DatabaseSpindles.rar/content")
    assert any("Dreams%20License.txt" in source.url for source in dreams)
    listing = '<a href="ST7011J0-PSG.edf"></a><a href="ST7011JP-Hypnogram.edf"></a>'
    sleep = download.sleep_edf_sources(tmp_path, listing=listing)
    names = [source.destination.name for source in sleep]
    assert names[: len(download.SLEEP_EDF_FILES)] == list(download.SLEEP_EDF_FILES)
    assert names[-2:] == ["ST7011JP-Hypnogram.edf", "ST7011J0-PSG.edf"]
    assert sleep[-1].destination.parent.name == download.TELEMETRY_FOLDER


def test_cassette_sources_keep_only_cassette_nights(tmp_path):
    listing = (
        '<a href="SC4001E0-PSG.edf"></a><a href="SC4001EC-Hypnogram.edf"></a>'
        '<a href="ST7011J0-PSG.edf"></a>'
    )
    sources = download.sleep_edf_sources(tmp_path, listing=listing, folder=download.CASSETTE_FOLDER)
    names = [source.destination.name for source in sources]
    assert "SC-subjects.xls" in names
    assert names[-2:] == ["SC4001EC-Hypnogram.edf", "SC4001E0-PSG.edf"]
    assert "ST7011J0-PSG.edf" not in names
    assert sources[-1].url == download.PHYSIONET_URL + "sleep-cassette/SC4001E0-PSG.edf"
    assert sources[-1].destination == tmp_path / "sleep-cassette" / "SC4001E0-PSG.edf"


def test_flatten_lifts_a_single_nested_folder(tmp_path):
    nested = tmp_path / "DatabaseSpindles"
    nested.mkdir()
    (nested / "excerpt1.txt").write_text("x")
    download.flatten(tmp_path)
    assert (tmp_path / "excerpt1.txt").exists()
    assert not nested.exists()


def test_extract_rar_reports_missing_tools(tmp_path, monkeypatch):
    monkeypatch.setattr(download.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="no tool"):
        download.extract_rar(tmp_path / "archive.rar", tmp_path / "out")


def test_a7_example_is_pinned_to_a_commit(tmp_path):
    sources = download.a7_example_sources(tmp_path)
    assert all("/e67b6372c96b4d242ba96c18eb6b68d3266bf605/" in source.url for source in sources)
    assert (tmp_path / "input" / "EEGvector.mat") in [source.destination for source in sources]
