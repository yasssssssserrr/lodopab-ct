import hashlib
import http.server
import io
import threading
import zipfile

import numpy as np
import pytest

import data


def test_a_file_that_is_being_read_is_replaced_afterwards(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(b"old")
    reader = open(path, "rb")
    threading.Timer(1, reader.close).start()
    data.atomic_write(str(path), lambda f: f.write(b"new"))
    assert path.read_bytes() == b"new" and not (tmp_path / "weights.tmp").exists()


def test_a_failed_write_keeps_the_old_file(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(b"old")

    def fail(f):
        f.write(b"half")
        raise OSError("disk full")

    try:
        data.atomic_write(str(path), fail)
    except OSError:
        pass
    assert path.read_bytes() == b"old"


@pytest.fixture
def server():
    """Serves one zip with byte ranges. The first range request gets the answer of a busy server."""
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a", b"first" * 5000)
        z.writestr("b", bytes(range(256)) * 300)
    body, seen = packed.getvalue(), []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self):
            seen.append(self.headers["Range"])
            first, last = map(int, seen[-1][6:].split("-"))
            part = body[first : last + 1]
            self.send_response(429 if len(seen) == 1 else 206)
            self.send_header("Retry-After", "0")
            self.send_header("Content-Length", str(len(part)))
            self.end_headers()
            self.wfile.write(part)

        def log_message(self, *args):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/x.zip", seen
    s.shutdown()


def test_zip_members_arrive_whole_with_one_request_each_from_a_busy_server(server, monkeypatch):
    url, seen = server
    monkeypatch.setattr(data, "zip_url", lambda split: url)
    members = data.zip_directory("any")
    before = len(seen)
    assert data.read_member(url, members["a"]) == b"first" * 5000
    assert data.read_member(url, members["b"]) == bytes(range(256)) * 300
    assert len(seen) == before + 2
    members["a"].CRC += 1
    with pytest.raises(OSError, match="damaged"):
        data.read_member(url, members["a"])


def test_photon_counts_survive_the_way_through_the_published_logarithm():
    counts = np.arange(0, 6000)
    post_log = (-np.log(np.maximum(counts, data.ZERO_COUNT) / data.PHOTONS) / data.MU_MAX).astype(np.float32)
    assert np.array_equal(data.to_counts(post_log), counts)
    with pytest.raises(ValueError, match="not integer"):
        data.to_counts(-np.log(np.array([100.5]) / data.PHOTONS) / data.MU_MAX)


def test_images_are_stored_to_half_a_step_and_only_inside_their_range():
    image = np.linspace(0, 1, 1001, dtype=np.float32)
    assert np.abs(data.to_uint16(image) / 65535 - image).max() < 0.51 / 65535
    for wrong in (-0.01, 1.01):
        with pytest.raises(ValueError, match="outside"):
            data.to_uint16(np.array([0.5, wrong]))


def test_starting_weights_with_another_checksum_are_refused(tmp_path, monkeypatch):
    (tmp_path / "source").write_bytes(b"weights")
    monkeypatch.setattr(data, "DATA", str(tmp_path))
    monkeypatch.setattr(data, "DRUNET", str(tmp_path / "drunet"))
    monkeypatch.setattr(data, "DRUNET_URL", (tmp_path / "source").as_uri())
    with pytest.raises(SystemExit, match="sha256"):
        data.fetch_weights()
    assert not (tmp_path / "drunet").exists()
    monkeypatch.setattr(data, "DRUNET_SHA256", hashlib.sha256(b"weights").hexdigest())
    data.fetch_weights()
    assert (tmp_path / "drunet").read_bytes() == b"weights"
