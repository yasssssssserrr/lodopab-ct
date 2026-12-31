import http.server
import io
import threading
import zipfile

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
