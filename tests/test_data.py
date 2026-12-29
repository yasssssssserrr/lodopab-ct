import threading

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
