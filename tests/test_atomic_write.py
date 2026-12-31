"""Status files are replaced while the web server may be reading them."""

import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab.core import recording_telemetry as telemetry


def fail_replace(monkeypatch, failures):
    real, calls = Path.replace, []

    def replace(self, target):
        calls.append(target)
        if len(calls) <= failures:
            raise PermissionError("file is open")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    return calls


def test_windows_retries_while_a_reader_has_the_file_open(tmp_path, monkeypatch):
    # Patch only this module's view of os: pathlib must keep the native flavour.
    monkeypatch.setattr(telemetry, "os", SimpleNamespace(name="nt"))
    calls = fail_replace(monkeypatch, 2)
    telemetry.atomic_write(tmp_path / "status.json", b"new")
    assert len(calls) == 3
    assert (tmp_path / "status.json").read_bytes() == b"new"


@pytest.mark.parametrize("name", ["nt", "posix"])
def test_permanent_refusal_is_reported_and_keeps_the_old_file(tmp_path, monkeypatch, name):
    path = tmp_path / "status.json"
    path.write_bytes(b"old")
    monkeypatch.setattr(telemetry, "os", SimpleNamespace(name=name))
    monkeypatch.setattr(telemetry, "REPLACE_TIMEOUT_S", 0.03)
    calls = fail_replace(monkeypatch, 10**6)
    with pytest.raises(PermissionError):
        telemetry.atomic_write(path, b"new")
    assert path.read_bytes() == b"old"
    assert (len(calls) == 1) == (name == "posix")


@pytest.mark.skipif(os.name != "nt", reason="Native Windows file sharing rules")
def test_native_windows_reader_does_not_break_the_writer(tmp_path):
    path = tmp_path / "status.json"
    path.write_bytes(b"old")
    opened = threading.Event()

    def read():
        with path.open("rb"):
            opened.set()
            time.sleep(0.1)

    reader = threading.Thread(target=read)
    reader.start()
    assert opened.wait(5)
    telemetry.atomic_write(path, b"new")
    reader.join()
    assert path.read_bytes() == b"new"
