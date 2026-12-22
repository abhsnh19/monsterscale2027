"""pageio: every platform branch, driven on this machine with monkeypatch."""

import ctypes
import os
import sys
import types

import numpy as np
import pytest

from hnsw_cliff import pageio
from hnsw_cliff.hnsw import HNSW
from hnsw_cliff.layout import ColocatedLayout, Layout, make_layouts
from hnsw_cliff.pageio import UncachedReader, calibrate, index_bytes, io_curve, write_index
from hnsw_cliff.replay import FaultModel


@pytest.fixture
def graph():
    rng = np.random.default_rng(0)
    h = HNSW(8, M=4, ef_construction=16, seed=1, capacity=40)
    for x in rng.normal(size=(40, 8)):
        h.add(x)
    return h


@pytest.fixture
def index_file(tmp_path, graph):
    lay = ColocatedLayout(graph.n, graph.dim, graph.M)
    path = tmp_path / "idx.bin"
    write_index(graph, lay, path)
    return path, lay


def _platform(monkeypatch, name):
    monkeypatch.setattr(pageio, "sys", types.SimpleNamespace(platform=name))


def test_index_bytes_rejects_mismatch_and_unknown_layout(graph):
    with pytest.raises(ValueError, match="does not match"):
        index_bytes(graph, ColocatedLayout(graph.n + 1, graph.dim, graph.M))

    class Other(Layout):
        total_bytes = 4096

    with pytest.raises(TypeError):
        index_bytes(graph, Other("other", graph.n, graph.dim, graph.M, 4096))


def test_pgvector_bytes_empty_graph():
    h = HNSW(4, M=2, capacity=1)
    lay = make_layouts(0, 4, 2, levels=np.zeros(0, dtype=np.int64))["pgvector"]
    buf = index_bytes(h, lay)
    assert len(buf) == lay.total_pages * lay.page


def test_pgvector_bytes_with_toast():
    rng = np.random.default_rng(1)
    h = HNSW(600, M=2, ef_construction=8, seed=1, capacity=3)  # 600 floats push the row into TOAST
    for x in rng.normal(size=(3, 600)):
        h.add(x)
    lay = make_layouts(3, 600, 2, levels=h.levels)["pgvector"]
    assert lay.toast_chunks
    assert len(index_bytes(h, lay)) == lay.total_pages * lay.page


def test_write_index_with_fadvise(monkeypatch, tmp_path, graph):
    calls = []
    monkeypatch.setattr(os, "posix_fadvise", lambda *a: calls.append(a), raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    _platform(monkeypatch, "linux")
    lay = ColocatedLayout(graph.n, graph.dim, graph.M)
    n = write_index(graph, lay, tmp_path / "f.bin")
    assert n == lay.total_pages * lay.page and calls


@pytest.fixture
def fake_darwin(monkeypatch):
    """macOS as pageio sees it, on any OS: sys.platform and an fcntl that records F_NOCACHE."""
    calls = []
    _platform(monkeypatch, "darwin")
    monkeypatch.setitem(sys.modules, "fcntl", types.SimpleNamespace(fcntl=lambda fd, cmd, arg: calls.append((cmd, arg))))
    return calls


def test_darwin_reader(index_file, fake_darwin):
    path, lay = index_file
    with UncachedReader(path, lay.page) as rd:
        assert rd.mode == "F_NOCACHE"
        assert rd.read_page(0) == path.read_bytes()[: lay.page]
    assert fake_darwin == [(pageio.F_NOCACHE, 1)]


def test_darwin_write_index_bypasses_the_cache(tmp_path, graph, fake_darwin):
    lay = ColocatedLayout(graph.n, graph.dim, graph.M)
    out = tmp_path / "darwin.bin"
    assert write_index(graph, lay, out) == out.stat().st_size
    assert fake_darwin == [(pageio.F_NOCACHE, 1)]


def test_linux_o_direct(monkeypatch, index_file):
    path, lay = index_file
    _platform(monkeypatch, "linux")
    monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
    with UncachedReader(path, lay.page) as rd:
        assert rd.mode == "O_DIRECT"
        assert rd.read_page(0) == path.read_bytes()[: lay.page]


def test_linux_o_direct_refused(monkeypatch, index_file):
    path, lay = index_file
    _platform(monkeypatch, "linux")
    monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
    real_open = os.open

    def fake_open(p, flags, *a):
        if flags == os.O_RDONLY | os.O_DIRECT and not getattr(fake_open, "done", False):
            fake_open.done = True
            raise OSError(22, "EINVAL")
        return real_open(p, flags, *a)

    monkeypatch.setattr(pageio.os, "open", fake_open)
    with UncachedReader(path, lay.page) as rd:
        assert rd.mode.startswith("fadvise-dontneed (O_DIRECT refused)")


def test_other_platform_with_and_without_fadvise_and_pread(monkeypatch, index_file):
    path, lay = index_file
    expect = path.read_bytes()[lay.page : 2 * lay.page]
    _platform(monkeypatch, "sunos5")
    monkeypatch.setattr(os, "posix_fadvise", lambda *a: None, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    with UncachedReader(path, lay.page) as rd:
        assert rd.mode == "fadvise-dontneed (best effort)"
        assert rd.read_page(1) == expect
    monkeypatch.delattr(os, "posix_fadvise")
    monkeypatch.delattr(os, "pread")
    with UncachedReader(path, lay.page) as rd:
        assert rd.mode == "cached (no bypass)"
        assert rd.read_page(1) == expect


class _Fn:
    def __init__(self, fn):
        self.fn = fn
        self.restype = None
        self.argtypes = None

    def __call__(self, *a):
        return self.fn(*a)


class _FakeKernel32:
    """Stands in for kernel32 so the Windows reader's logic runs on any OS."""

    def __init__(self, data: bytes, handle=7, fail_seek=False, fail_read=False):
        self.data, self.pos, self.closed = data, 0, False
        self.reader = None
        self.CreateFileW = _Fn(lambda *a: handle)
        self.SetFilePointerEx = _Fn(self._seek if not fail_seek else (lambda *a: 0))
        self.ReadFile = _Fn(self._read if not fail_read else (lambda *a: 0))
        self.CloseHandle = _Fn(self._close)

    def _seek(self, h, off, _new, _how):
        self.pos = off
        return 1

    def _read(self, h, addr, n, _pn, _ov):
        chunk = self.data[self.pos : self.pos + n]
        ctypes.memmove(addr, chunk, len(chunk))
        self.reader._win.nread.value = len(chunk)
        return 1

    def _close(self, h):
        self.closed = True


@pytest.fixture
def fake_windows(monkeypatch):
    _platform(monkeypatch, "win32")
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    monkeypatch.setattr(ctypes, "WinError", lambda code=None: OSError(code, "win"), raising=False)

    def install(k32):
        monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: k32, raising=False)
        return k32

    return install


def test_windows_reader(fake_windows, index_file):
    path, lay = index_file
    data = path.read_bytes()
    k32 = fake_windows(_FakeKernel32(data))
    rd = UncachedReader(path, lay.page)
    k32.reader = rd
    assert rd.mode == "FILE_FLAG_NO_BUFFERING"
    assert rd.read_page(1) == data[lay.page : 2 * lay.page]
    rd.close()
    assert k32.closed


def test_windows_reader_errors(fake_windows, index_file):
    path, lay = index_file
    fake_windows(_FakeKernel32(b"", handle=None))
    with pytest.raises(OSError):
        UncachedReader(path, lay.page)
    fake_windows(_FakeKernel32(b"", fail_seek=True))
    rd = UncachedReader(path, lay.page)
    with pytest.raises(OSError):
        rd.read_page(0)
    fake_windows(_FakeKernel32(b"", fail_read=True))
    rd = UncachedReader(path, lay.page)
    with pytest.raises(OSError):
        rd.read_page(0)


def test_calibrate_and_io_curve(index_file, fake_darwin):
    path, lay = index_file
    pages = [np.arange(lay.total_pages)] * 4
    model = FaultModel(pages, 2, lay.total_pages, pinned=np.arange(lay.total_pages - 1))
    with UncachedReader(path, lay.page) as rd:
        c = calibrate(rd, lay.total_pages, n_reads=20)
        assert c["n_reads"] == 20 and c["mode"] == "F_NOCACHE"
        rows = io_curve(rd, model, [1.0, 0.1], 2)
    assert rows[1] == {"cache_ratio": 0.1, "feasible": False}
    assert rows[0]["feasible"] and rows[0]["queries"] == 2


def test_write_index_without_posix_fadvise(tmp_path, graph, monkeypatch):
    # Linux has posix_fadvise and macOS and Windows do not; run the no-fadvise path everywhere.
    monkeypatch.delattr(os, "posix_fadvise", raising=False)
    lay = ColocatedLayout(graph.n, graph.dim, graph.M)
    out = tmp_path / "nofadvise.bin"
    assert write_index(graph, lay, out) == out.stat().st_size
