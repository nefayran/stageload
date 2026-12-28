import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import office_check  # noqa: E402

FAKE_PORT = Path(__file__).parent / "fake_port"


def pytest_configure(config):
    """Card 10762 (audit H5): `scripts/check` sets OFFICE_TEST_GUARD=1; then no test can start a live tool (a model, the
    phone, ssh, a deploy) and stdin is closed. Without it the tests run as before."""
    if office_check.active():
        office_check.install()


@pytest.fixture(autouse=True)
def _time_limit():
    """Under the guard a test that runs longer than the limit fails, instead of hanging the whole run."""
    if not office_check.active():
        yield
        return
    import signal

    def cut(signum, frame):
        raise TimeoutError(f"office check: a test ran longer than {office_check.LIMIT_S} s")

    signal.signal(signal.SIGALRM, cut)
    signal.alarm(office_check.LIMIT_S)
    try:
        yield
    finally:
        signal.alarm(0)


@pytest.fixture(autouse=True)
def _no_lane_hold(monkeypatch):
    """Runs of different owners follow each other in most tests: no hold between them, unless a
    test sets one."""
    monkeypatch.setenv("STAGELOAD_HOLD_S", "0")


@pytest.fixture(autouse=True)
def _isolate_disk_floors(monkeypatch):
    """Test jobs use tiny files, often on a tmpfs smaller than the 8 GiB emergency floor.
    Subprocesses inherit these settings. Disk gate tests supply their own readings and thresholds.
    """
    monkeypatch.setenv("STAGELOAD_GATE_DISK_GB", "0")
    monkeypatch.setenv("STAGELOAD_GATE_HEAVY_DISK_GB", "0")


# the absolute memory gate and pause, off: most tests fake swap of 10 GB or more, and the ones that
# run real commands read the real machine. The tests of the gate turn it back on
GATE_OFF = {"STAGELOAD_GATE_SWAP_GB": "100000", "STAGELOAD_GATE_COMPRESSOR_GB": "100000",
            "STAGELOAD_GATE_LEVEL": "0", "STAGELOAD_PAUSE_SWAP_GB": "100000",
            "STAGELOAD_PAUSE_COMPRESSOR_GB": "100000", "STAGELOAD_PAUSE_LEVEL": "0"}


@pytest.fixture(autouse=True)
def _one_ram_slot(monkeypatch):
    """Most tests are of one run at a time per lane; the tests of a second ram run set 2."""
    monkeypatch.setenv("STAGELOAD_RAM_SLOTS", "1")
    monkeypatch.setenv("STAGELOAD_LIGHT_SLOTS", "1")
    monkeypatch.setenv("STAGELOAD_WIN_SLOTS", "1")


@pytest.fixture(autouse=True)
def _no_memory_gate(monkeypatch):
    for name, value in GATE_OFF.items():
        monkeypatch.setenv(name, value)


@pytest.fixture
def fake_system_io(monkeypatch):
    from stageload import queue
    from stageload.guard import GuardIO

    io = GuardIO(level=lambda: 90, swap_used=lambda: 0, processes=lambda: [], log=lambda line: None)
    monkeypatch.setattr(queue, "system_io", lambda: io)
    return io


def _forget_port_modules():
    for name in list(sys.modules):
        if name == "generate_mps" or name == "pixal3d" or name.startswith("pixal3d."):
            del sys.modules[name]


@pytest.fixture
def fake_port_dir():
    _forget_port_modules()
    saved = list(sys.path)
    yield FAKE_PORT
    sys.path[:] = saved
    _forget_port_modules()


@pytest.fixture
def fake_port(fake_port_dir):
    from stageload.pixal3d.port import load_port

    port = load_port(fake_port_dir, warn=lambda message: None)
    port.gm.load_runtime_deps()
    return port


@pytest.fixture
def fake_models(fake_port):
    return fake_port.models_module
