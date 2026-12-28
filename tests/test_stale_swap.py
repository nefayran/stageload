"""Swap over the start gate does not hold a start when the Mac is idle: no local queue job runs,
the level is at the gate or over it and the compressor is under its gate.

Up to 3.9 h a day of start time was lost to stale swap with no big render running. The pause and kill
rules are unchanged.
"""

import json
import os
import sys
import time

import pytest

from stageload import queue
from stageload.guard import GuardConfig, GuardIO
from stageload.queue import run_queued

GB = 2**30
GATE = {"STAGELOAD_GATE_SWAP_GB": "6", "STAGELOAD_GATE_COMPRESSOR_GB": "8",
        "STAGELOAD_GATE_LEVEL": "35", "STAGELOAD_PAUSE_LEVEL": "25"}
TRUE = [sys.executable, "-c", "pass"]


@pytest.fixture
def gate(monkeypatch):
    for name, value in GATE.items():
        monkeypatch.setenv(name, value)
    for name in ("STAGELOAD_REMOTE_LANES", "STAGELOAD_RESERVE_GB", "STAGELOAD_SMALL_JOB_GB",
                 "STAGELOAD_GATE_STALE_SWAP_LEVEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(queue, "_ram", lambda: 48 * GB)


def _run(tmp_path, logs, swap=int(9.4 * GB), compressor=5 * GB, level=60, **kw):
    io = GuardIO(level=lambda: level, swap_used=lambda: swap, processes=lambda: [],
                 log=logs.append, compressor=lambda: compressor)
    return run_queued(TRUE, GuardConfig(poll=0.05, start_timeout=0.4, wait_free=0), io=io,
                      home=tmp_path, trace=None, who="w09-draft", mem_peak=4 * GB, **kw)


def _running(home, lane, who="box-c003"):
    lane_dir = home / "queue" / lane
    lane_dir.mkdir(parents=True, exist_ok=True)
    (lane_dir / f"{time.time_ns():020d}-{os.getpid()}.json").write_text(json.dumps(
        {"pid": os.getpid(), "who": who, "lane": lane, "state": "running", "mem_peak": 0}))


def test_stale_swap_on_an_idle_mac_does_not_hold_the_start(tmp_path, gate):
    logs = []
    assert _run(tmp_path, logs) == 0
    note = next(line for line in logs if "starting although" in line)
    assert "swap 9.4 GB > 6.0 GB, but no local queue job runs" in note and "stale" in note


def test_a_remote_job_does_not_make_the_mac_busy(tmp_path, gate):
    _running(tmp_path, "win", "omb-cugan")
    logs = []
    assert _run(tmp_path, logs) == 0


@pytest.mark.parametrize("why, kw", [
    ("a local queue job runs and the level is under the 35 % stale level", {"level": 34}),
    ("the level is under the gate", {"level": 30}),
    ("the compressor is over its stale ceiling", {"compressor": 25 * GB}),
])
def test_swap_still_holds_the_start_otherwise(tmp_path, gate, why, kw):
    if why.startswith("a local queue job runs"):
        _running(tmp_path, "light")
    logs = []
    assert _run(tmp_path, logs, **kw) == 4, why
    wait = next(line for line in logs if "waiting for memory" in line)
    assert "swap 9.4 GB > 6.0 GB" in wait


def test_a_small_job_on_an_idle_mac_is_let_through_too(tmp_path, gate):
    logs = []
    io = GuardIO(level=lambda: 60, swap_used=lambda: 9 * GB, processes=lambda: [],
                 log=logs.append, compressor=lambda: 2 * GB)
    assert run_queued(TRUE, GuardConfig(poll=0.05, start_timeout=0.4, wait_free=0), io=io,
                      home=tmp_path, trace=None, who="hq-lockfile", lane="light",
                      mem_peak=GB // 2) == 0


def _run_limited(tmp_path, logs, swap=int(7.6 * GB), compressor=int(1.3 * GB), level=90):
    io = GuardIO(level=lambda: level, swap_used=lambda: swap, processes=lambda: [],
                 log=logs.append, compressor=lambda: compressor)
    config = GuardConfig(poll=0.05, start_timeout=0.4, wait_free=0, swap_limit=6 * GB, swap_budget=3 * GB)
    return run_queued(TRUE, config, io=io, home=tmp_path, trace=None, who="now-chunk", mem_peak=GB)


def test_a_runs_own_swap_limit_does_not_hold_on_an_idle_mac(tmp_path, gate):
    # 2026-10-26: a long job's chunk (--swap-limit 6G --swap-budget 3G) waited on «swap 7.6 GB + budget 3.0 GB > limit
    # 6.0 GB» with
    # the Mac idle (90 % free, compressor 1.3 GB), 67 jobs behind it: the idle rule now covers that check too
    logs = []
    assert _run_limited(tmp_path, logs) == 0
    assert not any("swap 7.6 GB + budget" in line for line in logs)


def test_a_runs_own_swap_limit_still_holds_when_a_job_runs(tmp_path, gate):
    _running(tmp_path, "light")
    logs = []
    assert _run_limited(tmp_path, logs, level=34) == 4
    assert any("swap 7.6 GB + budget 3.0 GB > limit 6.0 GB" in line for line in logs)


def test_a_full_disk_holds_a_new_start(tmp_path, gate, monkeypatch):
    monkeypatch.delenv("STAGELOAD_GATE_DISK_GB")  # Exercise the production default of 8 GiB.
    monkeypatch.setattr(queue, "disk_free", lambda home: int(7.4 * GB))
    logs = []
    assert _run(tmp_path, logs, swap=0) == 4
    assert any("disk: 7.4 GiB free < 8 GiB" in line for line in logs)


def test_a_heavy_start_waits_under_40_gib_and_says_so(tmp_path, gate, monkeypatch):
    # 25.11: the Mac sat at 18 GB free and every lane kept starting H3 and film builds
    monkeypatch.setenv("STAGELOAD_GATE_HEAVY_DISK_GB", "40")
    monkeypatch.setattr(queue, "disk_free", lambda home: 18 * GB)
    logs = []
    assert _run(tmp_path, logs, swap=0) == 4        # 4 GB peak: a heavy job
    assert any("disk: 18.0 GiB free < 40 GiB" in line for line in logs)
    hold = json.loads((tmp_path / "disk-hold.json").read_text())
    assert hold["free_gib"] == 18.0 and hold["floor_gib"] == 40


def test_a_small_job_starts_between_8_and_40_gib(tmp_path, gate, monkeypatch):
    monkeypatch.setenv("STAGELOAD_GATE_HEAVY_DISK_GB", "40")
    monkeypatch.setattr(queue, "disk_free", lambda home: 18 * GB)
    io = GuardIO(level=lambda: 60, swap_used=lambda: 0, processes=lambda: [], log=[].append,
                 compressor=lambda: 0)
    assert run_queued(TRUE, GuardConfig(poll=0.05, start_timeout=0.4, wait_free=0), io=io, home=tmp_path,
                      trace=None, who="janitor-diskmap-scan", mem_peak=800 * 1024 * 1024) == 0
    assert not (tmp_path / "disk-hold.json").exists()


def test_enough_disk_lets_it_start(tmp_path, gate, monkeypatch):
    monkeypatch.setattr(queue, "disk_free", lambda home: 89 * GB)
    logs = []
    assert _run(tmp_path, logs, swap=0) == 0


# 2026-10-27: macOS does not page swap back in. At 07:33 UTC a video job waited on
# «swap 8.5 GB > 6.0 GB» at 84-88 % available with the compressor at 1.2 GB, because a 1 GB image job ran in light
def test_k17_stale_swap_with_plenty_of_memory_starts_next_to_a_running_job(tmp_path, gate):
    _running(tmp_path, "light", "manga-ch06-redo1")
    logs = []
    assert _run(tmp_path, logs, swap=int(8.5 * GB), compressor=int(1.2 * GB), level=85) == 0
    note = next(line for line in logs if "starting although" in line)
    assert "swap 8.5 GB > 6.0 GB, but memory available is 85% (>= 35%)" in note and "stale" in note


def test_k17_low_level_still_waits_next_to_a_running_job(tmp_path, gate):
    _running(tmp_path, "light", "manga-ch06-redo1")
    logs = []
    assert _run(tmp_path, logs, swap=int(8.5 * GB), compressor=int(1.2 * GB), level=34) == 4
    assert any("waiting for memory" in line and "swap 8.5 GB > 6.0 GB" in line for line in logs)


def test_k17_compressor_over_its_gate_still_waits(tmp_path, gate):
    # 29.10: a compressor up to 24 GB at 35 % or more is stale too; over that it still holds
    _running(tmp_path, "light")
    logs = []
    assert _run(tmp_path, logs, swap=int(8.5 * GB), compressor=30 * GB, level=85) == 4


def test_k17_covers_a_runs_own_swap_limit(tmp_path, gate):
    _running(tmp_path, "light")
    logs = []
    assert _run_limited(tmp_path, logs, level=85) == 0
    assert not any("swap 7.6 GB + budget" in line for line in logs)


def test_k17_floor_is_an_env_knob(tmp_path, gate, monkeypatch):
    monkeypatch.setenv("STAGELOAD_GATE_STALE_SWAP_LEVEL", "90")
    _running(tmp_path, "light")
    logs = []
    assert _run(tmp_path, logs, swap=int(8.5 * GB), compressor=int(1.2 * GB), level=85) == 4


@pytest.mark.parametrize(
    ("argv", "lane", "gpu", "free_gib", "floor"),
    [
        (["bash", "/tmp/local-ci-123-run.sh"], "light", False, 38.9, None),
        (["/tmp/local-ci-stack-run.sh"], "light", False, 8, None),
        (["/bin/sh", "/tmp/local-ci-stack-run.sh"], "light", False, 7.9, 8),
        (["bash", "/tmp/local-ci-stack-run.sh"], "light", True, 38.9, 40),
        (["bash", "/tmp/local-ci-stack-run.sh"], "ram", False, 38.9, 40),
        (["bash", "/tmp/local-ci-stack-run.sh.bak"], "light", False, 38.9, 40),
        (["cat", "/tmp/local-ci-stack-run.sh"], "light", False, 38.9, 40),
        (["bash", "-c", "echo /tmp/local-ci-stack-run.sh"], "light", False, 38.9, 40),
        (TRUE, "light", False, 38.9, 40),
    ],
)
def test_local_ci_disk_floor(tmp_path, gate, monkeypatch, argv, lane, gpu, free_gib, floor):
    monkeypatch.delenv("STAGELOAD_GATE_DISK_GB")
    monkeypatch.delenv("STAGELOAD_GATE_HEAVY_DISK_GB")
    monkeypatch.setattr(queue, "disk_free", lambda home: int(free_gib * GB))
    io = GuardIO(level=lambda: 60, swap_used=lambda: 0, processes=lambda: [], log=[].append)
    entry = {"argv": argv, "cmd": " ".join(argv), "mem_peak": 3 * GB, "lane": lane, "gpu": gpu}
    reasons, _ = queue._gate_for(entry, GuardConfig(), io, tmp_path, tmp_path / "ticket")
    if floor is None:
        assert reasons == []
    else:
        assert reasons == [f"disk: {free_gib:.1f} GiB free < {floor} GiB"]
    assert (tmp_path / "disk-hold.json").exists() == (floor == 40)


def test_local_ci_still_obeys_memory_and_custom_disk_limits(tmp_path, gate, monkeypatch):
    monkeypatch.setenv("STAGELOAD_GATE_DISK_GB", "12")
    monkeypatch.setenv("STAGELOAD_GATE_HEAVY_DISK_GB", "40")
    monkeypatch.setattr(queue, "disk_free", lambda home: 11 * GB)
    cmd = ["/bin/bash", "/tmp/local-ci-stack-run.sh"]
    config = GuardConfig(poll=0.05, start_timeout=0.4, wait_free=0)
    started = []

    def run(level):
        io = GuardIO(level=lambda: level, swap_used=lambda: 0, processes=lambda: [], log=[].append)
        return run_queued(cmd, config, io=io, home=tmp_path, trace=None, lane="light", mem_peak=3 * GB)

    # Intercept dispatch so the test never needs an actual script in /tmp.
    monkeypatch.setattr(queue, "_run", lambda argv, *args: started.append(argv) or 0)
    assert run(60) == 4
    monkeypatch.setattr(queue, "disk_free", lambda home: 12 * GB)
    assert run(30) == 4
    assert started == []
    assert run(60) == 0
    assert started == [cmd]
