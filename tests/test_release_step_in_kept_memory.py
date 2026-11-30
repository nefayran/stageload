"""A short step of a product release starts inside the memory the budget keeps for a waiting job.

30.11: inventory-release-install (1.5 GB, expect_s 243) could not start for hours: the budget kept
28 GB for thorn-ep01-V08aj, waiting for memory since 01:18Z, and the machine had far more real free
memory than the step needed. Rodion cancelled the Thorn ticket to let the release go.
"""

import json
import os
import sys
from datetime import datetime, timedelta, timezone

import pytest

from stageload import queue
from stageload.guard import GuardConfig, GuardIO
from stageload.queue import run_queued

GB = 2**30


@pytest.fixture
def machine(monkeypatch):
    for name, value in {"STAGELOAD_GATE_SWAP_GB": "6", "STAGELOAD_GATE_COMPRESSOR_GB": "8",
                        "STAGELOAD_GATE_LEVEL": "35"}.items():
        monkeypatch.setenv(name, value)
    for name in ("STAGELOAD_RESERVE_GB", "STAGELOAD_REMOTE_LANES", "STAGELOAD_SHARES",
                 "STAGELOAD_RELEASE_OWNERS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(queue, "_ram", lambda: 48 * GB)


def _ago(hours):
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()


def _ticket(home, lane, who, n, **data):
    lane_dir = home / "queue" / lane
    lane_dir.mkdir(parents=True, exist_ok=True)
    path = lane_dir / f"{n:020d}-{os.getpid()}.json"
    entry = {"pid": os.getpid(), "who": who, "lane": lane, "cmd": "python job.py", **data}
    path.write_text(json.dumps(entry))
    return path, entry


def _case(home, who="inventory-release-install"):
    """The live case: a Thorn clip waits 4 h for 28 GB, a run that went before it holds a backfill
    place, 6 GB run; the release step waits in the light lane."""
    _ticket(home, "ram", "thorn-ep01-V08aj", 1, state="mem-wait", gpu=True, gpu_turn=True,
            turn=_ago(4), mem_wait="budget: running 6.0 GB", mem_peak=28 * GB)
    _ticket(home, "ram", "keys-find-w23_level6", 2, state="running", backfill="thorn-ep01-V08aj",
            started=_ago(0.2), mem_peak=3 * GB, expect_s=3000)
    _ticket(home, "light", "w25-vo-pick", 3, state="running", started=_ago(4), mem_peak=2 * GB)
    return _ticket(home, "light", who, 4, state="waiting", mem_peak=int(1.5 * GB), expect_s=243,
                   owner=who.split("-")[0])


def _config():
    return GuardConfig(poll=0.02, grace=1.0, wait_free=0, start_timeout=3)


def test_a_release_step_passes_the_kept_memory_when_the_machine_has_room(tmp_path, machine):
    path, _ = _case(tmp_path)
    reason, _ = queue._budget(tmp_path, path, int(1.5 * GB), _config(), 48 * GB, free=30 * GB)
    assert reason == ""


def test_it_waits_when_the_machine_has_no_real_room(tmp_path, machine):
    path, _ = _case(tmp_path)
    reason, _ = queue._budget(tmp_path, path, int(1.5 * GB), _config(), 48 * GB, free=12 * GB)
    assert reason.startswith("budget:") and "kept" in reason


def test_a_job_of_another_owner_still_waits(tmp_path, machine):
    path, _ = _case(tmp_path, who="thorn-ep01-check")
    reason, _ = queue._budget(tmp_path, path, int(1.5 * GB), _config(), 48 * GB, free=30 * GB)
    assert "kept" in reason


def test_a_long_step_of_a_release_owner_still_waits(tmp_path, machine):
    path, entry = _case(tmp_path)
    entry["expect_s"] = 3600
    path.write_text(json.dumps(entry))
    reason, _ = queue._budget(tmp_path, path, int(1.5 * GB), _config(), 48 * GB, free=30 * GB)
    assert "kept" in reason


def test_run_queued_starts_the_release_step_beside_the_kept_memory(tmp_path, machine):
    path, _ = _case(tmp_path)
    path.unlink()
    with open(tmp_path / "history.jsonl", "a") as f:
        for _ in range(5):
            f.write(json.dumps({"lane": "light", "who": "inventory-release-install", "run_s": 243,
                                "end": datetime.now(timezone.utc).isoformat(), "exit": 0}) + "\n")
    io = GuardIO(level=lambda: 80, swap_used=lambda: 0, processes=lambda: [],
                 log=lambda line: None, compressor=lambda: GB)
    code = run_queued([sys.executable, "-c", "pass"], _config(), io=io, home=tmp_path,
                      who="inventory-release-install", lane="light", mem_peak=int(1.5 * GB),
                      owner="inventory")
    assert code == 0
