"""A run that waits for memory in the express place must give the place up.

30.11: anomaly_r-r10-picture (2.5 h) and anomaly-short-sh129-animatic (1 h) took the light lane's
express place, then waited for the memory budget under a kept 28 GB head. They held the place
while they ran nothing, so inventory-release-install (4 minutes, placed first with
`stageload plan --first`) could take neither a slot nor the express place; its install step gave
no answer in 1800 s and the day's AllKeep Inventory release failed once.
"""

import fcntl
import json
import os
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from stageload import queue
from stageload.guard import GuardConfig, GuardIO
from stageload.queue import lane_ahead, run_queued

GB = 2**30


@pytest.fixture
def machine(monkeypatch):
    for name in ("STAGELOAD_REMOTE_LANES", "STAGELOAD_SHARES", "STAGELOAD_LIGHT_SLOTS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(queue, "_ram", lambda: 48 * GB)


def _ago(minutes):
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()


def _history(home, who, run_s):
    end = datetime.now(timezone.utc).isoformat()
    with open(home / "history.jsonl", "a") as f:
        for _ in range(5):
            f.write(json.dumps({"lane": "light", "who": who, "run_s": run_s, "end": end,
                                "exit": 0}) + "\n")


def _ticket(home, who, n, **data):
    lane_dir = home / "queue" / "light"
    lane_dir.mkdir(parents=True, exist_ok=True)
    path = lane_dir / f"{n:020d}-{os.getpid()}.json"
    path.write_text(json.dumps({"pid": os.getpid(), "who": who, "lane": "light",
                                "cmd": "python job.py", **data}))
    return path


def _free(lane_dir, name):
    probe = (lane_dir / name).open("a")
    try:
        fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        probe.close()
    return True


def test_a_run_waiting_for_memory_does_not_hold_the_express_place(tmp_path, machine):
    _history(tmp_path, "short-job", 8)
    _ticket(tmp_path, "w25-vo-pick", 1, state="running", started=_ago(300), expect_s=30000)
    _ticket(tmp_path, "drama-ep02-rough", 2, state="running", started=_ago(200), expect_s=762)
    other = tmp_path / "queue" / "ram"
    other.mkdir(parents=True)
    (other / f"{3:020d}-{os.getpid()}.json").write_text(json.dumps({
        "pid": os.getpid(), "who": "thorn-ep01-V08aj", "lane": "ram", "cmd": "python h3.py",
        "state": "running", "started": _ago(5), "mem_peak": 30 * GB}))
    lane_dir = tmp_path / "queue" / "light"
    held = [(lane_dir / name).open("a") for name in ("run.lock", "run-1.lock")]
    for lock in held:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    waiting = threading.Event()
    stop = threading.Event()
    held_while_waiting = []

    def log(line):
        if "waiting for memory" in line:
            waiting.set()

    def sample():
        waiting.wait(5)
        while not stop.is_set():
            held_while_waiting.append(not _free(lane_dir, "express.lock"))
            time.sleep(0.003)

    sampler = threading.Thread(target=sample)
    sampler.start()
    # the gate is closed: the job takes the lent express place, then waits for the budget
    io = GuardIO(level=lambda: 80, swap_used=lambda: 0, processes=lambda: [], log=log,
                 compressor=lambda: GB)
    config = GuardConfig(poll=0.02, grace=1.0, wait_free=0, start_timeout=2)
    try:
        run_queued([sys.executable, "-c", "pass"], config, io=io, home=tmp_path, lane="light",
                   who="short-job", mem_peak=3 * GB, trace=None)
    finally:
        stop.set()
        sampler.join()
        for lock in held:
            lock.close()
    assert waiting.is_set(), "the job never waited for memory"
    assert len(held_while_waiting) > 100
    assert not any(held_while_waiting), (
        f"the express place was locked in {sum(held_while_waiting)} of {len(held_while_waiting)} "
        "samples while the job waited for memory")


def test_a_run_waiting_for_memory_in_the_express_place_is_not_ahead_of_a_release_step(
        tmp_path, machine):
    """inventory-release-install, placed first, waited behind two released express runs."""
    old = time.time() - 3 * 3600
    for n, who in ((1, "anomaly_r-r10-picture"), (2, "anomaly-short-sh129-animatic")):
        _ticket(tmp_path, who, n, state="mem-wait", express=True, released=True,
                blocked="budget: over", blocked_at=time.time(), blocked_since=old, expect_s=8)
    _ticket(tmp_path, "w25-vo-pick", 3, state="running", started=_ago(260), expect_s=33000)
    mine = _ticket(tmp_path, "inventory-release-install", 4, state="waiting", expect_s=243,
                   deadline="1899-01-01T00:00:00Z")
    live = queue._live_tickets(tmp_path / "queue" / "light")
    assert lane_ahead(mine, live, {}, None, slots=2) == ([], "")
