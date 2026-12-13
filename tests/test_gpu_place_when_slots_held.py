"""A local GPU run may use a separate place when non-GPU runs hold every lane slot."""

import json
import os

import pytest

from stageload import queue
from stageload.queue import lane_ahead


@pytest.fixture
def machine(monkeypatch):
    monkeypatch.delenv("STAGELOAD_REMOTE_LANES", raising=False)
    monkeypatch.delenv("STAGELOAD_RAM_SLOTS", raising=False)


def _ticket(home, who, n, **data):
    lane_dir = home / "queue" / "ram"
    lane_dir.mkdir(parents=True, exist_ok=True)
    path = lane_dir / f"{n:020d}-{os.getpid()}.json"
    entry = {"pid": os.getpid(), "who": who, "lane": "ram", "cmd": "python job.py", **data}
    path.write_text(json.dumps(entry))
    return path, entry


def _held_slots(home):
    return [
        _ticket(home, "inspector", 1, state="running"),
        _ticket(home, "inventory-demo-apk", 2, state="running"),
    ]


def test_gpu_ticket_uses_place_while_both_slots_are_held_by_non_gpu_runs(tmp_path, machine):
    live = _held_slots(tmp_path) + [
        _ticket(tmp_path, "h3", 3, state="waiting", gpu=True),
    ]
    assert queue.gpu_place(live[-1][0].parent, live[-1][1], live)
    assert lane_ahead(live[-1][0], live, {}, None, slots=2) == ([], "")


def test_gpu_ticket_waits_when_another_gpu_run_is_running(tmp_path, machine):
    live = _held_slots(tmp_path) + [
        _ticket(tmp_path, "h3-running", 3, state="running", gpu=True, gpu_turn=True, gpu_place=True),
        _ticket(tmp_path, "h3-waiting", 4, state="waiting", gpu=True),
    ]
    assert not queue.gpu_place(live[-1][0].parent, live[-1][1], live)
    assert lane_ahead(live[-1][0], live, {}, None, slots=2)[1].startswith("2 ahead")


def test_non_gpu_ticket_still_waits_when_both_slots_are_held(tmp_path, machine):
    live = _held_slots(tmp_path) + [
        _ticket(tmp_path, "inventory-demo", 3, state="waiting"),
    ]
    assert lane_ahead(live[-1][0], live, {}, None, slots=2)[1].startswith("2 ahead")


def test_remote_lane_does_not_get_a_gpu_place(tmp_path, machine, monkeypatch):
    monkeypatch.setenv("STAGELOAD_REMOTE_LANES", "ram")
    live = _held_slots(tmp_path) + [
        _ticket(tmp_path, "h3", 3, state="waiting", gpu=True),
    ]
    assert not queue.gpu_place(live[-1][0].parent, live[-1][1], live)
    assert lane_ahead(live[-1][0], live, {}, None, slots=2)[1].startswith("2 ahead")
