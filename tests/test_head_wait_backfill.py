"""A short run may pass a memory-blocked head if it ends before the head's earliest opening."""

import json
import os
from datetime import datetime, timezone

import pytest

from stageload import queue
from stageload.guard import GuardConfig

GB = 2**30
NOW = 1_800_000_000.0


@pytest.fixture
def machine(monkeypatch):
    monkeypatch.setattr(queue, "_ram", lambda: 48 * GB)


def _when(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def _ticket(home, who, n, **data):
    lane_dir = home / "queue" / "ram"
    lane_dir.mkdir(parents=True, exist_ok=True)
    path = lane_dir / f"{n:020d}-{os.getpid()}.json"
    entry = {"pid": os.getpid(), "who": who, "lane": "mac-cpu", "cmd": "python job.py", **data}
    path.write_text(json.dumps(entry))
    return path, entry


def _case(tmp_path, *, build_s=900, running_started=NOW - 3600, running_s=3 * 3600,
          running_data=None, used=14 * GB):
    running_fields = {"state": "running", "started": _when(running_started), "mem_peak": used}
    if running_s is not None:
        running_fields["expect_s"] = running_s
    running = _ticket(tmp_path, "drama-ep02-voices", 1, **running_fields)
    if running_data is not None:
        running[1].update(running_data)
    head = _ticket(tmp_path, "wide-w17-c156", 2, state="mem-wait", gpu=True, gpu_turn=True,
                   mem_wait="budget: waiting", mem_peak=28 * GB)
    ticket = _ticket(tmp_path, "anomaly-short-sh118-build", 3, state="waiting",
                     mem_peak=3 * GB, expect_s=build_s)
    return running, head, ticket


def _may_backfill(tmp_path, running, head, ticket, *, now=NOW):
    return queue.may_backfill(
        tmp_path, ticket[0], ticket[1], head[1], [running, head, ticket], {},
        GuardConfig(reserve=16 * GB), 48 * GB, now=now,
    )


def test_short_build_fits_before_running_job_ends(tmp_path, machine):
    running, head, ticket = _case(tmp_path)
    assert _may_backfill(tmp_path, running, head, ticket)


def test_build_must_end_before_running_job_ends(tmp_path, machine):
    running, head, ticket = _case(tmp_path, build_s=3 * 3600 + 1800)
    assert not _may_backfill(tmp_path, running, head, ticket)


@pytest.mark.parametrize(("build_s", "allowed"), [(15 * 60, False), (5 * 60, True)])
def test_unknown_running_end_uses_standard_limit(tmp_path, machine, build_s, allowed):
    running, head, ticket = _case(tmp_path, build_s=build_s, running_s=None)
    assert _may_backfill(tmp_path, running, head, ticket) is allowed


def test_missing_start_time_uses_standard_limit(tmp_path, machine):
    running, head, ticket = _case(tmp_path, build_s=15 * 60)
    running[1].pop("started")
    assert not _may_backfill(tmp_path, running, head, ticket)


def test_overdue_run_uses_standard_limit(tmp_path, machine):
    running, head, ticket = _case(tmp_path, build_s=15 * 60, running_started=NOW - 4 * 3600)
    assert not _may_backfill(tmp_path, running, head, ticket)


def test_only_one_backfill_runs_at_a_time(tmp_path, machine):
    running, head, ticket = _case(tmp_path, running_data={"backfill": True})
    assert not _may_backfill(tmp_path, running, head, ticket)


def test_no_backfill_when_head_fits_without_it(tmp_path, machine):
    running, head, ticket = _case(tmp_path, used=3 * GB)
    assert not _may_backfill(tmp_path, running, head, ticket)
