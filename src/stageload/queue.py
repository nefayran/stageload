"""One queue for the whole machine: heavy commands start one at a time, in the order they asked.

``stageload guard`` decides alone: every guard polls memory and the process list on its own, so
two guards that find room at the same moment both start, and a guard can start in the gap
between two jobs of another session's chain. ``stageload run`` puts each command in a lane
under ``STAGELOAD_HOME`` (``~/.stageload`` by default). A command starts when no older entry of
its lane is still alive and it holds the lane's lock; then the guard's own memory checks run as
usual. The command inherits the lock, so the lane stays taken while it runs even if the process
that queued it is killed with SIGKILL.

Every run is metered: the footprint of the command and every process under it, swap and the
memory level go to a trace, and one line per finished run goes to ``history.jsonl``.
"""

from __future__ import annotations

import fcntl
import fnmatch
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

from . import order as order_rules
from . import slots
from .guard import (
    EXIT_CANNOT_START,
    EXIT_KILLED,
    EXIT_NO_ROOM,
    GPU_KILL_LEVEL,
    Growth,
    GuardConfig,
    GuardIO,
    Process,
    _gb,
    _group_alive,
    _nap,
    _no_room_reasons,
    _signal_group,
    _signal_name,
    _Signals,
    _stop_group,
    _watch,
    gate_text,
    list_processes,
    outside_footprint,
    over_gate,
    read_optional,
    start_gate,
    system_io,
    top_resident,
    window_rise,
)
from .meter import MemoryMeter, Readers, machine_ram, process_footprint

DEFAULT_LANE = "ram"
FAR_POLL_S = 30.0
_HISTORY_CACHE: dict[tuple[Path, int, int], list[dict | None]] = {}
_TICKET_CACHE: dict[Path, tuple[int, int, dict[str, Any]]] = {}
# a ticket in these states has its lane's turn: running, paused by its guard for swap from outside
# the queue, or holding the turn while it waits for the GPU or for memory
_RUNS = ("running", "paused")
_HOLDS_LANE = (*_RUNS, "gpu-wait", "mem-wait")
GB = 2**30
# Predict the peak from the command when --mem-peak is not given. Process footprints miss much of
# Metal memory, so known engines are matched here.
PEAK_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"local-llm/h3-forks/[^/\s]+/h3\b|h3_exec[\w-]*\.sh|local-llm/h3(?:\.c|-lab)/h3\b"),
     25 * GB),
    (re.compile(r"ltx-2-mlx"), 43 * GB),
    (re.compile(r"(?:^|[/\s])[Bb]lender\b.*\s(?:-b|--background)\b"), 4 * GB),
    (re.compile(r"realcugan|\brife"), 3 * GB),
    (re.compile(r"mmaudio|foley", re.IGNORECASE), 8 * GB),
    (re.compile(r"whisper", re.IGNORECASE), 3 * GB),
)
HISTORY_FACTOR = 1.3  # over the largest peak the history has for the same --who
DEFAULT_PEAK = 4 * GB
# A ram-lane command with no matching engine or history entry: heavy jobs go to ram. An MMAudio
# job counted at the 4 GB default once peaked at 23.4 GB.
RAM_LANE_PEAK = 16 * GB
# "grew recently"; also how long a stopped job keeps its blame while it frees its memory
RECENT_S = 60.0
_STALE_S = 30.0  # a trace without a sample for this long says nothing: its meter is not running
_TRACE_TAIL = 128 * 1024  # bytes read from the end of a trace: some 800 s of samples
# when a run ends, its owner keeps the lane's next turn this long for a command sent after it.
# 29.10: no hold after a run that ended well (the next step of a pipeline takes its turn as
# everyone), only after a quick failure, long enough to fix the command
HOLD_S = 0.0
QUICK_FAIL_S = 10.0  # a command that fails sooner than this was most likely given wrong arguments
QUICK_FAIL_HOLD_S = 30.0  # the hold after such a failure, long enough to fix the command
_TICKET = re.compile(r"^\d{20}-\d+\.json$")
# a guard or run that has not started its command yet: its command line names the engine it
# will start, but it is not running that engine
_WRAPPER = re.compile(
    r"(?:-m\s+stageload|(?:^|[/\s])stageload)\s+(?:guard|run)\b|-m\s+stageload\.queue\b"
)


def default_home() -> Path:
    return Path(os.environ.get("STAGELOAD_HOME") or Path.home() / ".stageload")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# Fields another program writes into a waiting entry (a queue planner, a priority list): the run keeps its entry in
# memory and rewrites it while it waits, so these are taken from the file each time instead of being lost.
KEPT_FIELDS = ("deadline", "deadline_by", "planned_by", "planned_why", "real_deadline", "expect_s", "slot", "risk",
               "prefer_lane")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Readers never see half a file: the entry is written aside, then renamed into place. A queue entry keeps the
    KEPT_FIELDS that are in its file now."""
    if path.name.startswith("0") and path.suffix == ".json" and path.exists():
        try:
            on_disk = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            on_disk = {}
        for key in KEPT_FIELDS:
            if key in on_disk:
                data[key] = on_disk[key]
    # Each writer has its own temporary file: with one shared name, two jobs waiting on the disk gate
    # renamed each other's file away and one died with FileNotFoundError (26.11).
    tmp = path.with_name(f".tmp-{os.getpid()}-{threading.get_ident()}-{path.name}")
    try:
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _live_tickets(lane_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Entries of a lane, oldest first. An entry whose process is gone is removed: a run killed
    with SIGKILL cannot remove its own."""
    live = []
    paths = {p for p in lane_dir.iterdir() if _TICKET.match(p.name)}
    for path in list(_TICKET_CACHE):
        if path.parent == lane_dir and path not in paths:
            del _TICKET_CACHE[path]
    for path in sorted(paths):
        try:
            stat = path.stat()
            cached = _TICKET_CACHE.get(path)
            if cached is None or cached[:2] != (stat.st_mtime_ns, stat.st_size):
                cached = (stat.st_mtime_ns, stat.st_size,
                          json.loads(path.read_text(encoding="utf-8")))
                _TICKET_CACHE[path] = cached
            data = dict(cached[2])
        except (OSError, ValueError):
            _TICKET_CACHE.pop(path, None)
            continue
        pid = int(data.get("pid") or path.stem.split("-")[1])
        if _alive(pid):
            live.append((path, data))
        else:
            _resume_orphan(data)
            path.unlink(missing_ok=True)
    return live


def _resume_orphan(data: dict[str, Any]) -> None:
    """A run killed with SIGKILL while its guard had paused the command would leave it stopped
    for good, holding its lane's lock: it runs on unwatched, as any command whose guard was
    killed so."""
    if data.get("state") != "paused" or not data.get("pgid"):
        return
    try:
        os.killpg(int(data["pgid"]), signal.SIGCONT)
    except (OSError, ValueError, TypeError):
        pass


def _holds_lane(data: dict[str, Any]) -> bool:
    return data.get("state") in _HOLDS_LANE


# A waiting entry whose turn has come but that cannot start (memory, budget, GPU) says so in its
# ticket, and the entries behind it may go first while the mark is fresh. After BLOCKED_YIELD_S of
# yielding it keeps its place again, so a large job is not starved by a stream of small ones. An
# entry held by the GPU yields for as long as the GPU is taken: nothing it waits for is a matter
# of its place. An entry that gave its slot up while it waits (``released``) is never a holder.
BLOCKED_FRESH_S = 30.0
BLOCKED_YIELD_S = 20 * 60.0
BLOCKED_REFRESH_S = 10.0  # a blocked mark is rewritten at most this often
_BLOCKED_KEYS = ("blocked", "blocked_at", "blocked_since", "blocked_gpu", "blocked_gate", "released")


def _yields_turn(data: dict[str, Any], now: float | None = None) -> bool:
    now = time.time() if now is None else now
    at, since = data.get("blocked_at"), data.get("blocked_since")
    if not data.get("blocked") or not isinstance(at, (int, float)):
        return False
    fresh = now - at < BLOCKED_FRESH_S
    if data.get("blocked_gpu") or data.get("blocked_gate"):
        return fresh
    return fresh and (not isinstance(since, (int, float)) or now - since < BLOCKED_YIELD_S)


def _mark_blocked(
    ticket: Path, data: dict[str, Any], reason: str, now: float, *, gpu: bool = False,
    released: bool = False,
) -> None:
    """The ticket says the entry has its turn but cannot start, so the entries behind it may go.
    Rewritten only when the reason changes or every BLOCKED_REFRESH_S."""
    at = data.get("blocked_at")
    if (data.get("blocked") == reason and isinstance(at, (int, float))
            and now - at < BLOCKED_REFRESH_S and bool(data.get("released")) == released):
        return
    data.update(blocked=reason, blocked_at=now)
    data.setdefault("blocked_since", now)
    if gpu:
        data["blocked_gpu"] = True
    if released:
        data["released"] = True
    else:
        data.pop("released", None)
    _write_json(ticket, data)


def _mark_gate_held(ticket: Path, data: dict[str, Any], reason: str, now: float) -> None:
    """The lane's own gate holds this one ticket (14.11: Windows renders the clip at the head of the
    Mac's ram lane). The ticket waits for something outside the lane, not for the GPU or its place,
    so every entry behind it, GPU or not, goes first for as long as the gate holds it."""
    if (data.get("blocked") == reason and data.get("blocked_gate") and not data.get("blocked_gpu")
            and isinstance(data.get("blocked_at"), (int, float))
            and now - data["blocked_at"] < BLOCKED_REFRESH_S):
        return
    data.pop("blocked_gpu", None)
    data.pop("released", None)
    data.update(blocked=reason, blocked_at=now, blocked_gate=True)
    data.setdefault("blocked_since", now)
    _write_json(ticket, data)


def _clear_blocked(ticket: Path, data: dict[str, Any]) -> None:
    if any(key in data for key in _BLOCKED_KEYS):
        for key in _BLOCKED_KEYS:
            data.pop(key, None)
        _write_json(ticket, data)




def owner_of(who: str, owner: str | None = None) -> str:
    """Whose turn a run takes: --owner, else the part of --who before the first dash."""
    return owner or (who.split("-", 1)[0] if who else "") or "job"


def _history_tail(path: Path, limit: int) -> list[dict | None]:
    """Cache decoded history by file metadata, retaining bad lines for line-count slicing."""
    try:
        path = path.resolve()
        stat = path.stat()
        key = (path, stat.st_mtime_ns, stat.st_size)
        if key not in _HISTORY_CACHE:
            records = []
            for line in path.read_text(encoding="utf-8").splitlines()[-5000:]:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    records.append(None)
            for old in list(_HISTORY_CACHE):
                if old[0] == path:
                    del _HISTORY_CACHE[old]
            _HISTORY_CACHE[key] = records
        return _HISTORY_CACHE[key][-limit:]
    except OSError:
        return []


def _history_starts(lane_dir: Path, limit: int = 2000) -> dict[str, int]:
    """When each owner last started in this lane, by the finished runs in history.jsonl: runs
    queued by an older stageload, or before owners.json existed, still count."""
    path = lane_dir.parent.parent / "history.jsonl"
    starts: dict[str, int] = {}
    for record in _history_tail(path, limit):
        if record is None:
            continue
        try:
            if record.get("lane") != lane_dir.name or record.get("state") == "waiting":
                continue  # a run stopped while it waited never took a turn
            end = datetime.fromisoformat(record["end"]).timestamp()
            start = int((end - float(record.get("run_s") or 0)) * 1e9)
        except (ValueError, KeyError, TypeError):
            continue
        owner = owner_of(record.get("who", ""))
        starts[owner] = max(starts.get(owner, 0), start)
    return starts


def _last_starts(lane_dir: Path) -> dict[str, int]:
    starts = _history_starts(lane_dir)
    try:
        noted = json.loads((lane_dir / "owners.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        noted = {}
    for owner, start in noted.items():
        starts[owner] = max(starts.get(owner, 0), int(start))
    return starts


def _note_start(lane_dir: Path, owner: str) -> None:
    starts = _last_starts(lane_dir)
    starts[owner] = time.time_ns()
    _write_json(lane_dir / "owners.json", starts)


def _deadline(data: dict[str, Any], now: float | None = None) -> float:
    """The entry's deadline as a timestamp, or infinity: an entry without one waits behind every
    entry with one.

    25.11: a deadline more than STAGELOAD_DEADLINE_HORIZON_DAYS (7) ahead counts as none. Thorn's
    EP01 clips carry their 30.12 slot, so the 4 H3 clips of Rodion's card 5465 (no slot, due that
    day) sat behind 82 of them; a slot weeks away now takes turns with the undated work instead."""
    value = data.get("deadline")
    if not value:
        return float("inf")
    try:
        due = datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return float("inf")
    horizon = float(os.environ.get("STAGELOAD_DEADLINE_HORIZON_DAYS", "7")) * 86400
    if due > (time.time() if now is None else now) + horizon:
        return float("inf")
    return due


def fair_order(tickets: list[tuple[Path, dict[str, Any]]], last: dict[str, int]) -> list[Path]:
    """The order the waiting entries will start in. An entry with an earlier deadline
    (--deadline, the time what it makes is due) starts before every entry with a later one or
    none. Among entries of one deadline the owner who started least recently goes next, and each
    owner's own entries keep the order they joined in, so one owner's batch takes turns with
    other owners instead of holding the lane.

    Before deadlines come the tiers of order.py: a run whose release slot is near, then a short
    run that is not a video clip; among the rest a floor group takes its part of the lane."""
    waiting = [(p, d) for p, d in tickets if not _holds_lane(d)]
    running = [(p, d) for p, d in tickets if _holds_lane(d)]
    order: list[Path] = []
    clock = dict(last)
    home = _home_of(tickets)
    shares = load_shares(home)
    used = _share_use(tickets, shares) if shares else None
    medians = order_rules.kind_medians(home)
    now = time.time()
    tiers = {p: order_rules.tier(p.parent.name, d, medians, now) for p, d in waiting}
    for level, by in ((0, lambda p, d: tiers[p][1]), (1, lambda p, d: _deadline(d)),
                      (2, lambda p, d: _deadline(d))):
        mine = [(p, d) for p, d in waiting if tiers[p][0] == level]
        part: list[Path] = []
        for due in sorted({by(p, d) for p, d in mine}):
            group = running + [(p, d) for p, d in mine if by(p, d) == due]
            part += _turns(group, clock, shares, used)
        if level == 2 and shares:
            part = _with_floors(part, dict(waiting), shares, medians)
        if level == 2 and not any(d.get("state") in _RUNS and d.get("gpu") for _, d in tickets):
            gpu = {p for p, d in mine if d.get("gpu")}
            part = [p for p in part if p in gpu] + [p for p in part if p not in gpu]
        order += part
    return order


def _with_floors(
    order: list[Path],
    by_path: dict[Path, dict[str, Any]],
    shares: list[tuple[str, list[str], float]],
    medians: dict[tuple[str, str], float],
) -> list[Path]:
    """``order`` with each floor group's runs moved up while the group's part of the expected run
    time placed so far is below its floor. Only the runs ahead count, not the last 24 h: a group
    that waited all day takes one turn in five again, it does not take the lane for hours."""
    floors = [(g, f) for g, f in order_rules.floors() if any(g == s[0] for s in shares)]
    if not floors:
        return order
    groups = {p: share_group(_owner(by_path[p]), shares)[0] for p in order}
    queues = {g: deque(p for p in order if groups[p] == g) for g, _ in floors}
    if not any(queues.values()):
        return order
    use: dict[str, float] = {}
    total = 0.0
    taken: set[Path] = set()
    rest = iter(order)
    out: list[Path] = []
    while len(out) < len(order):
        pick = next((q[0] for g, part in floors
                     if (q := queues[g]) and use.get(g, 0.0) < part * total), None)
        if pick is None:
            pick = next(p for p in rest if p not in taken)
        g = groups[pick]
        if g in queues and queues[g] and queues[g][0] == pick:
            queues[g].popleft()
        taken.add(pick)
        out.append(pick)
        found = order_rules.expected_s(pick.parent.name, by_path[pick], medians)
        cost = float(found if found is not None else SHARE_GUESS_S)
        if by_path[pick].get("blocked_gate") and _yields_turn(by_path[pick]):
            cost = 0.0      # 20.11: the gate holds it while another machine renders it; it takes none of this lane
        use[g] = use.get(g, 0.0) + cost
        total += cost
    return out


# The rest of the queue lives in the part files beside this one (card 10756: split by what the code serves, audit H2 of
# 24.11). They run in this module's namespace, in the order of the old file, so a name patched on this module is seen by all of
# them. A test holds the list equal to the queue_*.py files.
PARTS = ("queue_shares", "queue_lanes", "queue_peaks", "queue_run", "queue_orders")
for _part in PARTS:
    _path = Path(__file__).resolve().parent / f"{_part}.py"
    exec(compile(_path.read_text(encoding="utf-8"), str(_path), "exec"), globals())


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--near":
        sys.exit(0 if near_head(Path(sys.argv[2]), Path(sys.argv[3])) else NEAR_FAR)
    if len(sys.argv) == 5 and sys.argv[1] == "--ended":
        parked_ended(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
        sys.exit(0)
    sys.exit(run_spec(Path(sys.argv[1])))
