# stageload queue part: Starting a run: the gate, places, disk, waiting for memory, the run itself and its history.
# Loaded into queue.py's own namespace in order (see queue.py), so every name here is a name of stageload.queue and
# tests may patch it there. Do not import this file.

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from . import slots
from .guard import (
    EXIT_CANNOT_START,
    EXIT_NO_ROOM,
    GPU_KILL_LEVEL,
    GuardConfig,
    GuardIO,
    _gb,
    _nap,
    _no_room_reasons,
    _signal_name,
    _Signals,
    _stop_group,
    _watch,
    gate_text,
    outside_footprint,
    read_optional,
    start_gate,
    system_io,
    top_resident,
)
from .meter import MemoryMeter, Readers

if TYPE_CHECKING:
    from .queue import (
        _BLOCKED_KEYS,
        _RUNS,
        BLOCKED_REFRESH_S,
        DEFAULT_LANE,
        GB,
        _live_tickets,
        _note_start,
        _utc,
        _write_json,
        default_home,
        owner_of,
    )
    from .queue_lanes import (
        EXPRESS_LOCK,
        GPU_PLACE_LOCK,
        _gpu_reason,
        _gpu_starts,
        _gpu_tickets,
        _note_gpu_start,
        _slot_locks,
        _take_slot,
        _wait_gpu,
        _wait_turn,
        _with_express,
        gpu_ahead,
        lent_place,
    )
    from .queue_orders import _park, _write_queued
    from .queue_peaks import (
        BACKFILL_S,
        _budget,
        _gpu_lent,
        _local_runs,
        _ram,
        _timestamp,
        budget_reason,
        gpu_backfill_head,
        history_peaks,
        is_local_ci_check,
        is_small_job,
        is_tiny_job,
        lane_default_peak,
        predict_peak,
        remote_lanes,
        running_jobs,
        small_gate,
        small_job_limit,
        tiny_job_limit,
    )
    from .queue_shares import _hold_lane, _hold_seconds, _quick_failure, _without_wrappers, load_busy, tree_footprint


def idle_with_stale_swap(
    config: GuardConfig, compressor: int | None, level: int, others: list[dict[str, Any]]
) -> str:
    """Why swap over the gate does not hold the start now, or "" when it still does. macOS does not
    page swapped-out memory back in once memory is free again, so swap can stay above the gate for
    hours. With the compressor at its gate or under, such swap is stale when the memory level is at
    gate_stale_swap_level (35 %) or over (the compressor then up to
    gate_stale_compressor, 24 GB), or when no local queue job runs and the level is at the
    start gate or over."""
    if compressor is None:
        return ""
    if compressor <= config.gate_compressor:
        if not others and level >= config.gate_level:
            return (
                f"no local queue job runs, memory available is {level}% and the compressor "
                f"{_gb(compressor)}"
            )
        if level >= config.gate_stale_swap_level:
            return (
                f"memory available is {level}% (>= {config.gate_stale_swap_level}%) and the "
                f"compressor {_gb(compressor)}"
            )
    elif level >= config.gate_stale_swap_level and compressor <= config.gate_stale_compressor:
        return (
            f"memory available is {level}% (>= {config.gate_stale_swap_level}%) and the compressor "
            f"{_gb(compressor)} holds idle pages (<= {_gb(config.gate_stale_compressor)})"
        )
    return ""


def _gate_for(
    entry: dict[str, Any], config: GuardConfig, io: GuardIO, home: Path, ticket: Path
) -> tuple[list[str], str]:
    """The gate's reasons to wait, and a note when swap over it was let pass on an idle Mac."""
    swap, level = io.swap_used(), io.level()
    compressor = read_optional(io.compressor)
    small = is_small_job(entry)
    if small:
        reasons = small_gate(config, swap, level, tiny=is_tiny_job(entry))
    else:
        reasons = start_gate(config, swap, compressor, level)
    note = ""
    # swap, and the compressor up to gate_stale_compressor, hold only pages of idle processes once
    # enough memory is available (29.10: 38 % available, compressor 18 GB, nothing started)
    stale = [r for r in reasons if r.startswith("swap ") or (
        r.startswith("compressor ") and compressor is not None
        and compressor <= config.gate_stale_compressor and level >= config.gate_stale_swap_level)]
    why = (
        idle_with_stale_swap(config, compressor, level, _local_runs(home, ticket)) if stale else ""
    )
    if why:
        reasons = [r for r in reasons if r not in stale]
        note = f"{stale[0]}, but {why}: the swap is stale"
    disk = disk_reason(home, heavy=not (small or is_local_ci_check(entry)))
    if disk:
        reasons = reasons + [disk]
    return reasons, note


PLACE_HOLD_S = 600.0


def _place_file(home: Path, who: str) -> Path:
    return home / "places" / (re.sub(r"[^A-Za-z0-9._-]+", "_", who) + ".json")


def keep_place(home: Path, who: str, ns: str) -> None:
    """`stageload reload --end-for-retry` ended a waiting run whose script queues the same --who
    again: its ticket's time is kept here for PLACE_HOLD_S, so the retry gets the same place."""
    path = _place_file(home, who)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, {"ns": ns, "until": time.time() + PLACE_HOLD_S})


def take_place(home: Path, who: str) -> str:
    """The ticket time kept for ``who``, once, or "" when none is kept or it ran out."""
    if not who:
        return ""
    path = _place_file(home, who)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        path.unlink()
    except (OSError, ValueError):
        return ""
    ns = str(data.get("ns") or "")
    return ns if ns.isdigit() and float(data.get("until") or 0) > time.time() else ""


def disk_free(home: Path) -> int:
    """Free bytes on the volume of the queue home (os.statvfs), what a new job's output lands on
    here."""
    st = os.statvfs(home)
    return st.f_bavail * st.f_frsize


def disk_reason(home: Path, heavy: bool = False) -> str:
    """No new job starts on this machine while its data volume has under $STAGELOAD_GATE_DISK_GB
    free (8 GiB by default: only an emergency floor, so a full disk cannot stop the system). A heavy
    job (not a small one: an H3 clip, a film build, a render) needs $STAGELOAD_GATE_HEAVY_DISK_GB
    (40 GiB by default) and the hold is written to ``disk-hold.json`` in the queue home for the
    office to read (25.11: the Mac sat at 18 GB free with every lane running). Running jobs are
    never touched."""
    try:
        limit = float(os.environ.get("STAGELOAD_GATE_DISK_GB", "8")) * GB
        if heavy:
            limit = max(limit, float(os.environ.get("STAGELOAD_GATE_HEAVY_DISK_GB", "40")) * GB)
        free = disk_free(home)
    except (OSError, ValueError):
        return ""
    if free >= limit:
        return ""
    if heavy:
        _write_json(home / "disk-hold.json", {"at": time.time(), "free_gib": round(free / GB, 1),
                                              "floor_gib": round(limit / GB)})
    return f"disk: {free / GB:.1f} GiB free < {limit / GB:.0f} GiB"


def _gate_words(entry: dict[str, Any], config: GuardConfig) -> str:
    if is_tiny_job(entry):
        return (f"tiny-job gate: available {config.pause_level}% only "
                f"(peak at most {_gb(tiny_job_limit())})")
    if is_small_job(entry):
        return (f"small-job gate swap {_gb(config.gate_stale_compressor)}, available {config.pause_level}% "
                f"(peak at most {_gb(small_job_limit())})")
    return f"start gate {gate_text(config)}"


def _wait_memory(
    ticket: Path,
    home: Path,
    entry: dict[str, Any],
    config: GuardConfig,
    io: GuardIO,
    signals: _Signals,
    until: float,
    slot: IO[str] | None = None,
    locks: Sequence[IO[str]] = (),
) -> tuple[bool, IO[str] | None]:
    """(True, the slot lock held) once the machine's readings are under the start gate, the
    guard's own room checks (--wait-free, --swap-limit, --busy and --quiet-for) pass and the job
    fits the budget; the ticket is then marked running while the budget's lock is held, so a
    guard of another lane that checks next counts it. Meanwhile the ticket holds its lane in the
    state ``mem-wait`` and says why.

    With ``slot``, the slot is given up while the job waits (its ticket says ``released``, and it
    is no holder of the lane), and taken back, any free one of ``locks``, when the way is clear:
    without blocking, so a signal still ends the wait and the lane never shows two holders for one
    running job. Without ``slot`` (a --gpu job, which holds the GPU's turn) the slot is kept.

    A render, a 12-worker CPU job on another lane, a build and Blender jobs ran at once; the
    compressor reached 15 GB and only 0.1 GB was free. The render's footprint missed Metal memory,
    and each lane waited only for itself.
    """
    ram = _ram()
    own = int(entry.get("mem_peak") or lane_default_peak(entry.get("lane")))
    last: tuple[str, ...] = ()
    released = False
    regexes = [re.compile(pattern) for pattern in config.busy]
    quiet: dict[str, float | None] = {"since": None}
    room_config = config
    if entry.get("gpu"):
        gpu_wait_free_max = int(os.environ.get("STAGELOAD_GPU_WAIT_FREE_MAX", "45"))
        # GPU starts are protected by the budget and gates, not a caller's high --wait-free.
        room_config = replace(config, wait_free=min(config.wait_free, gpu_wait_free_max))

    def idle() -> bool:
        return bool(idle_with_stale_swap(config, read_optional(io.compressor), io.level(),
                                         _local_runs(home, ticket)))

    with (home / "queue" / "budget.lock").open("a") as budget_lock:
        while True:
            if signals.count:
                return False, slot
            reasons, note = _gate_for(entry, config, io, home, ticket)
            # 30.10: --wait-free (default 35 %) held small jobs at 27 % although their own gate
            # floor is the pause level (25 %); for a small job only its own gate counts
            small = is_small_job(entry)
            # --wait-free at the gate's level says it once
            reasons += [r for r in _no_room_reasons(room_config, io, regexes, quiet, idle)
                        if r not in reasons and not (small and r.startswith("memory available"))]
            if released and not reasons and entry.get("express"):
                # 30.11: a run of the express place takes it back only when the budget has room,
                # not for the milliseconds of a check that fails: two runs doing that held the
                # place half of the time and a release step placed first could not take it
                over_now = _budget(home, ticket, own, config, ram, io.level() * ram // 100)[0]
                if over_now:
                    reasons.append(over_now)
            if released and not reasons:
                # the way is clear: take a slot back, after whoever ran in it meanwhile. The
                # blocked marks stay until the real start: a job that waited long keeps its claim
                live = _live_tickets(ticket.parent)
                if lent_place(ticket.parent, entry, live):
                    extra: list[IO[str]] = []
                    _with_express(ticket.parent, extra)
                    locks = [*locks, *[x for x in extra if not any(
                        Path(k.name).name == EXPRESS_LOCK for k in locks)]]
                taken = _take_slot(list(locks) or [slot])
                if taken is not None and Path(taken.name).name == EXPRESS_LOCK:
                    entry["express"] = True
                if taken is None:
                    reasons.append("the lane's slots are taken by runs that passed while we waited")
                else:
                    slot, released = taken, False
                    entry.pop("released", None)
                    _write_json(ticket, entry)
                    continue
            if not reasons:
                fcntl.flock(budget_lock.fileno(), fcntl.LOCK_EX)
                try:
                    over, passed = _budget(home, ticket, own, config, ram, io.level() * ram // 100)
                    if over:
                        reasons.append(over)
                    # under the budget's lock: a head and the run that went before it check
                    # each other, so they never start on the GPU together
                    lent = _gpu_lent(home, ticket, entry, config) if entry.get("gpu") else ""
                    if lent:
                        reasons.append(lent)
                    if not reasons:
                        if passed is not None:
                            entry["backfill"] = str(passed.get("who") or passed.get("pid"))
                            io.log(f"queue: going before {entry['backfill']}, which waits for "
                                   f"the budget (expected at most {BACKFILL_S / 60:.0f} min)")
                        entry.pop("mem_wait", None)
                        for key in _BLOCKED_KEYS:
                            entry.pop(key, None)
                        entry.update(state="running", started=_utc())
                        _write_json(ticket, entry)
                        if note:
                            io.log(f"queue: starting although {note}")
                        if own + config.reserve > ram:
                            io.log(f"queue: predicted peak {_gb(own)} + reserve "
                                   f"{_gb(config.reserve)} > RAM {_gb(ram)}: it starts alone")
                        return True, slot
                finally:
                    fcntl.flock(budget_lock.fileno(), fcntl.LOCK_UN)
            reason = "; ".join(reasons)
            kinds = tuple(r.split(" ", 1)[0] for r in reasons)
            now = time.time()
            if slot is not None and not released:
                # 29.10: a run that waited here kept its lane's only slot, and three runs that
                # could have started waited behind it. The slot is free while we wait.
                fcntl.flock(slot.fileno(), fcntl.LOCK_UN)
                released = True
            stale = now - float(entry.get("blocked_at") or 0) >= BLOCKED_REFRESH_S
            if entry.get("mem_wait") != reason or (released and stale):
                entry.update(state="mem-wait", mem_wait=reason)
                entry.setdefault("turn", _utc())
                if released:
                    entry.update(blocked=reason, blocked_at=now, released=True)
                    entry.setdefault("blocked_since", now)
                _write_json(ticket, entry)
            if kinds != last:
                io.log(f"queue: waiting for memory ({reason}; {_gate_words(entry, config)}, "
                       f"our predicted peak {_gb(own)} by {entry.get('mem_peak_from')})")
                last = kinds
            if io.clock() >= until:
                io.log(f"queue: no memory after {config.start_timeout:.0f} s ({reason})")
                return False, slot
            _nap(io, config.poll, signals)


def run_queued(
    cmd: Sequence[str],
    config: GuardConfig,
    *,
    io: GuardIO | None = None,
    home: Path | None = None,
    lane: str = DEFAULT_LANE,
    who: str = "",
    trace: Path | None = None,
    owner: str | None = None,
    deadline: str | None = None,
    gpu: bool = False,
    mem_peak: int | None = None,
    what: str = "",
    cwd: str | None = None,
    run_args: Sequence[str] | None = None,
    since: str | None = None,
) -> int:
    """Run ``cmd`` in its turn. ``lane`` may list several lanes, comma-separated («win,light»):
    the entry waits in each, and the first where it can start now (its turn, a free slot, and for
    a lane of this machine the start gate, the budget and the GPU) takes it; the entries in the
    others are dropped. The command gets the lane in $STAGELOAD_LANE.

    The ticket and the history keep ``cmd`` as ``argv``, ``cwd`` and ``run_args`` (the flags of
    `stageload run` itself), so `stageload requeue` can restore the command after a signal ends
    it. ``since`` is when the run was first queued (a parked run started again): its ticket shows
    it, and the start timeout counts from it."""
    parkable = io is None and os.environ.get("STAGELOAD_PARK", "1") != "0"
    io = io or system_io()
    if cwd is None:
        try:
            cwd = os.getcwd()
        except OSError:
            cwd = None
    home = Path(home) if home is not None else default_home()
    slot_deadline = None
    if not deadline:
        # 22.11: the queue orders each job by the slot it serves.
        slot_deadline = slots.slot_for(who, home)
        if slot_deadline:
            deadline = slot_deadline
    lanes = list(dict.fromkeys(x.strip() for x in lane.split(",") if x.strip())) or [DEFAULT_LANE]
    io = replace(io, processes=_without_wrappers(io.processes, home))
    # `stageload reload` hands a run the time of the ticket it replaces, so the new run keeps
    # that place in the lane;
    # popped, so a `stageload run` inside the command takes a time of its own
    keep_ns, _, keep_who = os.environ.pop("STAGELOAD_TICKET_NS", "").partition(":")
    keep = keep_ns.isdigit() and keep_who == who  # «ns:who»: a wrapper's other runs
    # (h3_shot's -up) take their own time
    if not keep:
        keep_ns = take_place(home, who)
        keep = bool(keep_ns)
    name = f"{int(keep_ns) if keep else time.time_ns():020d}-{os.getpid()}.json"
    peaks = history_peaks(home)
    choices: list[tuple[Path, Path, list[IO[str]]]] = []
    entries: list[dict[str, Any]] = []
    for one in lanes:
        lane_dir = home / "queue" / one
        lane_dir.mkdir(parents=True, exist_ok=True)
        entry = {"pid": os.getpid(), "who": who, "owner": owner_of(who, owner), "lane": one,
                 "cmd": " ".join(cmd)[:300], "since": since or _utc(), "state": "waiting",
                 "argv": list(cmd), "cwd": cwd,
                 "run_args": list(run_args) if run_args is not None else None}
        if len(lanes) > 1:
            entry["lanes"] = lanes
        if what:
            entry["what"] = what  # what it makes and what for, in plain English
        if deadline:
            entry["deadline"] = deadline
            if slot_deadline:
                entry["deadline_by"] = "slot"
                entry["slot"] = slot_deadline
        if gpu and one not in remote_lanes():
            # a GPU on another machine is not this machine's GPU: a remote lane never takes the local GPU turn
            entry["gpu"] = True
        # what the other guards sum to see whether a job fits the machine
        entry["mem_peak"], entry["mem_peak_from"] = predict_peak(entry["cmd"], who, mem_peak,
                                                                 peaks, lane=one)
        _write_json(lane_dir / name, entry)
        entries.append(entry)
        choices.append((lane_dir, lane_dir / name, _slot_locks(lane_dir)))
    _write_queued(home, entries[0])
    queued_at = io.clock()
    if since:
        # a parked run started again: the 24 h to start count from when it was first queued
        queued_at -= max(0.0, time.time() - _timestamp(since))
    until = queued_at + config.start_timeout
    lock: IO[str] | None = None
    gpu_lock = (home / "queue" / "gpu.lock").open("a") if gpu else None
    room = False
    ticket = choices[0][1]

    def startable(lane_dir: Path, ticket: Path) -> str:
        """Why the run could not start in this lane now ("" when it could): for a run of several
        lanes the gate and the budget, for a --gpu run the GPU. A --gpu run takes no slot while
        another --gpu run holds the GPU (29.10: one in gpu-wait held the second ram slot for the
        whole render, and the jobs without --gpu behind it waited for nothing)."""
        if lane_dir.name in remote_lanes():
            return ""
        mine = entries[[c[1] for c in choices].index(ticket)]
        reasons = []
        if len(choices) > 1:
            reasons, _ = _gate_for(mine, config, io, home, ticket)
            over = budget_reason(home, ticket, int(mine["mem_peak"]), config, _ram())
            if over:
                reasons.append(over)
        if gpu:
            ahead = gpu_ahead(ticket, _gpu_tickets(home), _gpu_starts(home))
            if ahead and gpu_backfill_head(home, ticket, config) is not None:
                ahead = [d for d in ahead if d.get("state") in _RUNS]
            if ahead:
                reasons.append(f"the GPU is taken, {_gpu_reason(ahead)}")
        return "; ".join(reasons)

    try:
        with _Signals() as signals:
            def park() -> None:
                _park(choices[0][0], ticket, cmd, config, home=home, lane=lanes[0], who=who,
                      trace=trace, owner=owner, deadline=deadline, gpu=gpu, mem_peak=mem_peak,
                      what=what, cwd=cwd, run_args=run_args)

            taken = _wait_turn(choices, config, io, signals, until,
                               startable if len(choices) > 1 or gpu else None,
                               park if parkable and len(choices) == 1 else None, gpu=gpu)
            turn = taken is not None
            if taken is not None:
                index, lock = taken
                lane_dir, ticket, _ = choices[index]
                entry = entries[index]
                for other, (_, path, locks) in enumerate(choices):
                    if other != index:
                        # the other slot locks of our lane stay open: _wait_memory may give the
                        # slot up and take any free one back
                        path.unlink(missing_ok=True)
                        for unused in locks:
                            unused.close()
                if len(choices) > 1:
                    io.log(f"queue: took the {lane_dir.name} lane of {','.join(lanes)}")
                if Path(lock.name).name == EXPRESS_LOCK:
                    entry["express"] = True     # it holds none of the lane's slots
                    _write_json(ticket, entry)
                    io.log(f"queue: took the express place of {lane_dir.name}")
                elif Path(lock.name).name == GPU_PLACE_LOCK:
                    entry["gpu_place"] = True   # it holds the GPU place, not a lane slot
                    _write_json(ticket, entry)
                    io.log(f"queue: took the GPU place of {lane_dir.name}")
            else:
                lane_dir, entry = choices[0][0], entries[0]
            if lane_dir.name == DEFAULT_LANE:
                # the shared list names the engines that fill the memory; a lane such as codex
                # waits on a remote quota instead, and holding it behind those engines only
                # wastes its turn
                config = replace(config, busy=tuple(config.busy) + load_busy(home))
            if turn and gpu_lock is not None:
                entry.update(state="gpu-wait", turn=_utc())
                _write_json(ticket, entry)
                before = _wait_gpu(ticket, home, gpu_lock, config, io, signals, until)
                turn = before is not None
                if turn:
                    entry["gpu_turn"] = True
                    if before:
                        # the head keeps the GPU's lock while it waits; it waits for us (_gpu_lent)
                        entry["backfill"] = before
                        io.log(f"queue: taking the GPU before {before}, which waits for the "
                               f"budget (expected at most {BACKFILL_S / 60:.0f} min)")
                    _write_json(ticket, entry)
            # A lane that runs its command on another machine over ssh uses none of this Mac's
            # memory, so the local start gate, the room checks and the budget do not hold it.
            if turn and lane_dir.name in remote_lanes():
                room = True
                # nor do its readings pause or stop it once it runs; it is still traced
                config = replace(config, watch_memory=False)
            elif turn:
                # a --gpu run already holds the GPU turn here: it keeps its slot, so the next
                # --gpu run cannot take the slot and wait for the GPU this one holds (29.10)
                room, retaken = _wait_memory(ticket, home, entry, config, io, signals, until,
                                             None if gpu else lock, choices[index][2])
                lock = retaken or lock
            if gpu:
                # never paused: stopped at once at the kill floor instead
                config = replace(config, pausable=False,
                                 kill_free=max(config.kill_free, GPU_KILL_LEVEL))
            if signals.first is not None:
                io.log(f"queue: got {_signal_name(signals.first)} before starting the command")
                # a line in the history even though nothing ran: `stageload requeue` finds it there
                _write_history(home, {**_record_of(entry), "exit": 128 + signals.first,
                                      "state": "waiting",
                                      "waited_s": round(io.clock() - queued_at, 1), "run_s": 0.0,
                                      "peak_footprint": None, "paused_s": 0.0, "trace": None})
                return 128 + signals.first
            if not turn or not room:
                return EXIT_NO_ROOM
            entry.update(state="running", started=_utc())
            if trace is not None:
                entry["trace"] = str(trace)  # the other guards read it to tell whose swap it is
            _write_json(ticket, entry)
            _note_start(lane_dir, entry["owner"])
            if gpu_lock is not None:
                _note_gpu_start(home, entry["owner"])
            waited = io.clock() - queued_at
            io = replace(io, jobs=running_jobs(home, ticket))
            if io.neighbours is top_resident:
                # outside the queue: leave out every queued run and what it started, not only ours
                io = replace(io, neighbours=lambda: top_resident(_queue_pids(home)))
            if io.outside is outside_footprint:
                io = replace(io, outside=lambda: outside_footprint(_queue_pids(home)))
            assert lock is not None
            locks = (lock,) if gpu_lock is None else (lock, gpu_lock)
            began = time.monotonic()
            code = _run(cmd, config, io, signals, locks, home, entry, trace, waited, ticket)
            hold = _hold_seconds(_quick_failure(code, time.monotonic() - began))
            if hold > 0:
                _hold_lane(lane_dir, entry["owner"], who, hold)
            return code
    finally:
        for _, path, locks in choices:
            path.unlink(missing_ok=True)
            for one_lock in locks:
                one_lock.close()
        if gpu_lock is not None:
            gpu_lock.close()


def _queue_pids(home: Path) -> set[int]:
    pids = {os.getpid()}
    root = home / "queue"
    for lane_dir in (p for p in root.iterdir() if p.is_dir()):
        pids.update(int(d["pid"]) for _, d in _live_tickets(lane_dir) if d.get("pid"))
    return pids


def _state_writer(
    ticket: Path | None, entry: dict[str, Any], pauses: list[float]
) -> Callable[[str], None]:
    """What the guard calls when it pauses or resumes the command: the ticket shows the state,
    and ``pauses`` keeps the seconds paused (an open pause as a negative start time)."""

    def note(state: str) -> None:
        if state == "paused":
            entry.update(state="paused", paused_since=_utc())
            pauses.append(-time.monotonic())
        else:
            entry["state"] = "running"
            entry.pop("paused_since", None)
            if pauses and pauses[-1] < 0:
                pauses[-1] = time.monotonic() + pauses[-1]
        if ticket is not None:
            _write_json(ticket, entry)

    return note


def _paused_seconds(pauses: list[float]) -> float:
    now = time.monotonic()
    return sum(now + p if p < 0 else p for p in pauses)


def _run(
    cmd: Sequence[str],
    config: GuardConfig,
    io: GuardIO,
    signals: _Signals,
    locks: tuple[IO[str], ...],
    home: Path,
    entry: dict[str, Any],
    trace: Path | None,
    waited: float,
    ticket: Path | None = None,
) -> int:
    swap_at_start = io.swap_used()
    limit = swap_at_start + config.swap_budget
    if config.swap_limit is not None and swap_at_start >= config.swap_limit:
        # If a run starts above its --swap-limit, set a fresh limit from the starting swap plus its
        # budget; otherwise the first sample would stop it before it can run.
        io.log(
            f"queue: swap {_gb(swap_at_start)} is over this run's limit "
            f"{_gb(config.swap_limit)} at the start: "
            f"its limit is {_gb(limit)}, the start plus its budget"
        )
        config = replace(config, swap_limit=limit)
    if config.swap_limit is not None:
        limit = min(limit, config.swap_limit)
    watch = (f"stop above {_gb(limit)} or under {config.kill_free}% available twice"
             if config.watch_memory else "it runs on another machine: never paused or stopped "
             "for this machine's memory")
    io.log(f"queue: start in {entry['lane']} after {waited:.0f} s, swap {_gb(swap_at_start)}, "
           f"{watch}")
    try:
        # the command keeps the lane's lock (and the GPU's) open: they stay taken while it runs
        # the lane it runs in: a run of several lanes picks a remote or a local tool by it
        env = {**os.environ, "STAGELOAD_LANE": entry["lane"]}
        proc = subprocess.Popen(list(cmd), start_new_session=True, env=env,
                                pass_fds=tuple(lock.fileno() for lock in locks))
    except OSError as error:
        io.log(f"queue: cannot start {cmd[0]!r}: {error.strerror or error}")
        return EXIT_CANNOT_START
    started = io.clock()
    entry["pgid"] = proc.pid  # what the queue resumes if this run dies while the command is paused
    if ticket is not None:
        _write_json(ticket, entry)
    pauses: list[float] = []
    io = replace(io, on_state=_state_writer(ticket, entry, pauses))
    meter = None
    if trace is not None:
        readers = Readers(footprint=lambda: tree_footprint(proc.pid), swap_used=io.swap_used,
                          level=io.level, compressor=io.compressor, wired=io.wired)
        meta = {"who": entry["who"], "lane": entry["lane"], "cmd": entry["cmd"]}
        meter = MemoryMeter(trace, meta=meta, readers=readers).__enter__()
    try:
        code = _watch(proc, config, io, signals, limit, swap_at_start)
    except BaseException:
        _stop_group(proc, config.grace, signals)
        raise
    finally:
        if meter is not None:
            meter.__exit__(None, None, None)
    summary = meter.summary() if meter is not None else {}
    swap = summary.get("swap", {})
    record = {
        **_record_of(entry),
        "exit": code,
        "waited_s": round(waited, 1),
        "run_s": round(io.clock() - started, 1),
        "peak_footprint": summary.get("peak_footprint"),
        "swap_start": swap.get("start"),
        "swap_peak": swap.get("peak"),
        "swap_end": swap.get("end"),
        "min_level": summary.get("min_level"),
        "paused_s": round(_paused_seconds(pauses), 1),
        "trace": str(trace) if trace is not None else None,
    }
    _write_history(home, record)
    peak = record["peak_footprint"]
    io.log(
        f"queue: exit {code} after {record['run_s']:.0f} s"
        + (f" (paused {record['paused_s']:.0f} s of them)" if record["paused_s"] else "")
        + (f", peak {_gb(peak)}" if peak else "")
        + (f", trace {trace}" if trace is not None else "")
    )
    return code


def _record_of(entry: dict[str, Any]) -> dict[str, Any]:
    """The fields of a history line that come from the ticket: who and what ran, and how to run it
    again (``argv``, ``cwd``, ``run_args``; None for a run of an older stageload)."""
    return {"end": _utc(), "lane": entry["lane"], "who": entry["who"],
            "what": entry.get("what") or "", "cmd": entry["cmd"], "pid": entry.get("pid"),
            "owner": entry.get("owner"), "argv": entry.get("argv"), "cwd": entry.get("cwd"),
            "run_args": entry.get("run_args")}


def _write_history(home: Path, record: dict[str, Any]) -> None:
    with (home / "history.jsonl").open("a", encoding="utf-8") as history:
        history.write(json.dumps(record) + "\n")
