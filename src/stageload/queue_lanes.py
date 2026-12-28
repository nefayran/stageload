# stageload queue part: Lane slots, the express and GPU places, the lane gate, waiting for a turn and for the GPU.
# Loaded into queue.py's own namespace in order (see queue.py), so every name here is a name of stageload.queue and
# tests may patch it there. Do not import this file.

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from . import order as order_rules
from .guard import GuardConfig, GuardIO, _nap, _Signals

if TYPE_CHECKING:
    from .queue import (
        _RUNS,
        DEFAULT_LANE,
        FAR_POLL_S,
        _clear_blocked,
        _holds_lane,
        _last_starts,
        _live_tickets,
        _mark_blocked,
        _mark_gate_held,
        _write_json,
        fair_order,
    )
    from .queue_peaks import _timestamp, expected_run_s, gpu_backfill_head, remote_lanes
    from .queue_shares import _active_hold, _home_of, held_for, lane_ahead


LANE_SLOT_DEFAULTS = {
    DEFAULT_LANE: 2, "light": 2, "codex": 3, "win": 1, "win-cpu": 2, "giz": 2, "mac-cpu": 1,
}  # remote lanes: one slot per machine, more for a hosted service


def lane_slots(lane: str) -> int:
    """How many runs of a lane may hold it at once: $STAGELOAD_<LANE>_SLOTS, else 2 in ram, 2 in
    light (29.10: a browser session held its one slot for 100 minutes while builds waited), 3 in
    codex (its jobs call a hosted image service and use no local memory), 1 in win (an 8 GB
    RTX 4060; 30.10: two GPU jobs side by side made Real-CUGAN fail its frames and ended a
    4K master; CPU work goes to win-cpu), 2 in win-cpu (a 20-thread machine whose jobs are often network or disk bound),
    1 in mac-cpu (long CPU-only work on the Mac such as video encodes; 21.11: two 2-hour Short builds held both ram
    slots while 20 H3 clips waited for the GPU; with two slots, two builds booked 2 x 3 GB and an H3 clip's 28 GB
    no longer fit the budget beside them, so the GPU stood again; one build leaves room for H3) and 1 elsewhere.
    A second ram run still has to fit the budget and pass the start gate, and two --gpu runs never
    run together. A local --gpu run may use the GPU place beside full slots held by non-GPU runs."""
    try:
        return max(1, int(os.environ[f"STAGELOAD_{lane.upper().replace('-', '_')}_SLOTS"]))
    except (KeyError, ValueError):
        return LANE_SLOT_DEFAULTS.get(lane, 1)


def _slot_locks(lane_dir: Path) -> list[IO[str]]:
    """One lock file per slot: run.lock, then run-1.lock, ... The command inherits the one its run
    took, so the slot stays taken while it runs even if the run is killed with SIGKILL."""
    names = ["run.lock"] + [f"run-{i}.lock" for i in range(1, lane_slots(lane_dir.name))]
    return [(lane_dir / name).open("a") for name in names]


# One more place beside a lane's slots, only for a run of seconds on a priority line (order.py):
# two long runs held both ram slots for hours while a 15-second job its line asked to run first
# waited behind them with the GPU free. The gate, the budget and the GPU still hold it.
EXPRESS_LOCK = "express.lock"
GPU_PLACE_LOCK = "gpu-place.lock"


def _tiny(lane_dir: Path, data: dict[str, Any], live: list[tuple[Path, dict[str, Any]]]) -> bool:
    medians = order_rules.kind_medians(_home_of(live))
    return order_rules.tiny_priority(lane_dir.name, data, medians) is not None


def _with_express(lane_dir: Path, locks: list[IO[str]]) -> None:
    """The express place joins the run's own locks, after its slots, so a free slot goes first."""
    if not any(Path(lock.name).name == EXPRESS_LOCK for lock in locks):
        locks.append((lane_dir / EXPRESS_LOCK).open("a"))


def gpu_place(
    lane_dir: Path, data: dict[str, Any], live: list[tuple[Path, dict[str, Any]]]
) -> bool:
    """A local GPU run may take the separate place while every lane slot is held by non-GPU runs."""
    if not data.get("gpu") or lane_dir.name in remote_lanes():
        return False
    if any(d.get("gpu") and (d.get("state") == "running" or d.get("gpu_turn")) for _, d in live):
        return False
    holders = [
        d for _, d in live
        if _holds_lane(d) and not d.get("gpu") and not d.get("released")
        and not d.get("express") and not d.get("gpu_place")
    ]
    return len(holders) >= lane_slots(lane_dir.name)


def _with_gpu_place(lane_dir: Path, locks: list[IO[str]]) -> None:
    """The GPU place is separate from the lane slots and remains locked for the whole run."""
    if not any(Path(lock.name).name == GPU_PLACE_LOCK for lock in locks):
        locks.append((lane_dir / GPU_PLACE_LOCK).open("a"))


# 25.11: a --gpu head waiting for the memory gate (51 % < 75 % under a 96-minute run) kept one of the
# ram lane's two slots, the other held that run, and four jobs that fit the budget (a key check, a
# sound bed) waited 90 minutes for a slot with the head running nothing. While such a head waits, the
# express place is open to one non-GPU job expected to end within HEAD_BACKFILL_S; the gate, the
# budget and the GPU still hold it, and the head keeps its own slot.
HEAD_BACKFILL_S = 30 * 60.0


def gpu_head_idle(live: list[tuple[Path, dict[str, Any]]]) -> bool:
    """A --gpu job holds a slot of the lane but waits for memory: it runs nothing."""
    return any(d.get("gpu") and d.get("gpu_turn") and d.get("state") == "mem-wait"
               and not d.get("released") and not d.get("express") for _, d in live)


# 25.11: drama-ep02-rough (expected 13 min) and w23-vo-pick (2.1 h) held both light slots for 4 to
# 5 hours; local-ci-686 (2 minutes) waited 2.5 h and NOW's showcase step timed out twice in the queue.
# 26.11: drama-ep02-rough held one light slot for 10 h while the other went from one w23-vo-pick to
# the next (30 min each); seven jobs (local-ci-stack with nine AllKeep PRs, two showcases, SH121's
# music and animatic) waited 50-80 min for that one slot, and no place was lent because one holder
# was always young. While every slot of the lane is held and one of them by a run older than
# LONG_HOLD_S, the express place is lent the same way as under an idle --gpu head.
LONG_HOLD_S = 60 * 60.0


def slots_held_long(lane_dir: Path, live: list[tuple[Path, dict[str, Any]]]) -> bool:
    """Every slot of the lane is held, one of them by a run that started more than LONG_HOLD_S ago."""
    holders = [d for _, d in live if _holds_lane(d) and not d.get("released")
               and not d.get("express") and not d.get("gpu_place")]
    if len(holders) < lane_slots(lane_dir.name):
        return False
    now = time.time()
    return any(0 < _timestamp(d.get("started")) < now - LONG_HOLD_S for d in holders)


def lent_place(lane_dir: Path, data: dict[str, Any], live: list[tuple[Path, dict[str, Any]]]) -> bool:
    """``data`` may take the express place while a --gpu head of its lane waits for memory, or
    while long runs hold every slot of the lane."""
    if data.get("gpu") or lane_dir.name in remote_lanes():
        return False
    if not (gpu_head_idle(live) or slots_held_long(lane_dir, live)):
        return False
    expect = expected_run_s(_home_of(live), data)
    return expect is not None and expect <= HEAD_BACKFILL_S


def _take_slot(locks: list[IO[str]]) -> IO[str] | None:
    for lock in locks:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock
        except BlockingIOError:
            continue
    return None


def _nap_until_change(io: GuardIO, seconds: float, signals: _Signals, lane_dir: Path) -> None:
    """Nap in one-second slices until a signal or a change to the lane directory."""
    try:
        mtime = lane_dir.stat().st_mtime_ns
    except OSError:
        return
    while seconds > 0:
        if signals.count:
            return
        duration = min(1.0, seconds)
        io.sleep(duration)
        seconds -= duration
        try:
            if lane_dir.stat().st_mtime_ns != mtime:
                return
        except OSError:
            return


GATE_TTL_S = 30.0
_gate_seen: dict[str, tuple[float, str]] = {}


def lane_gate(lane_dir: Path, ticket: Path | None = None, data: dict[str, Any] | None = None) -> str:
    """A lane's own start check: an executable ``<home>/gates/<lane>`` runs before a run of that
    lane starts and exits non-zero while the lane should take nothing new, for example while the
    machine behind a remote lane is too hot; the first line it prints is the reason the run
    waits. It runs again at most every 30 s. A gate that cannot run does not stop the lane.
    The gate is told which run asks, so it can hold one run (say, a clip another machine is
    already rendering) while the rest of the lane goes: STAGELOAD_GATE_WHO, STAGELOAD_GATE_PID and
    STAGELOAD_GATE_TICKET;
    each ticket keeps its own answer."""
    gate = lane_dir.parent.parent / "gates" / lane_dir.name
    if not (gate.is_file() and os.access(gate, os.X_OK)):
        return ""
    data = data or {}
    key = f"{gate}|{ticket or ''}"
    now = time.monotonic()
    seen = _gate_seen.get(key)
    if seen and now - seen[0] < GATE_TTL_S:
        return seen[1]
    env = {**os.environ, "STAGELOAD_GATE_WHO": str(data.get("who") or ""),
           "STAGELOAD_GATE_PID": str(data.get("pid") or ""), "STAGELOAD_GATE_TICKET": str(ticket or "")}
    try:
        p = subprocess.run([str(gate)], capture_output=True, text=True, timeout=60, env=env)
        lines = p.stdout.strip().splitlines()
        reason = (
            "" if p.returncode == 0 else
            (lines[0] if lines else f"the lane's gate says wait (exit {p.returncode})")[:200]
        )
    except (OSError, subprocess.SubprocessError):
        reason = ""
    _gate_seen[key] = (now, reason)
    return reason


def _wait_turn(
    choices: list[tuple[Path, Path, list[IO[str]]]],
    config: GuardConfig,
    io: GuardIO,
    signals: _Signals,
    until: float | None = None,
    startable: Callable[[Path, Path], str] | None = None,
    park: Callable[[], None] | None = None,
    gpu: bool = False,
) -> tuple[int, IO[str]] | None:
    """The first of the lanes (lane dir, ticket, slot locks) where the entry has its turn and a
    slot lock is ours, and that lock; None after ``until`` or on a signal. With ``startable``, a
    lane counts only when it also says "" (no reason the run could not start there now); while
    it gives a reason the ticket is marked blocked, so the entries behind may go first."""
    deadline = io.clock() + config.start_timeout if until is None else until
    last = ""
    while True:
        if signals.count:
            return None
        reasons = []
        far_lane = None
        for index, (lane_dir, ticket, locks) in enumerate(choices):
            live = _live_tickets(lane_dir)
            hold = _active_hold(lane_dir)
            ahead, reason = lane_ahead(ticket, live, _last_starts(lane_dir), hold,
                                      lane_slots(lane_dir.name))
            if len(choices) == 1 and reason and len(ahead) > lane_slots(lane_dir.name) + 8:
                far_lane = lane_dir
            mine = dict(live).get(ticket)
            on_gpu_place = mine is not None and gpu_place(lane_dir, mine, live)
            if not reason and startable is not None:
                reason = startable(lane_dir, ticket)
                if reason and mine is not None:
                    _mark_blocked(ticket, mine, reason, time.time(), gpu=gpu)
            if not reason:
                reason = lane_gate(lane_dir, ticket, mine)
                if reason and mine is not None:
                    _mark_gate_held(ticket, mine, reason, time.time())
            if not reason:
                if mine is not None:
                    _clear_blocked(ticket, mine)  # the mark is for a turn we could not take
                tiny = mine is not None and _tiny(lane_dir, mine, live)
                lent = mine is not None and lent_place(lane_dir, mine, live)
                if on_gpu_place:
                    _with_gpu_place(lane_dir, locks)
                elif tiny or lent:
                    _with_express(lane_dir, locks)
                lock = _take_slot(locks)
                if lock is not None:
                    if held_for(ticket, dict(live).get(ticket, {}), hold):
                        (lane_dir / "hold.json").unlink(missing_ok=True)  # used up
                    if Path(lock.name).name == GPU_PLACE_LOCK and mine is not None:
                        mine["gpu_place"] = True
                        _write_json(ticket, mine)
                    return index, lock
                reason = ("the GPU place is taken" if on_gpu_place
                          else "the express place is taken" if tiny
                          else "the place lent while a GPU job waits for memory is taken" if lent
                          else "the lane is still held by a command whose run is gone")
            reasons.append(reason if len(choices) == 1 else f"{lane_dir.name}: {reason}")
        reason = "; ".join(reasons)
        where = ",".join(lane_dir.name for lane_dir, _, _ in choices)
        kind = re.sub(r"\d+(?:\.\d+)?", "#", reason)  # the readings move every poll
        if kind != last:
            io.log(f"queue: waiting in {where} ({reason})")
            last = kind
        if io.clock() >= deadline:
            io.log(f"queue: no turn after {config.start_timeout:.0f} s ({reason})")
            return None
        if far_lane is not None and park is not None:
            park()  # replaces this process; it does not return
        if far_lane is not None:
            # Polling cost grows quadratically with waiters. Far back, many others must start
            # first; nap longer but wake as soon as the lane changes.
            _nap_until_change(io, FAR_POLL_S, signals, far_lane)
        else:
            _nap(io, config.poll, signals)


def _gpu_tickets(home: Path) -> list[tuple[Path, dict[str, Any]]]:
    """GPU entries of every lane that hold their lane's turn: running, or waiting for the GPU."""
    root = home / "queue"
    found = []
    for lane_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        found += [(p, d) for p, d in _live_tickets(lane_dir) if d.get("gpu") and _holds_lane(d)]
    return found


def _gpu_starts(home: Path) -> dict[str, int]:
    try:
        noted = json.loads((home / "queue" / "gpu-owners.json").read_text(encoding="utf-8"))
        return {owner: int(start) for owner, start in noted.items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def _note_gpu_start(home: Path, owner: str) -> None:
    starts = _gpu_starts(home)
    starts[owner] = time.time_ns()
    _write_json(home / "queue" / "gpu-owners.json", starts)


def gpu_ahead(
    ticket: Path, tickets: list[tuple[Path, dict[str, Any]]], last: dict[str, int]
) -> list[dict[str, Any]]:
    """The GPU entries that go before ``ticket``: one that runs or already holds the GPU, then the
    others at the head of their lanes in fair order, as within a lane."""
    by_path = dict(tickets)
    def has_gpu(d: dict[str, Any]) -> bool:
        return d.get("state") == "running" or bool(d.get("gpu_turn"))

    using = [d for _, d in tickets if has_gpu(d)]
    as_lane = [(p, {**d, "state": "running" if has_gpu(d) else "waiting"}) for p, d in tickets]
    order = fair_order(as_lane, last)
    ahead = [by_path[p] for p in order[: order.index(ticket)]] if ticket in order else []
    return [d for d in using if by_path.get(ticket) is not d] + ahead


def _gpu_reason(ahead: list[dict[str, Any]]) -> str:
    names = ", ".join(f"{d.get('who') or d.get('pid')} ({d.get('lane')})" for d in ahead[:3])
    return f"{len(ahead)} ahead: {names}"


def _wait_gpu(
    ticket: Path,
    home: Path,
    gpu_lock: IO[str],
    config: GuardConfig,
    io: GuardIO,
    signals: _Signals,
    until: float,
) -> str | None:
    """"" once no other GPU job runs in any lane, none waits before ours, and the GPU lock is
    ours; the head's --who when the run goes before a head that waits for the budget and keeps the
    lock (gpu_backfill_head); None on a signal or after ``until``.

    A GPU job in the light lane made a render 2.4 times slower (200 s a step instead of 84 s).
    The entry keeps its lane's turn while it waits here.
    """
    last = ""
    while True:
        if signals.count:
            return None
        ahead = gpu_ahead(ticket, _gpu_tickets(home), _gpu_starts(home))
        head = gpu_backfill_head(home, ticket, config) if ahead else None
        if head is not None:
            ahead = [d for d in ahead if d.get("state") in _RUNS]
        if not ahead:
            try:
                fcntl.flock(gpu_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return ""
            except BlockingIOError:
                if head is not None:
                    return str(head.get("who") or head.get("pid"))
                reason = "the GPU is still held by a command whose run is gone"
        else:
            reason = _gpu_reason(ahead)
        if reason != last:
            io.log(f"queue: waiting for the GPU ({reason})")
            last = reason
        if io.clock() >= until:
            io.log(f"queue: no GPU turn after {config.start_timeout:.0f} s ({reason})")
            return None
        _nap(io, config.poll, signals)
