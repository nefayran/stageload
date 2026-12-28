# stageload guard part: Process groups, stopping and running guarded commands.
# Loaded into guard.py's namespace in order (see guard.py), so every name here is a name of stageload.guard and
# tests may patch it there. Do not import this file.

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .guard import EXIT_CANNOT_START, EXIT_NO_ROOM, GuardConfig, GuardIO, _stderr
    from .guard_footprint import system_io
    from .guard_room import _SLICE, _gb, _Signals, wait_for_room
    from .guard_watch import _watch


def group_members(pgid: int) -> list[int]:
    """The processes of a group that can still take a signal: every member but the zombies."""
    out = subprocess.run(
        ["ps", "-axo", "pid=,pgid=,stat="], capture_output=True, text=True, check=True,
        encoding="utf-8", errors="replace",
    ).stdout
    members = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 3 or not parts[0].isdigit() or parts[2].startswith("Z"):
            continue
        if parts[1] == str(pgid):
            members.append(int(parts[0]))
    return members


def park_loops_in(pgid: int) -> set[int]:
    """The members of a group that are a parked ticket's wait (queue._PARK_LOOP) or its children: the loop shell,
    its ``sleep`` and its ``--near`` check. 31.10.2026: a job whose command runs ``stageload run`` inside it parks
    that inner
    ticket in the job's own process group; a SIGSTOP of the job then froze the parked check for 5 h and the ram lane
    with it (drama-cn-V10j, its check pid 45322 in state T)."""
    from .queue import PARK_MARK
    out = subprocess.run(
        ["ps", "-axww", "-o", "pid=,ppid=,pgid=,command="], capture_output=True, text=True, check=True,
        encoding="utf-8", errors="replace",
    ).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) >= 3 and parts[0].isdigit() and parts[2] == str(pgid):
            rows.append((int(parts[0]), int(parts[1]), parts[3] if len(parts) > 3 else ""))
    loops = {pid for pid, _pp, cmd in rows if PARK_MARK in cmd}
    return loops | {pid for pid, ppid, _cmd in rows if ppid in loops}


def _pause_group(pgid: int) -> bool:
    """SIGSTOP to every member of the group except parked tickets' waits (park_loops_in); False once the group is
    gone. Without parked waits in the group this is the plain group signal."""
    try:
        skip = park_loops_in(pgid)
    except (OSError, subprocess.SubprocessError):
        skip = set()
    if not skip:
        return _signal_group(pgid, signal.SIGSTOP)
    try:
        pids = group_members(pgid)
    except (OSError, subprocess.SubprocessError):
        return True
    for pid in pids:
        if pid in skip:
            continue
        try:
            os.kill(pid, signal.SIGSTOP)
        except OSError:
            pass
    return bool(pids)


def _signal_group(
    pgid: int, signum: int, members: Callable[[int], list[int]] = group_members
) -> bool:
    """``signum`` to every process of the group; False once the group is gone.

    On macOS ``killpg`` fails with EPERM, not ESRCH, while the group still exists but none of its
    members can take a signal: each has exited and is not reaped yet, still freeing its memory or
    already a zombie. A render that held 28 GB, much of it in swap, takes longer than the grace to
    free it, and on 2026-10-21 that EPERM ended two guards with a traceback. Each
    live member is then signalled on its own, and a member that refuses is skipped.
    """
    try:
        os.killpg(pgid, signum)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    try:
        pids = members(pgid)
    except (OSError, subprocess.SubprocessError):
        return True
    for pid in pids:
        try:
            os.kill(pid, signum)
        except OSError:
            pass  # gone meanwhile, or not ours to signal
    return bool(pids) if signum == 0 else True


def _group_alive(pgid: int, members: Callable[[int], list[int]] = group_members) -> bool:
    return _signal_group(pgid, 0, members)


def _stop_group(
    proc: subprocess.Popen[bytes],
    grace: float,
    signals: _Signals | None = None,
    members: Callable[[int], list[int]] = group_members,
) -> None:
    """SIGTERM to the command's group, then SIGKILL to whatever is left of it once ``grace``
    seconds have passed, or at once if the guard gets another signal meanwhile.

    The grace is for the whole group: a shell that exits at once does not cut short the cleanup
    of the job it started. It never raises: a guard that dies here leaves its job unreaped and
    its run without a result. The leader is always reaped.
    """
    pgid = proc.pid
    seen = signals.count if signals is not None else 0
    try:
        if _signal_group(pgid, signal.SIGTERM, members):
            # a paused group takes SIGTERM only once it runs again; to a running one this is a no-op
            _signal_group(pgid, signal.SIGCONT, members)
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                proc.poll()  # reap the leader, or it stays in the group as a zombie
                if not _group_alive(pgid, members):
                    break
                if signals is not None and signals.count > seen:
                    break
                time.sleep(0.05)
            _signal_group(pgid, signal.SIGKILL, members)
    except Exception as error:  # noqa: BLE001 - whatever failed, the leader still has to go
        _stderr(f"guard: stopping group {pgid}: {type(error).__name__}: {error}")
        try:
            proc.kill()
        except OSError:
            pass
    proc.wait()


def _wait(proc: subprocess.Popen[bytes], seconds: float, signals: _Signals) -> int | None:
    """The command's exit code if it ends within ``seconds``; None if it is still running or a
    signal arrived."""
    deadline = time.monotonic() + seconds
    while True:
        remaining = deadline - time.monotonic()
        try:
            return proc.wait(timeout=max(0.0, min(_SLICE, remaining)))
        except subprocess.TimeoutExpired:
            if signals.count or remaining <= _SLICE:
                return None


def _exit_code(code: int) -> int:
    """A command ended by a signal reports -N; a shell reports 128+N."""
    return 128 - code if code < 0 else code


def _signal_name(signum: int) -> str:
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"signal {signum}"


def run_guarded(cmd: Sequence[str], config: GuardConfig, io: GuardIO | None = None) -> int:
    io = io or system_io()
    with _Signals() as signals:
        room = wait_for_room(config, io, signals)
        if signals.first is not None:
            io.log(f"guard: got {_signal_name(signals.first)} before starting the command")
            return 128 + signals.first
        if not room:
            return EXIT_NO_ROOM
        swap_at_start = io.swap_used()
        limit = swap_at_start + config.swap_budget
        if config.swap_limit is not None:
            limit = min(limit, config.swap_limit)
        io.log(
            f"guard: start, swap {_gb(swap_at_start)}, stop above {_gb(limit)} "
            f"or under {config.kill_free}% available twice"
        )
        try:
            proc = subprocess.Popen(list(cmd), start_new_session=True)
        except OSError as error:
            io.log(f"guard: cannot start {cmd[0]!r}: {error.strerror or error}")
            return EXIT_CANNOT_START
        try:
            return _watch(proc, config, io, signals, limit, swap_at_start)
        except BaseException:
            # the command cannot be watched any more, so it does not keep running unwatched
            _stop_group(proc, config.grace, signals)
            raise


