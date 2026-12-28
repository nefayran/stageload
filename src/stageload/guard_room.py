# stageload guard part: Gates, no-room reasons and waiting for room.
# Loaded into guard.py's namespace in order (see guard.py), so every name here is a name of stageload.guard and
# tests may patch it there. Do not import this file.

from __future__ import annotations

import math
import os
import re
import signal
import threading
from collections.abc import Callable, Iterable, Sequence
from types import FrameType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .guard import GB, GuardConfig, GuardIO, Process


def read_optional(reader: Callable[[], int] | None) -> int | None:
    """A reading that may be missing: None when there is no reader or it fails."""
    if reader is None:
        return None
    try:
        return int(reader())
    except Exception:  # noqa: BLE001 - an unknown reading is left out of the checks
        return None


def over_gate(
    swap: int, compressor: int | None, level: int, *, swap_max: int, compressor_max: int,
    level_min: int,
) -> list[str]:
    """What is past an absolute threshold, as words; empty when nothing is."""
    reasons = []
    if swap > swap_max:
        reasons.append(f"swap {_gb(swap)} > {_gb(swap_max)}")
    if compressor is not None and compressor > compressor_max:
        reasons.append(f"compressor {_gb(compressor)} > {_gb(compressor_max)}")
    if level < level_min:
        reasons.append(f"memory available {level}% < {level_min}%")
    return reasons


def start_gate(config: GuardConfig, swap: int, compressor: int | None, level: int) -> list[str]:
    return over_gate(swap, compressor, level, swap_max=config.gate_swap,
                     compressor_max=config.gate_compressor, level_min=config.gate_level)


def pause_gate(config: GuardConfig, swap: int, compressor: int | None, level: int) -> list[str]:
    return over_gate(swap, compressor, level, swap_max=config.pause_swap,
                     compressor_max=config.pause_compressor, level_min=config.pause_level)


def gate_text(config: GuardConfig) -> str:
    return (f"swap {_gb(config.gate_swap)}, compressor {_gb(config.gate_compressor)}, "
            f"available {config.gate_level}%")


def ancestors(processes: Iterable[Process], pid: int) -> set[int]:
    """``pid`` and every process above it. Their command lines contain the guard's own
    arguments, so they always match its ``--busy`` patterns."""
    parent = {p: pp for p, pp, _ in processes}
    chain = {pid}
    while pid in parent and parent[pid] not in chain and parent[pid] > 1:
        pid = parent[pid]
        chain.add(pid)
    return chain


def busy_processes(
    regexes: Sequence[re.Pattern[str]], processes: Iterable[Process], exclude: set[int]
) -> list[str]:
    """Command lines that match a pattern, like ``pgrep -f``, leaving out ``exclude``."""
    return [
        command
        for pid, _, command in processes
        if pid not in exclude and any(r.search(command) for r in regexes)
    ]


def _gb(nbytes: int) -> str:
    return f"{nbytes / GB:.1f} GB"


def _no_room_reasons(
    config: GuardConfig,
    io: GuardIO,
    regexes: Sequence[re.Pattern[str]],
    quiet: dict[str, float | None],
    idle: Callable[[], bool] | None = None,
) -> list[str]:
    reasons = []
    level = io.level()
    swap = io.swap_used()
    if level < config.wait_free:
        reasons.append(f"memory available {level}% < {config.wait_free}%")
    # 2026-10-26: the run's own --swap-limit held a long job on stale swap while the Mac was idle,
    # and 67 jobs behind it; on an idle Mac it does not count
    if (config.swap_limit is not None and swap + config.swap_budget > config.swap_limit
            and not (idle is not None and idle())):
        reasons.append(
            f"swap {_gb(swap)} + budget {_gb(config.swap_budget)} > limit {_gb(config.swap_limit)}"
        )
    if regexes:
        processes = io.processes()
        busy = busy_processes(regexes, processes, ancestors(processes, os.getpid()))
        if busy:
            quiet["since"] = None
            reasons.append("busy: " + "; ".join(command[:80] for command in busy[:3]))
        elif config.quiet_for > 0:
            # a chain of jobs leaves short gaps between them: on 2026-10-05 a run started in
            # such a gap, and the next video job took swap past its budget within 20 s
            if quiet["since"] is None:
                quiet["since"] = io.clock()
            quiet_so_far = io.clock() - quiet["since"]
            if quiet_so_far < config.quiet_for:
                reasons.append(f"quiet for {quiet_so_far:.0f} s of {config.quiet_for:.0f} s")
    return reasons


class _Signals:
    """While installed, SIGINT, SIGTERM and SIGHUP are recorded instead of acting at once, so the
    guard can stop its command whatever it was doing when one arrived. A signal the guard was
    started to ignore stays ignored. Handlers can only be installed from the main thread."""

    HANDLED = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

    def __init__(self) -> None:
        self.first: int | None = None
        self.count = 0
        self._previous: dict[int, Any] = {}

    def __enter__(self) -> _Signals:
        if threading.current_thread() is threading.main_thread():
            for signum in self.HANDLED:
                if signal.getsignal(signum) is not signal.SIG_IGN:
                    self._previous[signum] = signal.signal(signum, self._record)
        return self

    def __exit__(self, *exc: object) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)

    def _record(self, signum: int, frame: FrameType | None) -> None:
        if self.first is None:
            self.first = signum
        self.count += 1


_SLICE = 0.2  # seconds: how long the guard can take to notice a signal


def _nap(io: GuardIO, seconds: float, signals: _Signals | None) -> None:
    slices = max(1, math.ceil(seconds / _SLICE))
    for _ in range(slices):
        if signals is not None and signals.count:
            return
        io.sleep(seconds / slices)


def wait_for_room(config: GuardConfig, io: GuardIO, signals: _Signals | None = None,
                  idle: Callable[[], bool] | None = None) -> bool:
    """True once there is room; False after ``start_timeout``, or as soon as a signal arrives."""
    regexes = [re.compile(pattern) for pattern in config.busy]
    deadline = io.clock() + config.start_timeout
    last = ""
    quiet: dict[str, float | None] = {"since": None}
    while True:
        if signals is not None and signals.count:
            return False
        reasons = _no_room_reasons(config, io, regexes, quiet, idle)
        if not reasons:
            return True
        reason = ", ".join(reasons)
        kind = reason.split(" for ")[0] if reason.startswith("quiet") else reason
        if kind != last:
            io.log(f"guard: waiting ({reason})")
            last = kind
        if io.clock() >= deadline:
            io.log(f"guard: no room after {config.start_timeout:.0f} s ({reason})")
            return False
        _nap(io, config.poll, signals)


