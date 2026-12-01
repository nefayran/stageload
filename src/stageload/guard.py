"""Start one heavy command only when there is room, and stop it before it takes the machine down.

Unlike a system-wide OOM killer, the guard needs no root, and the only processes it ever stops
are the command it started and that command's process group. If the guard itself gets SIGINT,
SIGTERM or SIGHUP, it stops the command first, unless it was started to ignore that signal (as
``nohup`` does for SIGHUP). SIGKILL cannot be caught: a command whose guard was killed that way
keeps running.
"""

from __future__ import annotations

import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import FrameType
from typing import Any

EXIT_KILLED = 3
EXIT_NO_ROOM = 4
EXIT_CANNOT_START = 127
GB = 2**30

Process = tuple[int, int, str]  # pid, parent pid, command line
Resident = tuple[int, int, str]  # pid, resident bytes, command line

PAUSE_MAX_S = 600.0
# the kill floor of a --gpu command, which is never paused: its --kill-free is at least this
GPU_KILL_LEVEL = 15
# 2026-10-30: eleven GPU video renders in a week were stopped for swap 7.1-9.6 GB over their start while
# memory available
# never fell under 25 %; a --gpu command is never paused, so swap past its budget stops it only under this
# level or over this much swap machine-wide (a replay of 257 render traces: 0 stops instead of 18)


def env_number(name: str, default: float) -> float:
    """A number from the environment, or ``default`` when it is unset or not a number."""
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_gb(name: str, default: float) -> Callable[[], int]:
    return lambda: int(env_number(name, default) * GB)


GPU_SWAP_LEVEL = env_number("STAGELOAD_GPU_SWAP_LEVEL", 25)
GPU_SWAP_CEILING = _env_gb("STAGELOAD_GPU_SWAP_CEILING_GB", 24)


def _env_level(name: str, default: int) -> Callable[[], int]:
    return lambda: int(env_number(name, default))


def pause_max_default() -> float:
    """$STAGELOAD_PAUSE_MAX_S: how long a command paused for outside swap may stay paused before
    it is stopped as before (default 600; 0 turns pausing off)."""
    try:
        return max(0.0, float(os.environ["STAGELOAD_PAUSE_MAX_S"]))
    except (KeyError, ValueError):
        return PAUSE_MAX_S


@dataclass(frozen=True)
class GuardConfig:
    wait_free: int = 35
    swap_budget: int = 8 * GB
    swap_limit: int | None = None
    kill_free: int = 10
    busy: tuple[str, ...] = ()
    quiet_for: float = 0.0
    start_timeout: float = 1800.0
    poll: float = 5.0
    grace: float = 5.0
    pause_max: float = field(default_factory=pause_max_default)
    # absolute readings, whatever the swap was at the start (2026-10-24: the Mac hung with swap
    # 8.3 GB before a GPU video render even began, the compressor at 15 GB, the level at 40 %).
    # `stageload run` starts nothing over the gate in any lane
    gate_swap: int = field(default_factory=_env_gb("STAGELOAD_GATE_SWAP_GB", 6))
    gate_compressor: int = field(default_factory=_env_gb("STAGELOAD_GATE_COMPRESSOR_GB", 8))
    gate_level: int = field(default_factory=_env_level("STAGELOAD_GATE_LEVEL", 35))
    # 2026-10-27: at this level or over, with the compressor under its gate, swap over
    # the gate is pages macOS never read back (8.4-9.2 GB for hours at 84-88 % available) and holds no start
    gate_stale_swap_level: int = field(default_factory=_env_level("STAGELOAD_GATE_STALE_SWAP_LEVEL", 35))
    # with this much memory available the compressor, like swap, holds pages nobody touches (idle
    # waiters and apps): up to this size it does not hold a start (29.10: 47 % available, 9.5 GB
    # compressed, swap 11.5 GB, and nothing could start)
    gate_stale_compressor: int = field(default_factory=_env_gb("STAGELOAD_GATE_STALE_COMPRESSOR_GB", 24))
    # over these, a running command whose own footprint is flat is paused until the gate clears
    pause_swap: int = field(default_factory=_env_gb("STAGELOAD_PAUSE_SWAP_GB", 9))
    pause_compressor: int = field(default_factory=_env_gb("STAGELOAD_PAUSE_COMPRESSOR_GB", 12))
    pause_level: int = field(default_factory=_env_level("STAGELOAD_PAUSE_LEVEL", 25))
    # what the budget leaves to the OS, the apps and the security agents. 2026-10-24: 23.4 + 7.7 GB
    # of two queue jobs plus a 12 GB reserve fit 48 GB, and the compressor still reached 21.9 GB
    reserve: int = field(default_factory=_env_gb("STAGELOAD_RESERVE_GB", 16))
    # False for a command that runs on another machine (a remote lane): this machine's memory
    # readings never pause or stop it, since pausing it frees nothing here
    watch_memory: bool = True
    # False for a --gpu command: it is never paused (2026-10-24: a paused GPU video render had its Metal buffers
    # unwired, compressed and swapped, 20 GB wired fell to 3 GB and swap reached 12.5 GB, so no
    # resume could come before the kill). It is stopped at once at the kill floor instead
    pausable: bool = True


def _stderr(line: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    print(f"{stamp} {line}", file=sys.stderr, flush=True)


@dataclass(frozen=True)
class Growth:
    """One running guarded job as its trace shows it: how much memory it added to the machine."""

    who: str
    grown: int  # footprint added since the job started: peak of the last minute less first sample
    recent: int  # footprint added over the last minute
    me: bool = False  # the job this guard watches
    rise: int = 0  # the largest rise of its footprint within the last minute, trough to peak
    started: float = 0.0  # when it started (a timestamp; 0: not known)
    paused: bool = False  # its guard has paused it
    gpu: bool = False  # a --gpu job: never paused, so never the one the blame falls on


@dataclass
class GuardIO:
    level: Callable[[], int]
    swap_used: Callable[[], int]
    processes: Callable[[], list[Process]]
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    log: Callable[[str], None] = _stderr
    # the running guarded jobs, this guard's own among them; None: the guard knows of no others
    jobs: Callable[[], list[Growth]] | None = None
    # footprint of a pid and every process under it; None: the guard cannot tell whether swap
    # growth is its command's, and stops it for swap as before
    footprint: Callable[[int], int] | None = None
    # the processes outside the queue that hold the most resident memory, largest first
    neighbours: Callable[[], list[Resident]] | None = None
    # told "paused" or "running" when the guard pauses or resumes its command
    on_state: Callable[[str], None] | None = None
    # bytes the memory compressor occupies, and wired memory; None: not known
    compressor: Callable[[], int] | None = None
    wired: Callable[[], int] | None = None
    # the footprint of every process outside the guarded jobs, summed; None: not known
    outside: Callable[[], int] | None = None
    # the processes with the largest footprint, queue and not, largest first
    top: Callable[[], list[Resident]] | None = None

# The rest of the guard lives in the part files beside this one, in the order of the old file.
PARTS = ("guard_footprint", "guard_room", "guard_run", "guard_watch")
for _part in PARTS:
    _path = Path(__file__).resolve().parent / f"{_part}.py"
    exec(compile(_path.read_text(encoding="utf-8"), str(_path), "exec"), globals())
