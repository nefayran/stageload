# stageload guard part: Process listings, footprints and system readings.
# Loaded into guard.py's namespace in order (see guard.py), so every name here is a name of stageload.guard and
# tests may patch it there. Do not import this file.

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .guard import GuardIO, Process, Resident
    from .guard_room import _gb


def list_processes() -> list[Process]:
    out = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True, check=True,
        encoding="utf-8", errors="replace",  # 2026-10-16: ps cuts a long command line inside a UTF-8 character
    ).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2] if len(parts) == 3 else ""))
    return rows


def job_footprint(pid: int) -> int:
    from .queue import tree_footprint

    return tree_footprint(pid)


def top_resident(roots: set[int] | None = None, count: int = 5) -> list[Resident]:
    """The processes that hold the most resident memory, leaving out ``roots`` (by default this
    guard) and every process under them: what the machine runs besides the guarded jobs."""
    roots = {os.getpid()} if roots is None else roots
    out = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,rss=,command="], capture_output=True, text=True, check=True,
        encoding="utf-8", errors="replace",
    ).stdout
    rows, children = [], {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 3 or not all(part.isdigit() for part in parts[:3]):
            continue
        pid, ppid, rss = int(parts[0]), int(parts[1]), int(parts[2]) * 1024
        rows.append((pid, rss, parts[3] if len(parts) == 4 else ""))
        children.setdefault(ppid, []).append(pid)
    skip, todo = set(), list(roots)
    while todo:
        pid = todo.pop()
        if pid not in skip:
            skip.add(pid)
            todo.extend(children.get(pid, []))
    rows = [row for row in rows if row[0] not in skip]
    return sorted(rows, key=lambda row: row[1], reverse=True)[:count]


def list_footprints() -> list[tuple[int, int, int, str]]:
    """(pid, parent pid, footprint, command line) of every process whose footprint can be read."""
    from .meter import process_footprint

    rows = []
    for pid, ppid, command in list_processes():
        try:
            rows.append((pid, ppid, process_footprint(pid), command))
        except OSError:
            continue  # gone, or another user's
    return rows


def _tree(rows: Iterable[tuple[int, int, int, str]], roots: set[int]) -> set[int]:
    children: dict[int, list[int]] = {}
    for pid, ppid, _, _ in rows:
        children.setdefault(ppid, []).append(pid)
    seen, todo = set(), list(roots)
    while todo:
        pid = todo.pop()
        if pid not in seen:
            seen.add(pid)
            todo.extend(children.get(pid, []))
    return seen


def outside_footprint(roots: set[int] | None = None) -> int:
    """The footprint of every process outside ``roots`` (by default this guard) and what they
    started: what the machine runs besides the guarded jobs."""
    rows = list_footprints()
    skip = _tree(rows, {os.getpid()} if roots is None else roots)
    return sum(fp for pid, _, fp, _ in rows if pid not in skip)


def top_footprint(count: int = 5) -> list[Resident]:
    rows = sorted(list_footprints(), key=lambda row: row[2], reverse=True)[:count]
    return [(pid, fp, command) for pid, _, fp, command in rows]


def _process_name(command: str) -> str:
    """The program, and the script it runs when it is an interpreter: «python build_short.py»."""
    words = command.split()
    while words and os.path.basename(words[0]) == "nice":
        words = words[3:] if words[1:2] == ["-n"] else words[1:]
    if not words:
        return "?"
    name = os.path.basename(words[0])
    if re.match(r"(?:python[\d.]*|zsh|bash|sh|node)$", name):
        rest = [w for w in words[1:] if not w.startswith("-") and not w.lstrip("-").isdigit()]
        if rest:
            name += " " + os.path.basename(rest[0])
    return name[:60]


def _top_text(io: GuardIO) -> str:
    if io.top is None:
        return "not known"
    try:
        rows = io.top()
    except Exception as error:  # noqa: BLE001 - the listing only names the grower
        return f"not known ({type(error).__name__}: {error})"
    return "; ".join(f"pid {pid} {_process_name(command)} {_gb(fp)}"
                     for pid, fp, command in rows) or "none"


def system_io() -> GuardIO:
    from .meter import compressor_used, memorystatus_level, swap_used, wired_used

    mac = sys.platform == "darwin"
    return GuardIO(level=memorystatus_level, swap_used=swap_used, processes=list_processes,
                   footprint=job_footprint, neighbours=top_resident,
                   compressor=compressor_used if mac else None, wired=wired_used if mac else None,
                   outside=outside_footprint if mac else None, top=top_footprint if mac else None)


