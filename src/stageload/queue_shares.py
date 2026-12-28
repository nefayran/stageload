# stageload queue part: Owner shares, the turn order inside a deadline, queue listing, holds and what is ahead of a run.
# Loaded into queue.py's own namespace in order (see queue.py), so every name here is a name of stageload.queue and
# tests may patch it there. Do not import this file.

from __future__ import annotations

import fnmatch
import json
import os
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import order as order_rules
from .guard import EXIT_KILLED, EXIT_NO_ROOM, Process, list_processes
from .meter import process_footprint

if TYPE_CHECKING:
    from .queue import (
        _RUNS,
        _WRAPPER,
        HOLD_S,
        QUICK_FAIL_HOLD_S,
        QUICK_FAIL_S,
        _history_tail,
        _holds_lane,
        _last_starts,
        _live_tickets,
        _write_json,
        _yields_turn,
        default_home,
        fair_order,
        owner_of,
    )
    from .queue_lanes import _tiny, gpu_place, lent_place


# --- owner shares ---
# ~/.stageload/shares (STAGELOAD_SHARES overrides it): group:glob|glob=share on the owner name;
# other=N takes every owner no glob matches. Within one deadline the next turn goes to the group
# with the least run time over the last 24 h (history.jsonl plus the running jobs) per unit of
# share;
# inside a group the owners keep their usual turns. Deadlines stay
# first. Without shares the queue is as before.
SHARE_WINDOW_S = 24 * 3600
SHARE_GUESS_S = 900.0     # a job's expected run time when its owner has no history in the window


def load_shares(home: Path | None) -> list[tuple[str, list[str], float]]:
    text = os.environ.get("STAGELOAD_SHARES")
    if text is None and home is not None:
        try:
            text = (home / "shares").read_text(encoding="utf-8")
        except OSError:
            text = ""
    out: list[tuple[str, list[str], float]] = []
    for part in re.split(r"[,\n]", text or ""):
        part = part.strip()
        if not part or part.startswith("#") or "=" not in part:
            continue
        name, _, value = part.rpartition("=")
        group, _, globs = name.partition(":")
        try:
            share = float(value)
        except ValueError:
            continue
        if share > 0:
            out.append(
                (
                    group.strip(),
                    [g.strip() for g in (globs or group).split("|") if g.strip()],
                    share,
                )
            )
    return out


def share_group(owner: str, shares: list[tuple[str, list[str], float]]) -> tuple[str, float]:
    """The share group of an owner and its share; an owner no glob matches goes to «other»,
    else it is its own group with the smallest share named."""
    for group, globs, share in shares:
        if group != "other" and any(fnmatch.fnmatchcase(owner, g) for g in globs):
            return group, share
    for group, _globs, share in shares:
        if group == "other":
            return "other", share
    return owner, min(s for _, _, s in shares)


def share_report(home: Path, lane: str = "ram") -> list[dict[str, Any]]:
    """Each share group's share and its use of the lane over the last 24 h, for
    `stageload queue --shares`."""
    shares = load_shares(home)
    if not shares:
        return []
    lane_dir = home / "queue" / lane
    tickets = _live_tickets(lane_dir) if lane_dir.exists() else []
    used = _share_use(tickets or [(lane_dir / "none", {})], shares)
    total_share = sum(s for _, _, s in shares)
    total_used = sum(v for k, v in used.items() if k != "_typical") or 1.0
    floors = dict(order_rules.floors())
    return [
        {
            "group": g,
            "share": round(100 * s / total_share, 1),
            "used_h": round(used.get(g, 0.0) / 3600, 2),
            "used": round(100 * used.get(g, 0.0) / total_used, 1),
            "floor": round(100 * floors[g], 1) if g in floors else None,
        }
        for g, _, s in shares
    ]


def _home_of(tickets: list[tuple[Path, dict[str, Any]]]) -> Path | None:
    return tickets[0][0].parent.parent.parent if tickets else None


def _share_use(
    tickets: list[tuple[Path, dict[str, Any]]],
    shares: list[tuple[str, list[str], float]],
    now: float | None = None,
) -> dict[str, float]:
    """Seconds each share group ran in the tickets' lanes over the last 24 h: finished runs from
    history.jsonl (the part inside the window) and the running jobs so far. «_typical» maps an
    owner to its median run time, for the guesses."""
    now = time.time() if now is None else now
    lanes = {p.parent.name for p, _ in tickets}
    used: dict[str, float] = {}
    runs: dict[str, list[float]] = {}
    groups: dict[str, tuple[str, float]] = {}

    def group_for(owner: str) -> tuple[str, float]:
        if owner not in groups:
            groups[owner] = share_group(owner, shares)
        return groups[owner]

    home = _home_of(tickets)
    records = _history_tail(home / "history.jsonl", 5000) if home else []
    for r in records:
        if r is None:
            continue
        try:
            if r.get("lane") not in lanes or r.get("state") == "waiting":
                continue
            end = datetime.fromisoformat(r["end"]).timestamp()
            run = float(r.get("run_s") or 0)
        except (ValueError, KeyError, TypeError):
            continue
        owner = owner_of(r.get("who", ""))
        runs.setdefault(owner, []).append(run)
        part = min(end, now) - max(end - run, now - SHARE_WINDOW_S)
        if part > 0:
            g, _ = group_for(owner)
            used[g] = used.get(g, 0.0) + part
    for _, d in tickets:
        if d.get("state") != "running" or not d.get("started"):
            continue
        try:
            started = datetime.fromisoformat(d["started"]).timestamp()
        except (TypeError, ValueError):
            continue
        g, _ = group_for(_owner(d))
        used[g] = used.get(g, 0.0) + max(0.0, now - max(started, now - SHARE_WINDOW_S))
    used["_typical"] = {o: sorted(v)[len(v) // 2] for o, v in runs.items()}  # type: ignore[assignment]
    return used


def _turns(
    tickets: list[tuple[Path, dict[str, Any]]],
    clock: dict[str, int],
    shares: list[tuple[str, list[str], float]] | None = None,
    used: dict[str, Any] | None = None,
) -> list[Path]:
    """fair_order within one deadline; `clock` carries each owner's last turn on to the next
    deadline. With shares, the group furthest below its share goes next, and its pick adds the
    owner's typical run time to the group's use."""
    queues: dict[str, list[Path]] = {}
    for path, data in tickets:
        owner = data.get("owner") or owner_of(data.get("who", ""))
        if _holds_lane(data):
            # the running job is its owner's last start, even before the history has it
            try:
                when = data.get("started") or data["turn"]  # "turn": holding it for the GPU
                started = int(datetime.fromisoformat(when).timestamp() * 1e9)
            except (KeyError, TypeError, ValueError):
                started = time.time_ns()
            clock[owner] = max(clock.get(owner, 0), started)
            continue
        queues.setdefault(owner, []).append(path)
    tick = max(clock.values(), default=0)
    order: list[Path] = []
    while queues:
        if shares:
            typical = (used or {}).get("_typical", {})
            def need(o: str) -> tuple[float, int, str]:
                g, share = share_group(o, shares)
                return ((used or {}).get(g, 0.0) / share, clock.get(o, 0), queues[o][0].name)
            owner = min(queues, key=need)
            g, _ = share_group(owner, shares)
            if used is not None:
                used[g] = used.get(g, 0.0) + float(typical.get(owner, SHARE_GUESS_S))
        else:
            owner = min(queues, key=lambda o: (clock.get(o, 0), queues[o][0].name))
        order.append(queues[owner].pop(0))
        if not queues[owner]:
            del queues[owner]
        tick += 1
        clock[owner] = tick
    return order


def load_busy(home: Path) -> tuple[str, ...]:
    """Patterns from ``busy.txt``, one per line: every run checks the same list, so a heavy
    engine added there holds the starts of all sessions at once."""
    path = home / "busy.txt"
    if not path.exists():
        return ()
    patterns = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            re.compile(line)
        except re.error:
            continue
        patterns.append(line)
    return tuple(patterns)


def tree_footprint(root: int, processes: Callable[[], list[Process]] = list_processes) -> int:
    """Footprint of ``root`` and every process under it: a shell script's own footprint says
    nothing about the engine it started."""
    children: dict[int, list[int]] = {}
    for pid, ppid, _ in processes():
        children.setdefault(ppid, []).append(pid)
    total, todo, seen = 0, [root], set()
    while todo:
        pid = todo.pop()
        if pid in seen:
            continue
        seen.add(pid)
        todo.extend(children.get(pid, []))
        try:
            total += process_footprint(pid)
        except OSError:
            pass  # it ended between the listing and the read
    return total


def _without_wrappers(
    processes: Callable[[], list[Process]], home: Path
) -> Callable[[], list[Process]]:
    """The process list without the runs and guards that are waiting: each one's command line
    names the engine it will start, so the head of the queue would wait for the runs behind it
    and none would ever start. What a waiting entry started still counts; what a running entry
    started does not (the budget counts it at its predicted peak, and as busy it would keep a
    second ram run from ever starting beside the first)."""

    def listing() -> list[Process]:
        root = home / "queue"
        wrappers, runs = set(), set()
        if root.exists():
            for lane_dir in root.iterdir():
                if lane_dir.is_dir():
                    for _, d in _live_tickets(lane_dir):
                        wrappers.add(int(d["pid"]))
                        if d.get("state") in _RUNS:
                            runs.add(int(d["pid"]))
        rows = processes()
        children: dict[int, list[int]] = {}
        for pid, ppid, _ in rows:
            children.setdefault(ppid, []).append(pid)
        todo = list(runs)
        while todo:
            pid = todo.pop()
            for child in children.get(pid, []):
                if child not in wrappers:
                    wrappers.add(child)
                    todo.append(child)
        return [p for p in rows if p[0] not in wrappers and not _WRAPPER.search(p[2])]

    return listing


def list_queue(home: Path | None = None, lane: str | None = None) -> list[dict[str, Any]]:
    home = Path(home) if home is not None else default_home()
    root = home / "queue"
    if not root.exists():
        return []
    lanes = [root / lane] if lane else sorted(p for p in root.iterdir() if p.is_dir())
    rows = []
    for lane_dir in lanes:
        if not lane_dir.exists():
            continue
        live = _live_tickets(lane_dir)
        by_path = dict(live)
        running = [(p, d) for p, d in live if _holds_lane(d)]
        ordered = running + [(p, by_path[p]) for p in fair_order(live, _last_starts(lane_dir))]
        for position, (_, data) in enumerate(ordered):
            rows.append(
                {
                    "lane": lane_dir.name,
                    "position": position,
                    "state": data.get("state", "waiting"),
                    "who": data.get("who", ""),
                    "what": data.get("what") or "",
                    "owner": data.get("owner") or owner_of(data.get("who", "")),
                    "pid": data.get("pid"),
                    "gpu": bool(data.get("gpu")),
                    "since": data.get("started") or data.get("turn") or data.get("since"),
                    "paused_since": data.get("paused_since"),
                    "mem_peak": data.get("mem_peak"),
                    "mem_wait": data.get("mem_wait"),
                    "cmd": data.get("cmd", ""),
                }
            )
    return rows


def default_trace(home: Path, who: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", who) or "job"
    return home / "traces" / f"{stamp}-{name}-{os.getpid()}.jsonl"


def _active_hold(lane_dir: Path) -> dict[str, Any] | None:
    try:
        hold = json.loads((lane_dir / "hold.json").read_text(encoding="utf-8"))
        return hold if float(hold["until"]) > time.time() else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _hold_lane(lane_dir: Path, owner: str, who: str, seconds: float) -> None:
    """One hold per finished run: the next one replaces it, and the first command its owner sends
    after the end uses it up."""
    _write_json(lane_dir / "hold.json", {"owner": owner, "who": who, "ended_ns": time.time_ns(),
                                         "until": time.time() + seconds})


def _hold_seconds(quick_failure: bool) -> float:
    """$STAGELOAD_HOLD_S overrides the hold after a run (0: no hold), for tests and lanes of
    unrelated one-off jobs."""
    try:
        return float(os.environ["STAGELOAD_HOLD_S"])
    except (KeyError, ValueError):
        return QUICK_FAIL_HOLD_S if quick_failure else HOLD_S


def _quick_failure(code: int, seconds: float) -> bool:
    """A run that failed at once, most likely on its own arguments, and not one stopped by the
    guard or by a signal."""
    stopped = code in (EXIT_KILLED, EXIT_NO_ROOM) or code >= 128
    return code != 0 and not stopped and seconds < QUICK_FAIL_S


def _owner(data: dict[str, Any]) -> str:
    return data.get("owner") or owner_of(data.get("who", ""))


def held_for(ticket: Path, data: dict[str, Any], hold: dict[str, Any] | None) -> bool:
    """True when the hold is this entry's to use: its owner's, and sent after the run that set it
    ended. Entries the owner queued before (a batch) take their turns as usual, or one owner's
    batch would keep the lane from everyone."""
    if hold is None or _owner(data) != hold["owner"]:
        return False
    try:
        return int(ticket.name.split("-", 1)[0]) > int(hold["ended_ns"])
    except (KeyError, TypeError, ValueError):
        return False


def lane_ahead(
    ticket: Path,
    live: list[tuple[Path, dict[str, Any]]],
    last: dict[str, int],
    hold: dict[str, Any] | None,
    slots: int = 1,
) -> tuple[list[dict[str, Any]], str]:
    """The entries that go before ``ticket`` in its lane, and why it waits ("" when it does not).

    ``slots`` runs of the lane may hold it at once: an entry at the head of the waiting order
    goes while fewer than that hold the lane.

    A local GPU entry may instead take the GPU place beside full slots held by non-GPU entries.

    When a run ends, its owner keeps the lane's next turn for a short while (``hold``): the next
    step of a pipeline, or the command fixed after a failure, goes before the entries of other
    owners instead of losing the lane to a long-running job. An entry with a deadline still goes
    in its deadline's order, hold or not.
    """
    by_path = dict(live)
    order = fair_order(live, last)
    now = time.time()
    mine = by_path.get(ticket, {})
    holders = [d for p, d in live if _holds_lane(d) and p != ticket and not d.get("released")
               and not d.get("express") and not d.get("gpu_place") and not _yields_turn(d, now)]
    if gpu_place(ticket.parent, mine, live) and len(holders) < slots + 1:
        return [], ""
    # a GPU entry at the head of the lane says in its ticket that the GPU is taken: while it does,
    # no waiting GPU entry can start, and an entry without --gpu passes them all
    gpu_taken = any(d.get("blocked_gpu") and _yields_turn(d, now) for _, d in live)

    def passes(data: dict[str, Any]) -> bool:
        """``data`` has its turn but cannot start yet (it says so in its ticket) and does not
        keep ``ticket`` waiting; see _yields_turn. A GPU entry does not pass another held by
        the GPU: they take the GPU in the lane's order."""
        if mine.get("gpu"):
            return _yields_turn(data, now) and not data.get("blocked_gpu")
        return _yields_turn(data, now) or bool(gpu_taken and data.get("gpu"))

    before = [p for p in order[: order.index(ticket)] if not passes(by_path[p])] \
        if ticket in order else []
    ahead = [by_path[p] for p in before]
    if _tiny(ticket.parent, mine, live):
        # a run of seconds on a priority line takes the express place when the slots are held:
        # only an earlier such run goes before it, not the holders or the runs waiting for memory
        names = ", ".join(str(d.get("who") or d.get("pid")) for d in ahead[:3])
        return (ahead, f"{len(ahead)} ahead: {names}") if ahead else ([], "")
    # an entry that gave its slot up while it waits for memory holds nothing; once it has yielded
    # for BLOCKED_YIELD_S it goes before the others again, so a large job is not starved
    # 30.11: a run in the express place has no place in the line, so it does not go before the
    # others however long it waits for memory (two such runs kept a release step placed first
    # waiting 4 h)
    ahead = [d for p, d in live if d.get("released") and p != ticket and not d.get("express")
             and not d.get("gpu_place")
             and not _yields_turn(d, now)] + ahead
    # a run in the express place holds none of the lane's slots
    if hold is not None:
        mine = by_path.get(ticket, {})
        if held_for(ticket, mine, hold):
            # before us only the owner's own earlier ones of this hold, and deadlines
            ahead = [by_path[p] for p in before if held_for(p, by_path[p], hold)
                     or by_path[p].get("deadline")]
        elif not mine.get("deadline"):
            left = float(hold["until"]) - time.time()
            return holders, (f"held {max(0.0, left):.0f} s for {hold.get('owner')}, "
                             f"whose {hold.get('who') or 'run'} just ended")
    if not ahead and len(holders) < slots + (1 if lent_place(ticket.parent, mine, live) else 0):
        return [], ""
    ahead = holders + ahead
    names = ", ".join(str(d.get("who") or d.get("pid")) for d in ahead[:3])
    return ahead, f"{len(ahead)} ahead: {names}"
