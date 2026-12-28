# stageload queue part: Queued specs, matching, cancel, requeue and the park loop.
# Loaded into queue.py's own namespace in order (see queue.py), so every name here is a name of stageload.queue and
# tests may patch it there. Do not import this file.

from __future__ import annotations

import fnmatch
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .guard import GuardConfig, _group_alive, _signal_group

if TYPE_CHECKING:
    from .queue import (
        _RUNS,
        DEFAULT_LANE,
        _alive,
        _holds_lane,
        _last_starts,
        _live_tickets,
        _utc,
        _write_json,
        fair_order,
        owner_of,
    )
    from .queue_lanes import lane_slots
    from .queue_peaks import _timestamp
    from .queue_run import _record_of, _write_history, run_queued
    from .queue_shares import _active_hold, _owner, lane_ahead


QUEUED_KEEP = 2 * 86400  # a waiting run older than this is not sent again by `requeue`


def _write_queued(home: Path, entry: dict[str, Any]) -> None:
    """One line per waiting run in queued.jsonl, written when it joins the queue. 2026-11-04 a
    restart of the Mac ended about 85 waiting runs at once and most of them died before they
    could write their history line, so `requeue` found nothing; this line lets it find them."""
    record = {k: v for k, v in _record_of(entry).items() if k != "end"}
    record["queued"] = _utc()
    path = home / "queued.jsonl"
    try:
        if path.stat().st_size > 4_000_000:  # keep the file small: the last half is plenty
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("".join(x + "\n" for x in lines[len(lines) // 2:]), encoding="utf-8")
    except OSError:
        pass
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(record) + "\n")


def write_spec(
    cmd: Sequence[str],
    config: GuardConfig,
    *,
    home: Path,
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
) -> Path:
    """The run written to a file, for a process that reads it instead of its command line."""
    jobs = home / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    spec = jobs / f"{time.time_ns():020d}-{os.getpid()}.json"
    data = {"cmd": list(cmd), "config": asdict(config), "home": str(home), "lane": lane,
            "who": who, "owner": owner, "deadline": deadline, "gpu": gpu, "mem_peak": mem_peak,
            "what": what, "cwd": cwd,
            "run_args": list(run_args) if run_args is not None else None,
            "trace": str(trace) if trace is not None else None, "since": since}
    _write_json(spec, data)
    return spec


def run_spec(path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    path.unlink(missing_ok=True)
    fields = data["config"]
    fields["busy"] = tuple(fields.get("busy", ()))
    trace = Path(data["trace"]) if data.get("trace") else None
    return run_queued(data["cmd"], GuardConfig(**fields), home=Path(data["home"]),
                      lane=data["lane"], who=data["who"], trace=trace, owner=data.get("owner"),
                      deadline=data.get("deadline"), gpu=bool(data.get("gpu")),
                      mem_peak=data.get("mem_peak"), what=data.get("what") or "",
                      cwd=data.get("cwd"), run_args=data.get("run_args"),
                      since=data.get("since"))


# --- cancel and requeue ---------------------------------------------------------------------
# A signal aimed at queue processes can end unrelated jobs too. `cancel` targets named tickets;
# `requeue` sends again the runs a signal ended.

KILLED_EXITS = (143, 137, 130, -15)  # SIGTERM, SIGKILL, SIGINT as 128+n, and SIGTERM as Popen
# gives it


def _all_tickets(home: Path) -> list[tuple[Path, dict[str, Any]]]:
    root = home / "queue"
    if not root.exists():
        return []
    found = []
    for lane_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        found += _live_tickets(lane_dir)
    return found


def matching_tickets(home: Path, who: str | None = None, owner: str | None = None,
                     lane: str | None = None) -> list[dict[str, Any]]:
    """The live tickets that ``who`` (a glob on the ticket's who) or ``owner`` (exact, as
    owner_of() gives it) names, in ``lane`` if given; one row per run, so a run waiting in
    several lanes is ended once."""
    rows: dict[int, dict[str, Any]] = {}
    for path, data in _all_tickets(home):
        if lane is not None and path.parent.name != lane:
            continue
        name = str(data.get("who") or "")
        if who is not None and not fnmatch.fnmatchcase(name, who):
            continue
        if owner is not None and _owner(data) != owner:
            continue
        pid = int(data.get("pid") or path.stem.split("-")[1])
        row = rows.get(pid)
        if row is None:
            rows[pid] = {**data, "pid": pid, "lane": path.parent.name,
                         "state": data.get("state", "waiting"), "owner": _owner(data)}
        else:
            row["lane"] += f",{path.parent.name}"
            if _holds_lane(data):
                row["state"] = data.get("state")
    return list(rows.values())


def _ended(pid: int) -> bool:
    """Gone, or a zombie that only waits for its parent to reap it."""
    if not _alive(pid):
        return True
    try:
        stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True,
                              text=True, check=False).stdout.strip()
    except OSError:
        return False
    return not stat or stat.startswith("Z")


def stop_pgid(pgid: int, grace: float) -> None:
    """The group of a running command stopped as the guard stops it (guard._stop_group): SIGTERM
    to the group, SIGCONT for a paused one, then SIGKILL to what is left after ``grace`` s."""
    try:
        if _signal_group(pgid, signal.SIGTERM):
            _signal_group(pgid, signal.SIGCONT)
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline and _group_alive(pgid):
                time.sleep(0.05)
            _signal_group(pgid, signal.SIGKILL)
    except Exception:  # noqa: BLE001 - a group we cannot signal is not ours to stop
        pass


def asker() -> dict[str, str]:
    """Who asked for a cancel: the login, and $STAGELOAD_WHO when set."""
    try:
        login = os.getlogin()
    except OSError:
        import getpass
        login = getpass.getuser()
    out = {"asker": login}
    if os.environ.get("STAGELOAD_WHO"):
        out["asker_who"] = os.environ["STAGELOAD_WHO"]
    return out


def cancel(home: Path, rows: list[dict[str, Any]], grace: float = 5.0,
           log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """End each run of ``rows`` (from matching_tickets). A waiting run gets SIGTERM: its _Signals
    turn that into an exit before its command starts. A running one gets SIGTERM too (its guard
    stops its group and writes its history line), and its group is stopped here as well, in case
    the run cannot. One line per run goes to cancelled.jsonl."""
    try:
        own_group = os.getpgid(0)
    except OSError:
        own_group = -1
    who_asked = asker()
    ended = []
    for row in rows:
        pid, pgid = int(row["pid"]), row.get("pgid")
        if pgid and int(pgid) == own_group:
            log(f"skip   {row['lane']:6} {row.get('who') or '-':20} pid {pid}: "
                f"this cancel runs inside that command")
            continue
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
        except PermissionError as error:
            log(f"skip   {row['lane']:6} {row.get('who') or '-':20} pid {pid}: {error}")
            continue
        if row["state"] in _RUNS and pgid:
            stop_pgid(int(pgid), grace)
        deadline = time.monotonic() + grace + 2.0
        while time.monotonic() < deadline and not _ended(pid):
            time.sleep(0.05)
        line = {"utc": _utc(), "who": row.get("who") or "", "owner": row["owner"],
                "lane": row["lane"], "state": row["state"], "pid": pid,
                "what": row.get("what") or "", **who_asked}
        with (home / "cancelled.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")
        log(f"ended  {row['lane']:6} {row['state']:8} {row.get('who') or '-':20} pid {pid:<7} "
            f"{'' if _ended(pid) else '(still ending) '}{str(row.get('cmd') or '')[:60]}")
        ended.append(line)
    return ended


def _since(text: str) -> float:
    value = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.timestamp()


def requeue_plan(home: Path, since: float, owner: str | None = None
                 ) -> list[tuple[dict[str, Any], str]]:
    """The history records to send again, each with "" or why it cannot be: the latest of each
    who that a signal ended (exit 143, 137, 130 or -15) after ``since``, whose who has no live
    ticket now and no successful run after it, and that `stageload cancel` did not end."""
    try:
        lines = (home / "history.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    cancelled = set()
    try:
        for line in (home / "cancelled.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                c = json.loads(line)
                cancelled.add((c.get("who"), c.get("pid")))
            except (ValueError, AttributeError):
                continue
    except OSError:
        pass
    live = {str(d.get("who") or "") for _, d in _all_tickets(home)}
    done: dict[str, float] = {}
    killed: dict[str, tuple[float, dict[str, Any]]] = {}
    for line in lines:
        try:
            record = json.loads(line)
            end = _timestamp(record.get("end"))
            code = int(record.get("exit"))
        except (ValueError, TypeError, AttributeError):
            continue
        key = str(record.get("who") or "") or str(record.get("cmd") or "")
        if code == 0:
            done[key] = max(done.get(key, 0.0), end)
        elif code in KILLED_EXITS and end > since and end >= killed.get(key, (0.0, {}))[0]:
            killed[key] = (end, record)
    # runs that joined the queue and never wrote a history line: killed too fast to write one
    ended = set()
    for line in lines:
        try:
            r = json.loads(line)
            ended.add((str(r.get("who") or ""), r.get("pid")))
        except (ValueError, AttributeError):
            continue
    try:
        queued_lines = (home / "queued.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        queued_lines = []
    for line in queued_lines:
        try:
            record = json.loads(line)
            at = _timestamp(record.get("queued"))
        except (ValueError, TypeError, AttributeError):
            continue
        key = str(record.get("who") or "") or str(record.get("cmd") or "")
        if at < since - QUEUED_KEEP or (str(record.get("who") or ""), record.get("pid")) in ended:
            continue
        if at >= killed.get(key, (0.0, {}))[0]:
            killed[key] = (at, {**record, "end": record.get("queued"), "exit": "lost"})
    plan = []
    for key, (end, record) in sorted(killed.items(), key=lambda kv: kv[1][0]):
        who = str(record.get("who") or "")
        if owner is not None and (record.get("owner") or owner_of(who)) != owner:
            continue
        if who and who in live:
            continue
        if done.get(key, 0.0) > end or (who, record.get("pid")) in cancelled:
            continue
        if record.get("run_args") is None or not record.get("argv"):
            plan.append((record, "no run_args (older than this version)"))
        elif not record.get("cwd") or not Path(record["cwd"]).is_dir():
            plan.append((record, f"its cwd {record.get('cwd')!r} is gone"))
        else:
            plan.append((record, ""))
    return plan


# set explicitly in run_args by `stageload run`: the requeuer's own values must not leak in
_RUN_ENV = ("STAGELOAD_WHO", "STAGELOAD_WHAT", "STAGELOAD_OWNER", "STAGELOAD_DEADLINE",
            "STAGELOAD_GPU")


def requeue(home: Path, plan: list[tuple[dict[str, Any], str]], dry: bool = False,
            log: Callable[[str], None] = print) -> list[subprocess.Popen[bytes]]:
    """Start each record of ``plan`` again, detached, in its cwd; its output goes to
    requeued/<who>-<time>.log. ``dry`` only prints."""
    started = []
    env = {k: v for k, v in os.environ.items() if k not in _RUN_ENV}
    env["STAGELOAD_HOME"] = str(home)
    for record, why in plan:
        who = str(record.get("who") or "-")
        head = f"{record.get('lane') or '-':6} exit {record.get('exit')!s:<4} {who:20}"
        if why:
            log(f"cannot requeue: {why}  {head}  {str(record.get('cmd') or '')[:60]}")
            continue
        argv = [sys.executable, "-m", "stageload", "run", *record["run_args"], "--",
                *record["argv"]]
        if dry:
            log(f"would requeue  {head}  in {record['cwd']}: {' '.join(record['argv'])[:80]}")
            continue
        logs = home / "requeued"
        logs.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", who) or "job"
        path = logs / f"{name}-{stamp}.log"
        with path.open("ab") as out:
            proc = subprocess.Popen(argv, cwd=record["cwd"], env=env, start_new_session=True,
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        log(f"requeued       {head}  pid {proc.pid}, log {path}")
        started.append(proc)
    return started


# --- parking --------------------------------------------------------------------------------
# 29.10: about 90 waiting runs each kept a Python process (~25 MB, most of it swapped or
# compressed), and macOS frees such pages only when the process ends. A run far back in its lane
# now replaces itself with a small shell loop under the same pid, so its ticket and its place
# stay; once a minute a short check asks whether it is near the head, and then the loop starts
# the waiter again with the same place (STAGELOAD_TICKET_NS), the deadline its ticket has by then
# (the cleaner may have set one) and the time it was first queued. A signal ends the loop as it
# ended the waiter: a history line with the state «waiting», so `stageload requeue` finds it.

NEAR_EXTRA = 4  # resume when at most slots + NEAR_EXTRA runs are ahead
NEAR_FAR = 3  # the exit code of --near for «not yet»; any other failure counts towards NEAR_FAILS
NEAR_FAILS = 3  # checks that failed in a row before the loop gives up checking and resumes
PARK_MARK = "stageload-park-loop"  # in the park loop's text, so a guard pausing a group can leave the loop out
# 2026-11-19: a parked run used to wake every 60 s and start a Python that read every ticket of its lane; 661 parked
# runs made about 11 such Pythons a second and a load average of 283 (every new process was scanned by security tools).
# Now a parked run sleeps on its own FIFO (queue/<lane>/wake/<ticket>.fifo) with one `cat` and starts nothing; one
# dispatcher (`stageload dispatch`, launchd every 15 s) reads each lane once and writes to the FIFO of a run that
# is near
# the head. The run then asks --near once, as before, and goes back to sleep if it is still far.
_PARK_LOOP = f"""
: {PARK_MARK}
ended() {{ trap - TERM INT HUP; rm -f "$6";
"$0" -m stageload.queue --ended "$2" "$4" "$5" >/dev/null 2>&1; exit "$5"; }}
trap 'ended "$1" "$2" "$3" "$4" 143 "$5"' TERM
trap 'ended "$1" "$2" "$3" "$4" 130 "$5"' INT
trap 'ended "$1" "$2" "$3" "$4" 129 "$5"' HUP
fails=0
while :; do
  [ -p "$5" ] || mkfifo "$5" 2>/dev/null || sleep 60
  cat "$5" >/dev/null 2>&1 & wait $! || true
  "$0" -m stageload.queue --near "$1" "$2"; rc=$?
  [ "$rc" -eq 0 ] && break
  if [ "$rc" -eq {NEAR_FAR} ]; then fails=0; else fails=$((fails + 1)); [ "$fails" -ge {NEAR_FAILS} ] && break; fi
done
trap - TERM INT HUP
rm -f "$5"
STAGELOAD_TICKET_NS="$3" exec "$0" -m stageload.queue "$4"
"""


def wake_path(ticket: Path) -> Path:
    """the FIFO a parked run sleeps on"""
    return ticket.parent / "wake" / f"{ticket.stem}.fifo"


def wake(ticket: Path) -> bool:
    """write to a parked run's FIFO so it checks its place now; False when nobody sleeps on it"""
    fifo = wake_path(ticket)
    try:
        fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
    except OSError:     # no FIFO, or no reader on it
        return False
    try:
        os.write(fd, b"1")
    except OSError:
        pass
    finally:
        os.close(fd)
    return True


def near_in(lane_dir: Path, ticket: Path, live: list[tuple[Path, dict[str, Any]]],
            starts: dict[str, int], hold: dict[str, Any] | None) -> bool:
    if ticket not in dict(live):
        return True
    ahead, _ = lane_ahead(ticket, live, starts, hold, lane_slots(lane_dir.name))
    return len(ahead) <= lane_slots(lane_dir.name) + NEAR_EXTRA


def dispatch(home: Path) -> list[str]:
    """one pass: every lane read once; the parked runs near their lane's head are woken. Returns who was woken."""
    woken = []
    root = home / "queue"
    for lane_dir in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        live = _live_tickets(lane_dir)
        # the FIFO is the sleep itself: 23.11 the head ticket slept on it with no «parked» in its file, was never woken,
        # and the ram lane stood idle with 420 clips behind it
        parked = [p for p, d in live if d.get("state") != "running" and (d.get("parked") or wake_path(p).exists())]
        if not parked:
            continue
        starts, hold = _last_starts(lane_dir), _active_hold(lane_dir)
        # the lane's order once; only the parked runs in its first places get the exact check (the exact check of
        # every parked run was quadratic: 16 s of CPU a pass with 645 parked clips)
        order = fair_order(live, starts)
        head = set(order[: 3 * (lane_slots(lane_dir.name) + NEAR_EXTRA) + 10])
        for p in parked:
            if p in head and near_in(lane_dir, p, live, starts, hold) and wake(p):
                woken.append(f"{lane_dir.name}:{dict(live)[p].get('who')}")
    return woken


def near_head(lane_dir: Path, ticket: Path) -> bool:
    return near_in(lane_dir, ticket, _live_tickets(lane_dir), _last_starts(lane_dir), _active_hold(lane_dir))


def _park(lane_dir: Path, ticket: Path, cmd: Sequence[str], config: GuardConfig, *,
          home: Path, lane: str, who: str, trace: Path | None, owner: str | None,
          deadline: str | None, gpu: bool, mem_peak: int | None, what: str, cwd: str | None,
          run_args: Sequence[str] | None) -> None:
    try:
        entry = json.loads(ticket.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        entry = {}
    deadline = entry.get("deadline") or deadline
    since = entry.get("since")
    spec = write_spec(cmd, config, home=home, lane=lane, who=who, trace=trace, owner=owner,
                      deadline=deadline, gpu=gpu, mem_peak=mem_peak, what=what, cwd=cwd,
                      run_args=run_args, since=since)
    if entry:
        entry["parked"] = _utc()
        try:
            _write_json(ticket, entry)
        except OSError:
            pass
    ns = ticket.name.split("-", 1)[0]
    py = sys.executable
    sys.stdout.flush()
    sys.stderr.flush()
    fifo = wake_path(ticket)
    fifo.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkfifo(fifo)
    except FileExistsError:
        pass
    os.execv("/bin/sh", ["/bin/sh", "-c", _PARK_LOOP, py, str(lane_dir), str(ticket),
                         f"{int(ns)}:{who}", str(spec), str(fifo)])


def parked_ended(ticket: Path, spec: Path, code: int) -> None:
    """A parked loop got a signal: the history line the waiter would have written (state
    «waiting», exit 128 + the signal), and its spec and ticket are removed."""
    def read(path: Path) -> dict[str, Any]:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    kept, noted = read(ticket), read(spec)
    if kept or noted:
        who = str(kept.get("who") or noted.get("who") or "")
        # the ticket has every field of a history line; the spec stands in when it is gone
        entry = {"lane": ticket.parent.name, "who": who, "what": noted.get("what") or "",
                 "cmd": " ".join(noted.get("cmd") or [])[:300], "argv": noted.get("cmd"),
                 "cwd": noted.get("cwd"), "run_args": noted.get("run_args"),
                 "owner": owner_of(who, noted.get("owner")), "since": noted.get("since"), **kept}
        since = _timestamp(entry.get("since")) if entry.get("since") else 0.0
        waited = max(0.0, time.time() - since) if since else 0.0
        _write_history(ticket.parent.parent.parent, {
            **_record_of(entry), "exit": code, "state": "waiting", "waited_s": round(waited, 1),
            "run_s": 0.0, "peak_footprint": None, "paused_s": 0.0, "trace": None})
    spec.unlink(missing_ok=True)
    ticket.unlink(missing_ok=True)
