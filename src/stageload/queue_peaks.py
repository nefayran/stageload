# stageload queue part: Traces and footprints, peaks, the memory budget, backfill, small and tiny jobs.
# Loaded into queue.py's own namespace in order (see queue.py), so every name here is a name of stageload.queue and
# tests may patch it there. Do not import this file.

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import order as order_rules
from .guard import Growth, GuardConfig, _gb, over_gate, window_rise
from .meter import machine_ram

if TYPE_CHECKING:
    from .queue import (
        _RUNS,
        _STALE_S,
        _TRACE_TAIL,
        BLOCKED_YIELD_S,
        DEFAULT_LANE,
        DEFAULT_PEAK,
        GB,
        HISTORY_FACTOR,
        PEAK_PATTERNS,
        RAM_LANE_PEAK,
        RECENT_S,
        _live_tickets,
        owner_of,
    )
    from .queue_lanes import _gpu_tickets


def trace_growth(path: Path, now: float | None = None) -> tuple[int, int] | None:
    """How much memory a running job added, by its trace: (since its start, over the last minute).

    Both are measured to the job's peak of the last minute, so a job that is being stopped keeps
    its blame while it frees its memory. None when the trace cannot say: unreadable, no samples,
    or no sample for ``_STALE_S`` seconds.
    """
    stats = trace_stats(path, now)
    return None if stats is None else (stats[0], stats[1])


def trace_stats(path: Path, now: float | None = None) -> tuple[int, int, int] | None:
    """``trace_growth`` and the largest rise of the footprint within the last minute, trough to
    peak (``window_rise``): whether the job grew over the window the guards judge."""
    now = time.time() if now is None else now
    try:
        with path.open("rb") as file:
            head = file.read(8192)
            size = file.seek(0, os.SEEK_END)
            offset = max(0, size - _TRACE_TAIL)
            file.seek(offset)
            tail = file.read()
    except OSError:
        return None

    def records(chunk: bytes, cut: bool) -> list[dict[str, Any]]:
        lines = chunk.split(b"\n")[1 if cut else 0 :]
        out = []
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue  # the line cut by the read, or one being written
            if isinstance(record, dict):
                out.append(record)
        return out

    head_records = records(head, False)
    start = next((r for r in head_records if r.get("type") == "start"), None)
    first = next((r for r in head_records if r.get("type") == "sample"), None)
    samples = [r for r in records(tail, offset > 0) if r.get("type") == "sample"]
    if start is None or first is None or not samples:
        return None
    try:
        began = datetime.fromisoformat(start["utc"]).timestamp()
        latest = samples[-1]
        if now - (began + float(latest["t"])) > _STALE_S:
            return None
        window = [r for r in samples if float(r["t"]) >= float(latest["t"]) - RECENT_S]
        values = [int(r["footprint"]) for r in window]
        peak = max(values)
        return (peak - int(first["footprint"]), peak - values[0], window_rise(values))
    except (KeyError, TypeError, ValueError):
        return None


def _ticket_trace(home: Path, data: dict[str, Any], found: dict[int, Path | None]) -> Path | None:
    if data.get("trace"):
        return Path(data["trace"])
    # a run of an older stageload does not name its trace, but its default trace ends with its pid
    pid = int(data.get("pid") or 0)
    if pid not in found:
        names = sorted((home / "traces").glob(f"*-{pid}.jsonl"))
        found[pid] = names[-1] if names else None
    return found[pid]


def _timestamp(value: Any) -> float:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return 0.0


def running_jobs(home: Path, me: Path | None = None) -> Callable[[], list[Growth]]:
    """What a guard reads of the other running jobs: every running entry of every lane whose
    trace can be read, with when it started and whether it is paused. ``me`` is the guard's own
    ticket."""
    found: dict[int, Path | None] = {}

    def jobs() -> list[Growth]:
        out = []
        remote = remote_lanes()
        for lane_dir in sorted(p for p in (home / "queue").iterdir() if p.is_dir()):
            if lane_dir.name in remote:
                continue  # its command runs elsewhere: it neither adds nor frees memory here
            for path, data in _live_tickets(lane_dir):
                if data.get("state") not in _RUNS:
                    continue
                trace = _ticket_trace(home, data, found)
                growth = trace_stats(trace) if trace is not None else None
                if growth is None:
                    continue
                who = str(data.get("who") or data.get("pid"))
                out.append(Growth(who=who, grown=growth[0], recent=growth[1], me=path == me,
                                  rise=growth[2], started=_timestamp(data.get("started")),
                                  paused=data.get("state") == "paused",
                                  gpu=bool(data.get("gpu"))))
        return out

    return jobs


_peaks_cache: dict[str, Any] = {}


def history_peaks(home: Path) -> dict[str, int]:
    """The largest ``peak_footprint`` of each --who in history.jsonl, read again only when the
    file changes."""
    path = home / "history.jsonl"
    try:
        stat = path.stat()
    except OSError:
        return {}
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if _peaks_cache.get("key") == key:
        return _peaks_cache["peaks"]
    peaks: dict[str, int] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}
    for line in lines:
        try:
            record = json.loads(line)
            who, peak = str(record.get("who") or ""), int(record.get("peak_footprint") or 0)
        except (ValueError, TypeError, AttributeError):
            continue
        if who and peak > 0:
            peaks[who] = max(peaks.get(who, 0), peak)
    _peaks_cache.update(key=key, peaks=peaks)
    return peaks


def _who_prefix(who: str) -> str:
    """--who without its last dash-separated part: ``owner-task-3`` -> ``owner-task``."""
    return who.rsplit("-", 1)[0] if "-" in who else who


def _numbered(who: str) -> bool:
    """The --who's last part holds a digit (c011, s2, 03): one of a numbered series, whose
    siblings predict it. A numbered step can learn from numbered siblings, but not from a named
    step with the same prefix."""
    return "-" in who and any(ch.isdigit() for ch in who.rsplit("-", 1)[1])


def lane_default_peak(lane: str | None) -> int:
    """The peak of a command nothing else predicts: 16 GB in the ram lane, 4 GB elsewhere."""
    return RAM_LANE_PEAK if (lane or DEFAULT_LANE) == DEFAULT_LANE else DEFAULT_PEAK


def predict_peak(
    cmd: str, who: str, given: int | None, peaks: dict[str, int], lane: str | None = None
) -> tuple[int, str]:
    """A command's predicted peak and where it comes from: --mem-peak; else the larger of the
    engine its command line names and 1.3 times the largest peak the history has for the same
    --who, or, for a numbered --who (its last part holds a digit), the largest of its numbered
    siblings (the same --who without its last -part); else 16 GB in the ram lane and
    4 GB in the others. The history is measured, so it wins over an engine's guess when larger."""
    if given:
        return int(given), "--mem-peak"
    engine = next(((peak, f"command /{pattern.pattern}/") for pattern, peak in PEAK_PATTERNS
                   if pattern.search(cmd)), None)
    seen = peaks.get(who, 0) if who else 0
    if not seen and _numbered(who):
        prefix = _who_prefix(who)
        seen = max((peak for name, peak in peaks.items() if name == prefix or (
            name.startswith(prefix + "-") and _numbered(name)
            and _who_prefix(name) == prefix)), default=0)
    measured = (int(seen * HISTORY_FACTOR), f"history of {who} x{HISTORY_FACTOR}") if seen else None
    found = [x for x in (engine, measured) if x is not None]
    if found:
        return max(found, key=lambda x: x[0])
    if (lane or DEFAULT_LANE) == DEFAULT_LANE:
        return RAM_LANE_PEAK, "default of the ram lane"
    return DEFAULT_PEAK, "default"


def ticket_peak(data: dict[str, Any], peaks: dict[str, int]) -> int:
    """The peak a ticket is counted with: written by its run, or predicted for a run of an older
    stageload that did not write one."""
    try:
        if data.get("mem_peak"):
            return int(data["mem_peak"])
    except (TypeError, ValueError):
        pass
    return predict_peak(str(data.get("cmd") or ""), str(data.get("who") or ""), None, peaks,
                        lane=data.get("lane"))[0]


SETTLED_S = 600          # a running job counts at its measured footprint once it has run this long
SETTLED_FACTOR = 1.3     # headroom over the largest footprint of its last SETTLED_S
# 21.11.2026: 2 GB held an H3 clip (28 GB) off the GPU for hours behind three small runs whose
# footprints were 1.75, 0.76 and 0.02 GB; the guard's pressure pause still stands behind the budget
SETTLED_FLOOR = 1 * GB   # never counted below this


def settled_footprint(data: dict[str, Any], window_s: float = SETTLED_S) -> int | None:
    """A running job's largest footprint over the last ``window_s`` of its trace, or None while it
    has run less than that or has no readable trace. 19.11.2026: w18-vo-takes peaked at 16.7 GB
    in its first minutes, then ran over an hour at 1.5 GB while its 18 GB claim kept every other
    ram job waiting with the Mac 90 % free."""
    path = data.get("trace")
    if not path:
        return None
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 400_000))
            tail = fh.read().decode("utf-8", "replace").splitlines()[1:]
    except OSError:
        return None
    rows = []
    for line in tail:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("type") == "sample" and "t" in row and "footprint" in row:
            rows.append((float(row["t"]), int(row["footprint"])))
    if not rows or rows[-1][0] < window_s:
        return None
    last = rows[-1][0]
    return max(fp for t, fp in rows if t >= last - window_s)


def counted_peak(data: dict[str, Any], peaks: dict[str, int]) -> int:
    """What a running job takes from the budget: its claim until it has run SETTLED_S, then its
    measured footprint of the last SETTLED_S times SETTLED_FACTOR (never above the claim, never
    below SETTLED_FLOOR)."""
    claim = ticket_peak(data, peaks)
    seen = settled_footprint(data)
    if seen is None:
        return claim
    return min(claim, max(SETTLED_FLOOR, int(seen * SETTLED_FACTOR)))


def _utc_seconds(value: Any) -> float | None:
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except (TypeError, ValueError):
        return None


def budget_reservation(
    tickets: list[tuple[Path, dict[str, Any]]], peaks: dict[str, int], config: GuardConfig, ram: int,
    now: float | None = None, home: Path | None = None,
) -> tuple[Path, dict[str, Any], int] | None:
    """The one waiting job whose memory the budget keeps free: (ticket, entry, peak), or None.

    The budget counts only running jobs, so a big job could wait for memory for hours while smaller
    jobs of other lanes kept starting beside it and taking the room it waited for; a --gpu job also
    keeps the GPU's turn while it waits, so the GPU stood idle. A job that has had its turn for
    BLOCKED_YIELD_S and still waits for the budget reserves its peak, so no new job passes it any
    more; it starts once the runs that passed it end.
    Only the oldest such job reserves, and it never counts itself, so two big jobs never hold each
    other. It reserves only while the jobs that ran before its turn leave room for it: a job kept out
    by an older long run does not hold every other job back for that run's whole length. An older
    run expected to end within BACKFILL_S is not long and does not lift the reservation (25.11: a
    2-minute run let a 96-minute one take an H3 clip's room). For a GPU head, a known run expected
    to end within LONG_RUN_AHEAD_S is also not long; an overdue run counts as ending soon."""
    now = time.time() if now is None else now
    waiting = []
    for path, data in tickets:
        since = _utc_seconds(data.get("turn"))
        if (data.get("state") == "mem-wait" and "budget:" in str(data.get("mem_wait") or "")
                and since is not None and now - since >= BLOCKED_YIELD_S):
            waiting.append((since, path, data))
    if not waiting:
        return None
    since, path, data = min(waiting, key=lambda w: (w[0], w[1].name))
    peak = ticket_peak(data, peaks)
    def ends_soon(d: dict[str, Any]) -> bool:
        expect = expected_run_s(home, d) if home is not None else None
        began = _utc_seconds(d.get("started"))
        if expect is None or began is None:
            return False
        remaining = began + expect - now
        return abs(remaining) <= BACKFILL_S or (
            data.get("gpu") and remaining <= LONG_RUN_AHEAD_S)

    older = sum(counted_peak(d, peaks) for p, d in tickets if p != path and d.get("state") in _RUNS
                and (_utc_seconds(d.get("started")) or now) < since and not ends_soon(d))
    if older + peak + config.reserve > ram:
        return None
    return path, data, peak


# 21.11: an H3 clip (28 GB, --gpu) took the GPU's turn at 16:56 and then waited for one GB of the
# budget while a compilation build ran to 18:35. The GPU stood idle, and once the clip reserved its
# peak the light lane waited with it: two Shorts' layouts and music, two voices, a post's narration.
# While such a head could not start even if they did not run, one run at a time may pass its GPU
# turn and kept memory if it ends within max(BACKFILL_S, the earliest remaining running time).
# Runs with no known end or already overdue count as ending now; the head waits for one.
BACKFILL_S = 10 * 60.0
LONG_RUN_AHEAD_S = 2 * 60 * 60.0


def expected_run_s(home: Path, data: dict[str, Any]) -> float | None:
    """How long a run takes: the longer of its kind's median run in its lane and its ticket's
    expect_s (21.11: marketing-voice's expect_s said 25 s, it ran 390 s), None when neither says."""
    lane = str(data.get("lane") or DEFAULT_LANE)
    found = [order_rules.expected_s(lane, data, order_rules.kind_medians(home))]
    try:
        found.append(float(data["expect_s"]))
    except (KeyError, TypeError, ValueError):
        pass
    known = [s for s in found if s is not None]
    return max(known) if known else None


def may_backfill(
    home: Path, ticket: Path, data: dict[str, Any], head: dict[str, Any],
    tickets: list[tuple[Path, dict[str, Any]]], peaks: dict[str, int], config: GuardConfig, ram: int,
    now: float | None = None,
) -> bool:
    """The run of ``ticket`` may go before ``head``, a job that has its turn and waits for the
    budget: it is expected to end within the backfill limit, no other run that went so runs, and
    the head would not fit even if no such run ran."""
    now = time.time() if now is None else now
    running = [d for p, d in tickets if p != ticket and d.get("state") in _RUNS]
    expect = expected_run_s(home, data)
    if expect is None:
        return False
    if any(d.get("backfill") for d in running):
        return False
    remaining = []
    for d in running:
        run_s = expected_run_s(home, d)
        started = _utc_seconds(d.get("started"))
        remaining.append(max(0.0, started + run_s - now) if run_s is not None and started is not None
                         else 0.0)
    limit = max(BACKFILL_S, min(remaining)) if remaining else BACKFILL_S
    if expect > limit:
        return False
    used = sum(counted_peak(d, peaks) for d in running)
    return used + ticket_peak(head, peaks) + config.reserve > ram


def _local_tickets(home: Path) -> list[tuple[Path, dict[str, Any]]]:
    remote = remote_lanes()
    root = home / "queue"
    return [t for lane_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in remote)
            for t in _live_tickets(lane_dir)]


def gpu_backfill_head(home: Path, ticket: Path, config: GuardConfig) -> dict[str, Any] | None:
    """The --gpu job that holds the GPU's turn but waits for the budget, if the run of ``ticket``
    may take the GPU before it (may_backfill); else None."""
    tickets = _local_tickets(home)
    mine = dict(tickets).get(ticket)
    if mine is None:
        return None
    peaks = history_peaks(home)
    for path, data in tickets:
        if (path != ticket and data.get("gpu") and data.get("gpu_turn")
                and data.get("state") == "mem-wait" and "budget:" in str(data.get("mem_wait") or "")
                and may_backfill(home, ticket, mine, data, tickets, peaks, config, _ram())):
            return data
    return None


def _gpu_lent(home: Path, ticket: Path, entry: dict[str, Any], config: GuardConfig) -> str:
    """Why a --gpu run cannot start beside another now ("" when it can): a head waits while a run
    that went before it holds the GPU; a run that went before a head waits once the head started,
    and while the head could start itself."""
    others = [(p, d) for p, d in _gpu_tickets(home) if p != ticket]
    for _, data in others:
        if data.get("state") not in _RUNS:
            continue
        if data.get("backfill"):
            return f"the GPU is lent to {data.get('who') or data.get('pid')} until it ends"
        if entry.get("backfill"):
            return f"{data.get('who') or data.get('pid')} took the GPU back"
    heads = [d for _, d in others if d.get("gpu_turn") and d.get("state") == "mem-wait"
             and "budget:" in str(d.get("mem_wait") or "")]
    if entry.get("backfill") and heads and gpu_backfill_head(home, ticket, config) is None:
        return f"{heads[0].get('who') or heads[0].get('pid')} may start now: it goes first"
    return ""


def budget_reason(
    home: Path, ticket: Path, own: int, config: GuardConfig, ram: int
) -> str:
    """Why the job does not fit the machine's budget ("" when it does): the predicted peaks of the
    running jobs of every lane, private lanes too, plus the peak a long-waiting job reserves
    (budget_reservation; not for a small job), plus its own, plus the reserve, over the RAM.
    A job that does not fit even alone starts only when nothing else runs."""
    return _budget(home, ticket, own, config, ram)[0]


# 30.11: a 1.5 GB, 4-minute release step could not start for 4 h: the budget kept 28 GB for a Thorn
# clip that waited since 01:18Z, and the one backfill place was taken by a longer run. A short
# step of a product release goes into the kept memory when the machine's real free memory has
# room for it and the reserve.
RELEASE_STEP_S = 10 * 60.0


def release_owners() -> set[str]:
    """$STAGELOAD_RELEASE_OWNERS (comma-separated; default inventory,turns,japan,showcase)."""
    raw = os.environ.get("STAGELOAD_RELEASE_OWNERS", "inventory,turns,japan,showcase")
    return {x.strip() for x in raw.split(",") if x.strip()}


def is_release_step(home: Path, data: dict[str, Any]) -> bool:
    expect = expected_run_s(home, data)
    owner = data.get("owner") or owner_of(data.get("who", ""))
    return owner in release_owners() and expect is not None and expect <= RELEASE_STEP_S


def _budget(
    home: Path, ticket: Path, own: int, config: GuardConfig, ram: int, free: int | None = None
) -> tuple[str, dict[str, Any] | None]:
    """budget_reason, and the job whose kept memory the run passes (may_backfill), if it does.
    ``free`` is the memory the machine reads as available now: with it, a short step of a release
    passes the memory kept for a waiting job when ``free`` holds it and the reserve."""
    peaks = history_peaks(home)
    tickets = _local_tickets(home)
    running = [(data, counted_peak(data, peaks)) for path, data in tickets
               if path != ticket and data.get("state") in _RUNS]
    held = budget_reservation(tickets, peaks, config, ram, home=home) if own > small_job_limit() else None
    if held and held[0] == ticket:
        held = None
    passed = None
    mine = dict(tickets).get(ticket)
    if held and mine is not None and may_backfill(home, ticket, mine, held[1], tickets, peaks,
                                                  config, ram):
        passed, held = held[1], None
    if (held and free is not None and mine is not None and free >= own + config.reserve
            and is_release_step(home, mine)):
        held = None
    kept = held[2] if held else 0
    used = sum(peak for _, peak in running)
    if (not running and not held) or used + kept + own + config.reserve <= ram:
        return "", passed
    names = ", ".join(f"{d.get('who') or d.get('pid')} ({d.get('lane')}) {peak / GB:.0f} GB"
                      for d, peak in sorted(running, key=lambda r: -r[1])[:3])
    kept_words = (f" + kept {_gb(kept)} for {held[1].get('who') or held[1].get('pid')} "
                  f"({held[1].get('lane')}), waiting since {held[1].get('turn')}") if held else ""
    return (f"budget: running {_gb(used)} ({names}){kept_words} + ours {_gb(own)} + reserve "
            f"{_gb(config.reserve)} > RAM {_gb(ram)}"), None


def remote_lanes() -> set[str]:
    """Lanes whose jobs run on another machine (STAGELOAD_REMOTE_LANES, comma-separated; default
    win,win-cpu,arch,arch-gpu,modal,codex,giz,gcp: the lane names of the author's setup). These
    jobs use no memory from this machine, so its gates, budget and readings do not hold them."""
    raw = os.environ.get("STAGELOAD_REMOTE_LANES", "win,win-cpu,arch,arch-gpu,modal,codex,giz,gcp")
    return {x.strip() for x in raw.split(",") if x.strip()}


def _ram() -> int:
    try:
        return machine_ram()
    except (OSError, ValueError):
        return 48 * GB


# commands whose memory the history cannot see: they start an app through `open`, and the trace
# reads some 0.01 GB while Godot in film_look.sh holds ~6.9 GB
UNSEEN_BY_HISTORY = re.compile(r"godot|film_look|movie\.sh|flow_check", re.IGNORECASE)


# Local CI checks write no media. Only their disk floor changes (card 17778).
LOCAL_CI_SCRIPT = re.compile(r"/tmp/local-ci-[\w.-]+-run\.sh")


def is_local_ci_check(entry: dict[str, Any]) -> bool:
    """Match the script being run, not a path mentioned in a log message or a file argument."""
    if entry.get("lane") != "light" or entry.get("gpu"):
        return False
    argv = entry.get("argv") or []
    if not argv:
        return False
    script = argv[0]
    if Path(script).name in {"bash", "sh", "zsh"} and len(argv) > 1:
        script = argv[1]
    return LOCAL_CI_SCRIPT.fullmatch(script) is not None


def small_job_limit() -> int:
    """$STAGELOAD_SMALL_JOB_GB (default 1): the largest predicted peak of a small job."""
    try:
        return int(float(os.environ["STAGELOAD_SMALL_JOB_GB"]) * GB)
    except (KeyError, ValueError):
        return GB


def tiny_job_limit() -> int:
    """$STAGELOAD_TINY_JOB_GB (default 0.25): the largest predicted peak of a tiny job."""
    try:
        return int(float(os.environ["STAGELOAD_TINY_JOB_GB"]) * GB)
    except (KeyError, ValueError):
        return int(0.25 * GB)


def is_small_job(entry: dict[str, Any]) -> bool:
    """A job the small-job gate holds instead of the start gate: predicted at most
    $STAGELOAD_SMALL_JOB_GB, not --gpu, on this machine, and not a command the history cannot
    see."""
    try:
        peak = int(entry["mem_peak"])
    except (KeyError, TypeError, ValueError):
        return False
    return (peak <= small_job_limit() and not entry.get("gpu")
            and str(entry.get("lane") or DEFAULT_LANE) not in remote_lanes()
            and not UNSEEN_BY_HISTORY.search(str(entry.get("cmd") or "")))


# 2026-10-28: jobs of 0.25 GB or less waited hours on a swap that only a big render grows; the level floor still
# holds them
def is_tiny_job(entry: dict[str, Any]) -> bool:
    try:
        peak = int(entry["mem_peak"])
    except (KeyError, TypeError, ValueError):
        return False
    return is_small_job(entry) and peak <= tiny_job_limit()


def small_gate(config: GuardConfig, swap: int, level: int, *, tiny: bool = False) -> list[str]:
    """What holds a small job: swap over gate_stale_compressor (24 GB) or the level under the pause floor.
    30.10: a small job waited on swap 11 GB at 28-31 % available, while the start gate already let a large
    job pass on swap up to 24 GB; swap under that holds idle pages, and a job under 1 GB does not add to it."""
    return over_gate(swap, None, level, swap_max=(1 << 62) if tiny else config.gate_stale_compressor,
                     compressor_max=0,
                     level_min=config.pause_level)


def _local_runs(home: Path, ticket: Path) -> list[dict[str, Any]]:
    """The running and paused entries of this machine's lanes, other than ``ticket``."""
    root, remote, found = home / "queue", remote_lanes(), []
    for lane_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in remote):
        found += [d for p, d in _live_tickets(lane_dir) if p != ticket and d.get("state") in _RUNS]
    return found
