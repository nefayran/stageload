# stageload guard part: Blame, pressure, queue culprits and the watcher.
# Loaded into guard.py's namespace in order (see guard.py), so every name here is a name of stageload.guard and
# tests may patch it there. Do not import this file.

from __future__ import annotations

import signal
import subprocess
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .guard import EXIT_KILLED, GB, GPU_SWAP_CEILING, GPU_SWAP_LEVEL, Growth, GuardConfig, GuardIO
    from .guard_footprint import _top_text
    from .guard_room import _gb, _Signals, pause_gate, read_optional
    from .guard_run import _exit_code, _pause_group, _signal_group, _signal_name, _stop_group, _wait


def blame(jobs: Sequence[Growth]) -> tuple[float, Growth | None]:
    """Our job's share of the memory the running guarded jobs added, and the job that added more
    than ours did, if one did: that one explains the swap growth, ours does not.

    Swap grows because the jobs together hold more than the machine has, so each job is charged
    the part of the growth its own footprint explains. On 2026-10-21 light jobs of 3-4 GB were
    killed twelve times for swap that a 29 GB render beside them added. Alone, or not seen by the
    others (no trace), a guard owns all of the growth, as before.
    """
    me = next((job for job in jobs if job.me), None)
    others = [job for job in jobs if not job.me]
    if me is None or not others:
        return 1.0, None
    mine = max(0, me.grown)
    total = mine + sum(max(0, job.grown) for job in others)
    if total <= 0:
        return 1.0, None
    top = max(others, key=lambda job: job.grown)
    return mine / total, (top if top.grown > mine else None)


def critical_rank(jobs: Sequence[Growth]) -> int:
    """How many running guarded jobs stop before ours when memory runs out: the one that grew most
    over the last minute goes first, then the one that added most memory."""
    me = next((job for job in jobs if job.me), None)
    if me is None:
        return 0
    key = (me.recent, me.grown)
    return sum(1 for job in jobs if not job.me and (job.recent, job.grown) > key)


_CRITICAL_SAMPLES = 2  # samples under --kill-free before the first job is stopped
# each further job waits two more: a 28 GB render takes seconds to give its memory back
_CRITICAL_STEP = 2


def _read_jobs(io: GuardIO) -> list[Growth] | None:
    if io.jobs is None:
        return None
    try:
        return io.jobs()
    except Exception as error:  # noqa: BLE001 - not knowing the others means acting alone
        io.log(f"guard: cannot read the other jobs ({type(error).__name__}: {error})")
        return None


# swap over the limit is outside pressure when our command's footprint grew by no more than this
# over the last FLAT_WINDOW_S: 512 MB, or a quarter of the swap growth over the same time. On
# 2026-10-23 the two GPU video renders a Next.js dev server killed moved 0.3 GB at most in 10 minutes
FLAT_WINDOW_S = 60.0
FLAT_SLACK = 512 * 2**20
FLAT_SHARE = 0.25
# a paused command resumes once swap is this far under its limit (at most half the budget)
RESUME_MARGIN = GB
# polls in a row the trigger must hold before a command is paused
PAUSE_STREAK = 2
# a compressor reading that was dealt with (a pause resumed, or another queue job blamed) counts
# again only once the compressor grows this much more, or falls back under the start gate: the
# pages of a paused command stay compressed after it resumes, and would pause it again at once
COMPRESSOR_REARM = 2 * GB


@dataclass(frozen=True)
class _Pressure:
    footprint: int  # our command's footprint now
    grew: int  # its growth over the window
    swap_grew: int  # swap growth over the window
    span: float  # seconds the window covers


def _outside_pressure(samples: deque[tuple[float, int, int]]) -> _Pressure | None:
    """The window's readings when our command's footprint stayed flat while swap went up; None
    when it grew, or when there are too few samples to tell."""
    if len(samples) < 2:
        return None
    (t0, swap0, fp0), (t1, swap1, fp1) = samples[0], samples[-1]
    pressure = _Pressure(footprint=fp1, grew=fp1 - fp0, swap_grew=swap1 - swap0, span=t1 - t0)
    flat = pressure.grew <= max(FLAT_SLACK, FLAT_SHARE * max(0, pressure.swap_grew))
    return pressure if flat else None


def window_rise(values: Sequence[int]) -> int:
    """The largest rise within ``values``, from a trough to a later peak: what a job added over
    the window even if it gave some of it back since."""
    rise, low = 0, None
    for value in values:
        low = value if low is None else min(low, value)
        rise = max(rise, value - low)
    return rise


def _flat_slack(samples: deque[tuple[float, int, int]]) -> int:
    swap_grew = samples[-1][1] - samples[0][1] if len(samples) >= 2 else 0
    return int(max(FLAT_SLACK, FLAT_SHARE * max(0, swap_grew)))


def queue_culprit(
    me_rise: int | None, jobs: Sequence[Growth] | None, slack: int
) -> tuple[str, Growth | None, list[Growth]]:
    """Whose growth the pressure is, among the running queue jobs, over the last minute.

    Returns (verdict, target, growing): "alone" when no other queue job is seen (the guard acts as
    before); "outside" when no queue job rose by more than ``slack``; else the target is the most
    recently started job among those that rose, and the verdict is "ours" when it is our job,
    "theirs" when it is another. A job counts as grown when its rise passes ``slack``.

    2026-10-24: a 23.4 GB audio job (ram) and a 7.7 GB 4K build (light) ran side by side and the
    compressor reached 14.5 GB. The audio job's guard saw its own footprint flat (+0.2 GB in 61 s),
    called the pressure outside and paused its command, while the build beside it had risen 1 GB;
    the processes outside the queue held under 0.5 GB each.
    """
    others = [job for job in jobs or () if not job.me]
    if not others:
        return "alone", None, []
    listed = next((job for job in jobs or () if job.me), None)
    rise = max(listed.rise if listed is not None else 0, me_rise or 0)
    me = Growth(who=listed.who if listed is not None else "ours", grown=0, recent=0, me=True,
                rise=rise, started=listed.started if listed is not None else float("inf"))
    growing = [job for job in (me, *others) if job.rise > slack]
    if not growing:
        return "outside", None, []
    # a --gpu job is never paused: the newest of the others that rose is, if one did
    pool = [job for job in growing if not job.gpu] or growing
    target = max(pool, key=lambda job: (job.started, job.rise))
    return ("ours" if target.me else "theirs"), target, growing


def _growing_text(growing: Sequence[Growth]) -> str:
    return ", ".join(f"{'ours' if job.me else job.who} {job.rise / GB:+.1f} GB"
                     + (" (paused)" if job.paused else "") for job in growing)


def _read_footprint(io: GuardIO, pid: int) -> int | None:
    if io.footprint is None:
        return None
    try:
        return int(io.footprint(pid))
    except Exception:  # noqa: BLE001 - an unknown footprint means stopping for swap as before
        return None


def _neighbours_text(io: GuardIO) -> str:
    if io.neighbours is None:
        return "not known"
    try:
        rows = io.neighbours()
    except Exception as error:  # noqa: BLE001 - the listing only names the neighbour
        return f"not known ({type(error).__name__}: {error})"
    return "; ".join(f"pid {pid} {_gb(rss)} {command[:70]}" for pid, rss, command in rows) or "none"


def _tell(io: GuardIO, state: str) -> None:
    if io.on_state is None:
        return
    try:
        io.on_state(state)
    except Exception as error:  # noqa: BLE001 - the queue display must not stop the guard
        io.log(f"guard: cannot note the state {state!r} ({type(error).__name__}: {error})")


def _watch(
    proc: subprocess.Popen[bytes],
    config: GuardConfig,
    io: GuardIO,
    signals: _Signals,
    limit: int,
    swap_at_start: int | None = None,
) -> int:
    """Wait for the command, and stop it when swap passes ``limit`` or memory runs out.

    With ``io.jobs`` the guard knows the other running guarded jobs. Swap growth that their
    footprints explain raises our limit instead of counting against our budget, and a job that
    added less memory than another is not stopped for swap at all. When memory runs out, the job
    that grew most recently stops first and every other job waits two samples more per job ahead
    of it. Without ``io.jobs``, or alone, nothing changes: swap over the limit or two samples
    under ``--kill-free`` stop the command.

    With ``io.footprint``, swap over the limit while the command's own footprint stayed flat over
    the last minute is pressure from outside the queue (2026-10-23: a Next.js dev server of 3-4 GB
    killed two GPU video renders, 45 minutes of work, and kept running). The command's group is paused
    with SIGSTOP instead of stopped, and resumed with SIGCONT once swap is ``RESUME_MARGIN`` under
    the limit. It is stopped as before when it stays paused for ``config.pause_max`` seconds, or
    when memory runs out meanwhile.

    The same pause holds on absolute readings, whatever the swap was at the start: swap over
    ``config.pause_swap``, the compressor over ``config.pause_compressor`` or the level under
    ``config.pause_level`` while the command's footprint stayed flat. Such a pause ends once swap
    and the level are back within the start gate; the compressor is not waited for, since the
    paused command's own pages fill it (2026-10-24: the Mac hung at swap 8.3 GB + a GPU video render,
    the compressor at 15 GB, with the swap budget, counted from the start, far away).

    Before a trip is called outside pressure, the growth of every running queue job over the last
    minute is compared (``queue_culprit``). When some queue job rose, the most recently started of
    them is the one paused: its own guard pauses it, and the others run on. Only when no queue job
    rose is the pressure outside. A command alone in the queue is judged as before.
    """
    low = 0
    prev = swap_at_start
    spared_for: str | None = None
    waiting_rank = 0
    samples: deque[tuple[float, int, int]] = deque()  # (clock, swap, our footprint)
    paused_at: float | None = None
    paused_total = 0.0
    margin = min(RESUME_MARGIN, config.swap_budget // 2)
    compressor_seen: int | None = None  # a compressor reading already dealt with
    swap_seen: int | None = None  # swap at the last resume: our own pages, already judged
    outside_at_pause: int | None = None
    blamed: str | None = None  # the queue job last named as the culprit
    ran_on = False  # a --gpu command told it runs on under this pressure
    gpu_swap_told = False  # a --gpu command told it runs on past its swap budget
    streak = 0  # polls in a row with swap over the limit or the pause gate tripped
    while True:
        if signals.first is not None:
            io.log(
                f"guard: got {_signal_name(signals.first)}, stopping pid {proc.pid} and its group"
            )
            _stop_group(proc, config.grace, signals)
            return 128 + signals.first
        code = _wait(proc, config.poll, signals)
        if code is not None:
            if paused_at is not None:
                paused_total += io.clock() - paused_at
            note = f" (paused {paused_total:.0f} s in all)" if paused_total else ""
            io.log(f"guard: exit {_exit_code(code)}{note}")
            return _exit_code(code)
        if signals.first is not None:
            continue
        if not config.watch_memory:
            continue  # 2026-10-24: an arch-lane watcher of 0.0 GB was paused and killed here
        level = io.level()
        swap = io.swap_used()
        compressor = read_optional(io.compressor)
        if compressor is not None and compressor_seen is not None and (
                compressor <= config.gate_compressor):
            compressor_seen = None
        fresh = compressor
        if compressor is not None and compressor_seen is not None and (
                compressor <= compressor_seen + COMPRESSOR_REARM):
            fresh = None  # dealt with already
        if swap_seen is not None and swap <= config.gate_swap:
            swap_seen = None
        new_swap = swap_seen is None or swap > swap_seen + margin
        hot = pause_gate(config, swap if new_swap else 0, fresh, level)
        now = io.clock()
        if paused_at is None:
            footprint = _read_footprint(io, proc.pid)
            if footprint is not None:
                samples.append((now, swap, footprint))
                while len(samples) > 1 and samples[1][0] <= now - FLAT_WINDOW_S:
                    samples.popleft()
        low = low + 1 if level < config.kill_free else 0
        grew = 0 if prev is None else swap - prev
        prev = swap
        ceiling = config.swap_limit is not None and swap > config.swap_limit and new_swap
        jobs = None
        if io.jobs is not None and (grew or low or swap > limit or ceiling or hot):
            jobs = _read_jobs(io)
        share, cause = blame(jobs) if jobs else (1.0, None)
        before = limit
        if grew and share < 1.0:
            limit += int(grew * (1.0 - share))
        over = swap > limit or ceiling
        if (over and not ceiling and not config.pausable and level >= GPU_SWAP_LEVEL
                and swap <= GPU_SWAP_CEILING()):
            if not gpu_swap_told:
                io.log(
                    f"guard: swap {_gb(swap)} is past {_gb(limit)}, but memory available is "
                    f"{level}% >= {GPU_SWAP_LEVEL:.0f}% and swap is under "
                    f"{_gb(GPU_SWAP_CEILING())}: a --gpu command runs on"
                )
                gpu_swap_told = True
            over = False
        spared = swap > before and not over
        if over and cause is not None:
            over, spared = False, True
        if spared:
            name = cause.who if cause is not None else "the other jobs"
            if name != spared_for:
                mine = next((job.grown for job in jobs or () if job.me), 0)
                theirs = cause.grown if cause is not None else sum(
                    job.grown for job in jobs or () if not job.me
                )
                io.log(
                    f"guard: swap {_gb(swap)} is past our {_gb(before)}, but {name} added "
                    f"{_gb(theirs)} against our {_gb(mine)}: not ours to stop "
                    f"(our limit now {_gb(limit)})"
                )
                spared_for = name
        elif swap <= before:
            spared_for = None
        rank = critical_rank(jobs) if jobs and low >= _CRITICAL_SAMPLES else 0
        critical = low >= _CRITICAL_SAMPLES + _CRITICAL_STEP * rank
        streak = streak + 1 if (over or hot) else 0
        if low >= _CRITICAL_SAMPLES and not critical and rank != waiting_rank:
            io.log(
                f"guard: memory available {level}% < {config.kill_free}%, "
                f"{rank} job(s) that grew more recently stop first"
            )
        waiting_rank = rank if low >= _CRITICAL_SAMPLES else 0
        if paused_at is not None and not critical:
            paused_for = now - paused_at
            # swap is not asked: the paused command's own pages go there while it waits
            outside = read_optional(io.outside) if outside_at_pause is not None else None
            calm = []
            # 2026-10-29: resumed at the start gate's level (35 %), a light job paused beside a GPU
            # video render never saw it and was stopped after pause_max; the pause floor is the measure
            if level >= config.pause_level:
                calm.append(f"memory available {level}% >= {config.pause_level}%")
            if outside is not None and outside <= outside_at_pause - RESUME_MARGIN:
                calm.append(f"the footprint outside the queue fell to {_gb(outside)} from "
                            f"{_gb(outside_at_pause)}")
            if calm:
                _signal_group(proc.pid, signal.SIGCONT)
                paused_total += paused_for
                paused_at = None  # the window spans the pause: a paused command did not grow
                if compressor is not None and compressor > config.gate_compressor:
                    compressor_seen = compressor  # our own pages, compressed while we waited
                swap_seen = swap
                limit = max(limit, swap + margin)
                io.log(
                    f"guard: resuming pid {proc.pid} and its group (SIGCONT): "
                    f"{', '.join(calm)} after {paused_for:.0f} s paused"
                )
                _tell(io, "running")
                continue
            if paused_for < config.pause_max:
                continue
            over = True  # stopped as before
        elif hot and not over and not critical and not config.pausable:
            if not ran_on:
                io.log(
                    f"guard: {', '.join(f'{reason} machine-wide' for reason in hot)}, but a "
                    f"--gpu command is never paused: it runs on, and stops at once under "
                    f"{config.kill_free}% available or over {_gb(limit)} of swap. Largest "
                    f"footprints: {_top_text(io)}"
                )
                ran_on = True
        elif ((over or hot) and not critical and config.pause_max > 0 and config.pausable
              and streak < PAUSE_STREAK):
            # one reading is not a trend (29.10: light jobs were paused on the poll their ffmpeg
            # started in); the next poll decides
            over = False
        elif (over or hot) and not critical and config.pause_max > 0 and config.pausable:
            pressure = _outside_pressure(samples)
            mine = window_rise([fp for _, _, fp in samples]) if len(samples) >= 2 else None
            verdict, target, growing = queue_culprit(mine, jobs, _flat_slack(samples))
            trigger = [f"swap {_gb(swap)} > {_gb(limit)}"] if over else []
            trigger += [f"{reason} machine-wide" for reason in hot]
            if verdict == "theirs" and target is not None:
                # another queue job rose: its own guard pauses it, ours runs on
                if target.who != blamed:
                    io.log(
                        f"guard: {', '.join(trigger)}, but of the queue jobs that rose over the "
                        f"last {FLAT_WINDOW_S:.0f} s ({_growing_text(growing)}) {target.who} "
                        f"started last: the pressure is its, not ours to pause or stop. Largest "
                        f"footprints: {_top_text(io)}"
                    )
                    blamed = target.who
                over = False
                if fresh is not None and fresh > config.pause_compressor:
                    compressor_seen = fresh
            elif verdict == "ours" or pressure is not None:
                outside_now = read_optional(io.outside)
                if _pause_group(proc.pid):
                    paused_at = now
                    outside_at_pause = outside_now
                    until = [f"memory available is {config.pause_level}% or more"]
                    if outside_now is not None:
                        until.append(f"the footprint outside the queue, {_gb(outside_now)} now, "
                                     f"falls {_gb(RESUME_MARGIN)}")
                    if verdict == "ours":
                        why = (f"and of the queue jobs that rose over the last "
                               f"{FLAT_WINDOW_S:.0f} s ({_growing_text(growing)}) ours started "
                               f"last: the pressure is ours")
                    else:
                        assert pressure is not None
                        flat = (f", and no queue job rose more than {_gb(_flat_slack(samples))}"
                                if verdict == "outside" else "")
                        why = (f"but our footprint {_gb(pressure.footprint)} changed by "
                               f"{pressure.grew / GB:+.1f} GB over the last {pressure.span:.0f} s "
                               f"while swap grew {pressure.swap_grew / GB:+.1f} GB{flat}: the "
                               f"pressure is from outside the queue. Largest resident outside "
                               f"the queue: {_neighbours_text(io)}")
                    io.log(
                        f"guard: pausing pid {proc.pid} and its group (SIGSTOP): "
                        f"{', '.join(trigger)}, {why}. Largest footprints: {_top_text(io)}. "
                        f"Resuming once {' or '.join(until)}, stopping after "
                        f"{config.pause_max:.0f} s paused"
                    )
                    _tell(io, "paused")
                    continue
        elif not (over or hot):
            blamed = None
            ran_on = False
        if over or critical:
            if paused_at is not None and not critical:
                left = [f"still memory available {level}% < {config.pause_level}%"]
                outside = read_optional(io.outside) if outside_at_pause is not None else None
                if outside is not None:
                    left.append(f"the footprint outside the queue {_gb(outside)} against "
                                f"{_gb(outside_at_pause)} at the pause")
                why = f"paused {now - paused_at:.0f} s, {', '.join(left)}"
            elif over:
                why = f"swap {_gb(swap)} > {_gb(limit)}"
            else:
                why = f"memory available {level}% < {config.kill_free}% {low} times"
                if low == _CRITICAL_SAMPLES:
                    why = f"memory available {level}% < {config.kill_free}% twice"
            io.log(f"guard: killing pid {proc.pid} and its group ({why}). Largest footprints: "
                   f"{_top_text(io)}")
            _stop_group(proc, config.grace, signals)
            return EXIT_KILLED
