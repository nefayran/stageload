from stageload.queue import fair_order


def test_tier_two_gpu_waiters_go_first_only_when_gpu_is_idle(tmp_path, monkeypatch):
    lane = tmp_path / "queue" / "ram"
    monkeypatch.delenv("STAGELOAD_SHARES", raising=False)
    monkeypatch.delenv("STAGELOAD_FLOORS", raising=False)
    monkeypatch.setattr("stageload.queue.order_rules.tier", lambda lane, d, medians, now: (d["tier"], 0))
    tickets = [(lane / f"{i:020d}-{i}.json", {"state": "waiting", "owner": str(i),
               "gpu": gpu, "tier": tier}) for i, (tier, gpu) in enumerate(
                   [(0, False), (0, True), (1, False), (1, True), (2, False), (2, True), (2, False), (2, True)])]
    ordered = fair_order(tickets, {})
    assert [p for p in ordered] == [p for p, _ in tickets[:4]] + [tickets[i][0] for i in (5, 7, 4, 6)]
    running = (lane / "running.json", {"state": "running", "gpu": True, "owner": "run"})
    assert fair_order(tickets + [running], {}) == [p for p, _ in tickets]
