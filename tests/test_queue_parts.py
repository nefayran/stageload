"""Card 10756: queue.py loads all queue_*.py files into its own namespace."""
from pathlib import Path

from stageload import queue


def test_parts_are_the_queue_files_beside_queue_py():
    folder = Path(queue.__file__).parent
    assert sorted(queue.PARTS) == sorted(p.stem for p in folder.glob("queue_*.py"))


def test_part_names_are_names_of_the_queue_module():
    for name in ("fair_order", "lane_slots", "predict_peak", "run_queued", "requeue", "near_head"):
        assert getattr(queue, name).__module__ == "stageload.queue"
