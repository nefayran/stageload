from pathlib import Path

from stageload import guard


def test_guard_parts_exist_and_are_under_700_lines():
    folder = Path(guard.__file__).parent
    assert sorted(guard.PARTS) == ["guard_footprint", "guard_room", "guard_run", "guard_watch"]
    for part in guard.PARTS:
        path = folder / f"{part}.py"
        assert path.is_file()
        assert len(path.read_text(encoding="utf-8").splitlines()) < 700
    assert len(Path(guard.__file__).read_text(encoding="utf-8").splitlines()) < 700
