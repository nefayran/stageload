"""The parts share one namespace at runtime. Check the names declared for static analysis."""

import ast
from pathlib import Path

import pytest

from stageload import guard, queue


def _shared_names(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            for statement in node.body:
                if isinstance(statement, ast.ImportFrom) and statement.level == 1:
                    yield from (alias.asname or alias.name for alias in statement.names)


@pytest.mark.parametrize("module", [guard, queue])
def test_shared_names_are_bound_after_loading_all_parts(module):
    source = Path(module.__file__)
    for name in (source.stem, *module.PARTS):
        path = source.with_name(f"{name}.py")
        missing = set(_shared_names(path)) - vars(module).keys()
        assert not missing, f"{path.name} expects {missing} in {module.__name__}"
