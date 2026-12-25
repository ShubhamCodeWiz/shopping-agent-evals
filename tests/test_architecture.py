import ast
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("package", "forbidden"), [("agent", {"evals"}), ("shared", {"agent", "evals"})]
)
def test_package_boundaries(package: str, forbidden: set[str]) -> None:
    root = Path(__file__).resolve().parents[1] / package
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = (
                    [node.module]
                    if node.module
                    else [alias.name for alias in node.names]
                )
            else:
                continue
            for module in modules:
                assert module.split(".")[0] not in forbidden, (
                    f"{path}:{node.lineno} imports {module}"
                )
