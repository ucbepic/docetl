"""Contract tests keeping operation registration surfaces in sync.

Historically, adding a new operation in ``docetl/operations/`` required
updating four separate places (``docetl/operations/__init__.py``,
``pyproject.toml`` entry points, ``docetl/schemas.py``, and
``Pipeline._OP_TYPE_REGISTRY`` in ``docetl/api.py``), and missing one
caused silent drift (see PRs #340, #410, #413, #462, #463, #486).
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import typing
from pathlib import Path

import pytest

import docetl.operations as operations_pkg
from docetl import schemas as docetl_schemas
from docetl.api import Pipeline
from docetl.operations import mapping as OPERATION_MAPPING
from docetl.operations.base import BaseOperation

def _load_pyproject(pyproject_path: Path) -> dict[str, typing.Any]:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import toml

        return toml.loads(pyproject_path.read_text(encoding="utf-8"))
    with pyproject_path.open("rb") as fh:
        return tomllib.load(fh)


def _discover_concrete_operation_classes() -> set[type[BaseOperation]]:
    """Import every module in ``docetl/operations/`` and collect concrete BaseOperation subclasses."""
    discovered: set[type[BaseOperation]] = set()
    for module_info in pkgutil.iter_modules(operations_pkg.__path__):
        if module_info.ispkg:
            continue
        module = importlib.import_module(f"docetl.operations.{module_info.name}")
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                obj.__module__ == module.__name__
                and issubclass(obj, BaseOperation)
                and obj is not BaseOperation
                and not inspect.isabstract(obj)
            ):
                discovered.add(obj)
    return discovered


def test_all_concrete_operations_registered_in_mapping():
    discovered = _discover_concrete_operation_classes()
    registered = set(OPERATION_MAPPING.values())
    missing = sorted(cls.__name__ for cls in discovered - registered)
    assert not missing, (
        f"Operation class(es) missing from docetl/operations/__init__.py::mapping: {missing}. "
        "Add each new operation to docetl/operations/__init__.py::mapping."
    )


def test_pyproject_entry_points_match_operation_mapping():
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    pyproject = _load_pyproject(pyproject_path)

    entry_points: dict[str, str] = pyproject["project"]["entry-points"][
        "docetl.operation"
    ]
    expected = {
        op_type: f"{op_cls.__module__}:{op_cls.__name__}"
        for op_type, op_cls in OPERATION_MAPPING.items()
    }

    missing_keys = sorted(set(expected) - set(entry_points))
    extra_keys = sorted(set(entry_points) - set(expected))
    mismatched_targets = {
        k: (entry_points[k], expected[k])
        for k in set(expected) & set(entry_points)
        if entry_points[k] != expected[k]
    }
    assert not missing_keys and not extra_keys and not mismatched_targets, (
        "pyproject.toml [project.entry-points.'docetl.operation'] is out of sync with "
        "docetl/operations/__init__.py::mapping.\n"
        f"  Missing from pyproject.toml: {missing_keys}\n"
        f"  Extra in pyproject.toml: {extra_keys}\n"
        f"  Target mismatches: {mismatched_targets}\n"
        "Update [project.entry-points.'docetl.operation'] in pyproject.toml to match."
    )


def test_every_operation_defines_own_schema_and_metaclass_enforces_it():
    assert BaseOperation.schema.__name__ == "BaseOperation", (
        f"BaseOperation.schema.__name__ was mutated to {BaseOperation.schema.__name__!r}; "
        "a concrete subclass inherited BaseOperation.schema instead of defining its own."
    )

    for op_type, op_cls in sorted(OPERATION_MAPPING.items()):
        assert "schema" in op_cls.__dict__, (
            f"{op_cls.__name__} ({op_type!r}) must define its own "
            "`class schema(BaseOperation.schema)` subclass."
        )
        assert op_cls.schema is not BaseOperation.schema
        assert issubclass(op_cls.schema, BaseOperation.schema)
        assert op_cls.schema.__name__ == op_cls.__name__

    with pytest.raises(TypeError, match="must define its own `class schema"):

        class _BrokenOperation(BaseOperation):
            def execute(self, input_data):
                return input_data, 0.0


def test_schemas_optype_includes_every_registered_operation():
    op_type_members = set(typing.get_args(docetl_schemas.OpType))
    missing = sorted(
        f"{op_type} ({op_cls.__name__}.schema)"
        for op_type, op_cls in OPERATION_MAPPING.items()
        if op_cls.schema not in op_type_members
    )
    assert not missing, (
        f"docetl/schemas.py::OpType is missing registered operations: {missing}. "
        "Export each operation's schema and include it in docetl/schemas.py::OpType."
    )

    import docetl.api as docetl_api

    api_exported_schemas = {
        getattr(docetl_api, name) for name in docetl_api.__all__ if hasattr(docetl_api, name)
    }
    missing_from_api = sorted(
        f"{op_type} ({op_cls.__name__}.schema)"
        for op_type, op_cls in OPERATION_MAPPING.items()
        if op_cls.schema not in api_exported_schemas
    )
    assert not missing_from_api, (
        f"docetl/api.py::__all__ is missing registered operations: {missing_from_api}. "
        "Re-export each operation's schema from docetl/api.py."
    )


def test_pipeline_from_dict_resolves_every_registered_operation_type():
    mismatches = []
    for op_type, op_cls in sorted(OPERATION_MAPPING.items()):
        pipeline = Pipeline.from_dict(
            {
                "datasets": {},
                "operations": [{"name": f"test_{op_type}", "type": op_type}],
                "pipeline": {
                    "steps": [{"name": "step1", "operations": [f"test_{op_type}"]}],
                    "output": {"type": "file", "path": "out.json"},
                },
            }
        )
        resolved_cls = type(pipeline.operations[0])
        if resolved_cls is not op_cls.schema:
            mismatches.append(
                f"{op_type}: got {resolved_cls.__name__}, expected {op_cls.schema.__name__}"
            )
    assert not mismatches, (
        "Pipeline.from_dict() failed to resolve registered operations to their own schema:\n"
        + "\n".join(f"  - {m}" for m in mismatches)
    )
