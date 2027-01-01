"""Pin the public CLI: every command, option, default, and help string, in order.

Regenerate after an intended change with ``UPDATE_GOLDEN=1 uv run pytest tests/golden``.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any

import typer

from distill_abm.cli import app

SNAPSHOT = Path(__file__).parent / "snapshots" / "cli_surface.json"


def _describe_parameter(parameter: Any) -> dict[str, Any]:
    default = parameter.default
    return {
        "name": parameter.name,
        "kind": parameter.param_type_name,
        "flags": [*parameter.opts, *parameter.secondary_opts],
        "type": parameter.type.name,
        "choices": [str(choice) for choice in getattr(parameter.type, "choices", [])],
        "required": parameter.required,
        "multiple": bool(getattr(parameter, "multiple", False)),
        "default": None if default is None or "UNSET" in repr(default) else str(default),
        "help": getattr(parameter, "help", None),
    }


def _describe_cli() -> dict[str, Any]:
    group: Any = typer.main.get_command(app)
    return {
        "help": inspect.cleandoc(group.help or ""),
        "commands": [
            {
                "name": name,
                "help": inspect.cleandoc(command.help or ""),
                "parameters": [_describe_parameter(parameter) for parameter in command.params],
            }
            for name, command in group.commands.items()
        ],
    }


def test_cli_surface_matches_snapshot() -> None:
    actual = _describe_cli()
    if os.environ.get("UPDATE_GOLDEN"):
        SNAPSHOT.write_text(json.dumps(actual, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    assert actual == json.loads(SNAPSHOT.read_text(encoding="utf-8"))
