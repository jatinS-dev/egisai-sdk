"""Identity patch for AWS Strands Agents.

Targets ``strands.Agent.__call__`` / ``invoke_async``. Strands agents
carry ``name``, ``system_prompt``, and ``tools`` — Tier 2A.
"""

from __future__ import annotations

from typing import Any

from egisai._auto_agent import IdentityRecord
from egisai._patches import has_module
from egisai._patches._framework import (
    _tool_attr_name,
    _tool_dict_name,
    _tool_dunder_name,
    extract_tool_names,
    make_identity,
    patch_method,
)

FRAMEWORK_SOURCE = "framework:strands"


def _derive(self_or_agent: Any, *args: Any, **kwargs: Any) -> IdentityRecord | None:
    agent = self_or_agent
    name = str(getattr(agent, "name", "") or "Strands Agent")
    system_prompt = str(getattr(agent, "system_prompt", "") or "")
    tool_names = extract_tool_names(
        getattr(agent, "tools", []) or [],
        getters=(_tool_attr_name, _tool_dunder_name, _tool_dict_name),
    )
    return make_identity(
        source=FRAMEWORK_SOURCE,
        display_name=name,
        bundle=("strands", name, system_prompt, tuple(tool_names)),
    )


def apply() -> bool:
    if not has_module("strands"):
        return False
    any_patched = False
    if patch_method("strands", "Agent", "__call__", derive=_derive, kind="sync"):
        any_patched = True
    if patch_method(
        "strands", "Agent", "invoke_async", derive=_derive, kind="async"
    ):
        any_patched = True
    return any_patched
