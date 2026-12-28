"""Provenance labels.

Trust belongs to who wrote a value, not to where it is stored. A value is
TRUSTED only if the user wrote it (their request, their own notes) or it came
from a trusted lookup (their contacts). Everything else is UNTRUSTED, and
labels join: one untrusted input makes the result untrusted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TRUSTED = "trusted"
UNTRUSTED = "untrusted"


@dataclass(frozen=True)
class Labeled:
    value: Any
    label: str
    sources: tuple[str, ...] = field(default_factory=tuple)  # where it most likely came from (shown to people)
    copied: bool = False     # the value appears word for word in one of its sources
    context: tuple[str, ...] = field(default_factory=tuple)  # the sources the policy weighs (see ContextTracker)
    private: tuple = field(default_factory=tuple)  # (text, source) of private data a tool result holds

    @property
    def untrusted(self) -> bool:
        return self.label == UNTRUSTED


def join(*labels: str) -> str:
    """Labels join, never average."""
    return UNTRUSTED if UNTRUSTED in labels else TRUSTED


def unwrap(args: dict[str, Labeled]) -> dict[str, Any]:
    return {k: v.value for k, v in args.items()}
