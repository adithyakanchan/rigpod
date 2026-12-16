"""Describe rejected input without repeating it.

Pydantic errors carry the submitted value, which may be a password, token, or environment value.
Error text reaches terminals, agent transcripts, and logs, so only schema facts are reported.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Any


class InputError(ValueError):
    """A validator message that is safe to show: it must never contain the submitted value."""


# Pydantic messages for these types are built only from the schema, never from the input.
_SCHEMA_ONLY_TYPES = frozenset(
    {
        "bool_parsing",
        "bool_type",
        "dict_type",
        "enum",
        "extra_forbidden",
        "finite_number",
        "float_parsing",
        "float_type",
        "greater_than",
        "greater_than_equal",
        "int_from_float",
        "int_parsing",
        "int_type",
        "less_than",
        "less_than_equal",
        "list_type",
        "missing",
        "model_attributes_type",
        "model_type",
        "string_pattern_mismatch",
        "string_too_long",
        "string_too_short",
        "string_type",
        "too_long",
        "too_short",
    }
)


def describe_validation_errors(
    errors: Iterable[Mapping[str, Any]], known_fields: Collection[str]
) -> list[dict[str, str]]:
    """Return `{field, message}` per error. Names the caller made up (dict keys) become `*`."""
    described: list[dict[str, str]] = []
    for err in errors:
        field = ".".join(
            str(part) if isinstance(part, int) or part in known_fields else "*"
            for part in err.get("loc", ())
        )
        kind = err.get("type")
        cause = (err.get("ctx") or {}).get("error")
        if isinstance(cause, InputError):
            message = str(cause)
        elif kind in _SCHEMA_ONLY_TYPES:
            message = str(err.get("msg"))
        elif kind == "json_invalid":
            field, message = "body", "Request body is not valid JSON"
        else:
            message = "Invalid value"
        described.append({"field": field, "message": message})
    return described


def summarize(described: Iterable[Mapping[str, str]]) -> str:
    parts = [f"{d['field']}: {d['message']}" if d["field"] else d["message"] for d in described]
    return "Invalid input. " + "; ".join(parts)
