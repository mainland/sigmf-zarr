"""Core query syntax, exact comparisons, and bounded index-only execution."""

from __future__ import annotations

import pytest

from sigmf_zarr.query import IndexFilter, compile_query


@pytest.mark.parametrize(
    "expression",
    [
        "",
        " ",
        "snr >",
        "snr > 0 garbage",
        "snr == null",
        "snr == NaN",
        "snr == 1e1000",
        "snr == [1]",
        "snr in 1",
        "snr in [1, [2]]",
        'snr == "unterminated',
        "snr + 1 > 0",
        '__import__("os")',
        "snr > 1 && snr < 3",
        "snr == 01",
        "snr == +1",
    ],
)
def test_invalid_syntax(expression: str) -> None:
    """Unsupported syntax must fail during compilation.

    Args:
        expression: Invalid query text.
    """
    with pytest.raises(ValueError, match=r"[Ii]ndex query|finite|scalar"):
        compile_query(expression)


def test_error_location() -> None:
    """Syntax diagnostics should identify the offending source position."""
    with pytest.raises(ValueError, match="line 2, column"):
        compile_query("snr > 0 and\n@")


def test_compiled_queries_are_hashable() -> None:
    """Membership operands are stored as immutable tuples."""
    operands = [1, 2]
    condition = IndexFilter("snr", "in", operands)
    operands.append(3)
    assert condition.value == (1, 2)
    assert condition == IndexFilter("snr", "in", (1, 2))
    assert hash(condition) == hash(IndexFilter("snr", "in", (1, 2)))
    query = compile_query('snr in [1, 2] and label(class_id) in ["A"]')
    assert hash(query) == hash(
        compile_query('snr in [1, 2] and label(class_id) in ["A"]')
    )
    assert [c.value for c in query._root.predicates()] == [(1, 2), ("A",)]
    with pytest.raises(ValueError, match="scalar"):
        IndexFilter("snr", "==", (1,))
