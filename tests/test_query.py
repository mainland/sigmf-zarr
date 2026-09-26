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


@pytest.mark.parametrize(
    "expression",
    ["snr >= 10 order == 1", "snr >= 10 android == 1", "flag == trueish"],
)
def test_keyword_prefixes_are_not_split(expression: str) -> None:
    """A name that starts with a keyword must not split into two tokens.

    Args:
        expression: Query with a missing operator.
    """
    with pytest.raises(ValueError, match="Invalid index query at line 1"):
        compile_query(expression)
    names = "oracle == 1 or inbox == 2 or truex == 3 or andrew == 4"
    assert compile_query(names).index_names == (
        "andrew",
        "inbox",
        "oracle",
        "truex",
    )


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ('snr == 1 or s == "\\q"', r"line 1, column 18: invalid literal"),
        ('snr == 1 or\n s == "\\u12"', r"line 2, column 7: invalid literal"),
        ("snr ==\n" + "9" * 5000, r"line 2, column 1: numeric literal"),
        ("snr == " + "9" * 101, r"line 1, column 8: numeric literal"),
        ('snr == "\\ud800"', r"line 1, column 8: .*surrogates"),
        ("snr in [1, 1e999]", r"line 1, column 8: .*finite"),
        ("snr in 1", r"line 1, column 8: .*scalar"),
    ],
)
def test_operand_errors_name_query_position(
    expression: str, message: str
) -> None:
    """Operand errors must report the line and column in the query.

    Args:
        expression: Query with an invalid operand.
        message: Expected position and description.
    """
    with pytest.raises(ValueError, match=message):
        compile_query(expression)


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
