"""Compiled, batched queries over explicitly named dense item indexes.

This core module does not read samples or item JSON and has no GUI
dependencies.
"""

from __future__ import annotations

import json
import operator
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, cast

import numpy as np
from lark import Lark, Token, Tree, UnexpectedInput

from sigmf_zarr.json import JSONValue, json_value
from sigmf_zarr.readonly import ReadOnlyArray

FilterOperator = Literal["==", "!=", "<", "<=", ">", ">=", "in"]
"""Supported comparisons.

Multiple filters are combined with AND.
"""

_OPERATORS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


type QueryScalar = str | int | float | bool
"""Scalar operand of an index comparison."""


@dataclass(frozen=True)
class IndexFilter:
    """One comparison against an explicitly named item index."""

    name: str
    """Exact array name relative to the recording's indexes group."""

    operator: FilterOperator
    """Comparison to apply to each value."""

    value: QueryScalar | Sequence[QueryScalar]
    """Comparison scalar, or a tuple of scalars for membership.

    A list operand is stored as a tuple, so filters are hashable and
    validated operands cannot change.
    """

    decode: bool = False
    """Whether to compare decoded string labels instead of raw values."""

    def __post_init__(self) -> None:
        """Detach the operand and reject unsupported comparisons.

        Raises:
            ValueError: If the operator or operand is invalid.
        """
        if self.operator not in {*_OPERATORS, "in"}:
            raise ValueError(f"Unsupported filter operator: {self.operator}")
        value = json_value(
            list(self.value) if isinstance(self.value, tuple) else self.value,
            name="filter operand",
        )
        operands = value if self.operator == "in" else [value]
        if not isinstance(operands, list) or any(
            not isinstance(v, str | int | float | bool) for v in operands
        ):
            raise ValueError("Use scalar operands, or a list for 'in'")
        if any(isinstance(v, float) and not np.isfinite(v) for v in operands):
            raise ValueError("Filter operands must be finite")
        object.__setattr__(
            self,
            "value",
            tuple(cast(list[QueryScalar], operands))
            if self.operator == "in"
            else value,
        )

    def _operands(self) -> tuple[QueryScalar, ...]:
        """Return the validated operands as a tuple.

        Returns:
            Membership operands, or the single comparison operand.
        """
        if self.operator == "in":
            return cast(tuple[QueryScalar, ...], self.value)
        return (cast(QueryScalar, self.value),)

    def _prepare(
        self, array: ReadOnlyArray, labels: list[JSONValue] | None
    ) -> None:
        """Validate operand types against a bound index.

        Args:
            array: Dense item index selected by this comparison.
            labels: Validated label table for a decoded comparison.

        Raises:
            ValueError: If the labels or operands are invalid.
        """
        kind = array.dtype.kind
        if self.decode:
            assert labels is not None
            if not all(isinstance(label, str) for label in labels):
                raise ValueError("Decoded filters require string labels")
            kind = "U"
        valid = {
            "b": lambda v: isinstance(v, bool),
            "i": lambda v: type(v) in {int, float},
            "u": lambda v: type(v) in {int, float},
            "f": lambda v: type(v) in {int, float},
            "U": lambda v: isinstance(v, str),
            "T": lambda v: isinstance(v, str),
            "O": lambda v: isinstance(v, str),
        }
        if kind not in valid or not all(
            valid[kind](v) for v in self._operands()
        ):
            raise ValueError("Filter operand type does not match index dtype")
        if kind in {"b", "U", "T", "O"} and self.operator not in {
            "==",
            "!=",
            "in",
        }:
            raise ValueError("Strings and Booleans support ==, !=, and in")


_GRAMMAR = r"""
?start: disjunction
?disjunction: conjunction (_OR conjunction)* -> any_of
?conjunction: negation (_AND negation)* -> all_of
?negation: "not" negation -> negate
         | "(" disjunction ")"
         | predicate
predicate: reference OP operand
?reference: NAME -> raw
          | "index" "(" ESCAPED_STRING ")" -> quoted
          | "label" "(" NAME ")" -> decoded
          | "label" "(" ESCAPED_STRING ")" -> decoded_quoted
?operand: scalar | "[" [scalar ("," scalar)*] "]" -> values
?scalar: NUMBER | ESCAPED_STRING | BOOLEAN
OP: "==" | "!=" | "<=" | ">=" | "<" | ">" | /in\b/
BOOLEAN: /(true|false)\b/
_AND: /and\b/
_OR: /or\b/
NUMBER: /-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?/
NAME: /[a-zA-Z_][a-zA-Z_0-9]*/
%import common.ESCAPED_STRING
%import common.WS
%ignore WS
"""


@dataclass(frozen=True)
class _Node:
    """Boolean expression with comparisons at its leaves."""

    kind: str
    """Predicate, all_of, any_of, or negate."""

    children: tuple[_Node, ...] = ()
    """Child expressions in source order."""

    predicate: IndexFilter | None = None
    """Comparison for a predicate leaf."""

    def predicates(self) -> Iterator[IndexFilter]:
        """Visit comparisons in source order.

        Yields:
            Leaf comparisons.
        """
        if self.predicate is not None:
            yield self.predicate
        for child in self.children:
            yield from child.predicates()


@lru_cache(maxsize=1)
def _parser() -> Lark:
    """Construct the shared grammar parser on first use.

    Returns:
        LALR parser without filesystem caches.
    """
    return Lark(
        _GRAMMAR,
        parser="lalr",
        maybe_placeholders=False,
        propagate_positions=True,
    )


# Maximum number of not, and, and or operators enclosing a comparison.
# Redundant parentheses do not count. The limit bounds the recursion depth of
# evaluation and of the generated dataclass methods.
_MAX_QUERY_DEPTH = 100

# Words that parse as literals or operators where an operand or operator is
# expected. Rejecting them as bare names keeps each spelling unambiguous.
_RESERVED_NAMES = frozenset({"true", "false", "and", "or", "in"})

# Longest accepted numeric literal. Index values are at most 64 bits wide, so
# longer literals have no use, and the bound keeps integer parsing cheap.
_MAX_NUMBER_LENGTH = 100


def _error(item: Token | Tree[Token], fallback: Token, message: str) -> str:
    """Prefix a diagnostic with the query position of a parsed item.

    Args:
        item: Token or subtree that caused the error.
        fallback: Token whose position is used for an empty subtree.
        message: Description of the problem.

    Returns:
        Message that names the line and column of the item.
    """
    if isinstance(item, Tree):
        line, column = (
            (fallback.line, fallback.column)
            if item.meta.empty
            else (item.meta.line, item.meta.column)
        )
    else:
        line, column = item.line, item.column
    return f"Invalid index query at line {line}, column {column}: {message}"


def _literal(token: Token) -> QueryScalar:
    """Decode one JSON literal token.

    Args:
        token: Number, string, or Boolean token.

    Returns:
        Decoded scalar. The grammar admits no other literal.

    Raises:
        ValueError: If the literal is too long or is not valid JSON. The
            message names the token's line and column.
    """
    text = str(token)
    if token.type == "NUMBER" and len(text) > _MAX_NUMBER_LENGTH:
        raise ValueError(
            _error(
                token,
                token,
                f"numeric literal exceeds {_MAX_NUMBER_LENGTH} characters",
            )
        )
    try:
        return cast(QueryScalar, json.loads(text))
    except ValueError as exc:
        # JSONDecodeError positions are relative to the literal itself.
        message = exc.msg if isinstance(exc, json.JSONDecodeError) else exc
        raise ValueError(
            _error(token, token, f"invalid literal: {message}")
        ) from exc


def _predicate(tree: Tree[Token]) -> IndexFilter:
    """Convert one parsed comparison to a validated filter.

    Args:
        tree: Parsed predicate tree.

    Returns:
        Validated comparison.

    Raises:
        ValueError: If a name is reserved or a comparison operand is invalid.
            The message names the query line and column.
    """
    reference, operation, operand = tree.children
    reference = cast(Tree[Token], reference)
    operation = cast(Token, operation)
    token = cast(Token, reference.children[0])
    if reference.data in {"quoted", "decoded_quoted"}:
        # The grammar admits only string literals here.
        name = str(_literal(token))
    else:
        name = str(token)
        if name in _RESERVED_NAMES:
            raise ValueError(
                _error(
                    token,
                    token,
                    f"{name!r} is reserved. Write index({json.dumps(name)}) "
                    "to name an index",
                )
            )
    value = (
        [_literal(cast(Token, child)) for child in operand.children]
        if isinstance(operand, Tree)
        else _literal(operand)
    )
    try:
        return IndexFilter(
            name,
            cast(FilterOperator, str(operation)),
            value,
            decode=reference.data in {"decoded", "decoded_quoted"},
        )
    except ValueError as exc:
        raise ValueError(_error(operand, operation, str(exc))) from exc


def _node(tree: Tree[Token]) -> _Node:
    """Convert a parsed expression to validated comparisons.

    Args:
        tree: Parsed expression tree.

    Returns:
        Boolean expression node.

    Raises:
        ValueError: If a comparison operand is invalid or the expression nests
            more than 100 levels of not, and, and or.
    """
    # Convert iteratively: each redundant parenthesis pair adds two parse tree
    # levels, so recursion would fail on valid input. Children are pushed in
    # reverse to validate predicates in source order.
    converted: dict[int, tuple[_Node, int]] = {}
    stack = [(tree, False)]
    while stack:
        current, expanded = stack.pop()
        if current.data == "predicate":
            leaf = _Node("predicate", predicate=_predicate(current))
            converted[id(current)] = (leaf, 0)
        elif not expanded:
            stack.append((current, True))
            stack.extend(
                (cast(Tree[Token], child), False)
                for child in reversed(current.children)
            )
        else:
            children = [converted.pop(id(c)) for c in current.children]
            if len(children) == 1 and current.data != "negate":
                converted[id(current)] = children[0]
                continue
            depth = 1 + max(d for _, d in children)
            if depth > _MAX_QUERY_DEPTH:
                raise ValueError(
                    "Index query nests more than "
                    f"{_MAX_QUERY_DEPTH} levels of not, and, and or"
                )
            node = _Node(str(current.data), tuple(n for n, _ in children))
            converted[id(current)] = (node, depth)
    return converted[id(tree)][0]


def compile_query(expression: str) -> IndexQuery:
    """Parse an index-only expression for repeated use across recordings.

    Args:
        expression: Comparisons joined by and, or, not, and parentheses. Use
            index("name/path") for quoted names and label(name) for categorical
            labels. Literals use JSON syntax.

    Returns:
        Compiled query. Index descriptors are validated when selecting items.

    Raises:
        ValueError: If the expression is empty, malformed, has bad operands, or
            nests more than 100 levels of not, and, and or. Redundant
            parentheses do not count toward this limit.
    """
    if not expression.strip():
        raise ValueError("Index query must not be empty")
    try:
        root = _node(_parser().parse(expression))
    except UnexpectedInput as exc:
        raise ValueError(
            f"Invalid index query at line {exc.line}, column {exc.column}:\n"
            + exc.get_context(expression)
        ) from exc
    return IndexQuery(expression, root)


@dataclass(frozen=True)
class IndexQuery:
    """Parsed expression independent of recording or viewer state.

    Use compile_query() to parse text. IndexQuery() selects every item.
    """

    expression: str = ""
    """Original query text."""

    _root: _Node = _Node("all_of")
    """Validated syntax tree, without bound storage handles."""

    @property
    def index_names(self) -> tuple[str, ...]:
        """Exact index names referenced by this expression.

        Returns:
            Unique names in sorted order.
        """
        return tuple(sorted({c.name for c in self._root.predicates()}))


__all__ = [
    "FilterOperator",
    "IndexFilter",
    "IndexQuery",
    "QueryScalar",
    "compile_query",
]
