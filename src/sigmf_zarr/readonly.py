"""Read-only views over Zarr arrays and groups.

The views prevent accidental mutation through the public API. They are not a
security boundary. Python code can always reach the backing writable objects,
for example through the `__self__` attribute of a delegated bound method, so
code that must not modify a store must open it read-only.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from copy import deepcopy
from typing import Any


class ReadOnlyAttributes(Mapping[str, Any]):
    """Read-only live view of Zarr attributes."""

    _attrs: Mapping[str, Any]
    """Backing Zarr attribute mapping."""

    def __init__(self, attrs: Mapping[str, Any]) -> None:
        """Initialize an attribute view.

        Args:
            attrs: Backing Zarr attribute mapping.
        """
        self._attrs = attrs

    def __getitem__(self, key: str) -> Any:
        """Return one attribute value.

        This operation raises `KeyError` if the attribute is absent.

        Args:
            key: Attribute key.

        Returns:
            Stored attribute value.

        Raises:
            ValueError: If the value is nested too deeply to copy.
        """
        value = self._attrs[key]
        # Blocking assignment to the mapping does not protect nested lists or
        # dictionaries. Detach each value while keeping the view itself live.
        try:
            return deepcopy(value)
        except RecursionError as exc:
            raise ValueError(
                f"Attribute {key!r} is nested too deeply to read"
            ) from exc

    def __iter__(self) -> Iterator[str]:
        """Iterate over attribute keys.

        Returns:
            Iterator over keys.
        """
        return iter(self._attrs)

    def __len__(self) -> int:
        """Return the number of attributes.

        Returns:
            Attribute count.
        """
        return len(self._attrs)


__all__ = ["ReadOnlyAttributes"]
