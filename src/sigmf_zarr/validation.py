"""Conformance validation for complete SigMF-Zarr stores."""

from __future__ import annotations

import json
import os
from collections.abc import (
    AsyncIterator,
    Callable,
    Mapping,
)
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, cast

import numpy as np
from zarr.core.array import Array
from zarr.core.buffer import default_buffer_prototype
from zarr.core.group import Group
from zarr.core.sync import sync

from sigmf_zarr._consolidated import without_consolidated_metadata
from sigmf_zarr._text import escape_text
from sigmf_zarr.integrity import (
    INTEGRITY_ATTR,
)
from sigmf_zarr.json import json_value
from sigmf_zarr.readonly import ReadOnlyArray, ReadOnlyGroup
from sigmf_zarr.store import SigMFZarrStore
from sigmf_zarr.store._backend import backend_store
from sigmf_zarr.store._common import (
    ZARR_METADATA_KEYS,
    has_invalid_name_character,
    store_location,
)
from sigmf_zarr.store._local import backend_local_root


@dataclass(frozen=True)
class ValidationIssue:
    """One validation failure at a logical store path."""

    path: str
    """Logical Zarr path associated with the failure."""

    message: str
    """Human-readable failure description."""

    def as_dict(self) -> dict[str, str]:
        """Return a JSON-compatible representation.

        Returns:
            Dictionary containing the issue path and message.
        """
        return {"path": self.path, "message": self.message}


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating one complete store."""

    issues: tuple[ValidationIssue, ...]
    """Validation failures in deterministic path order."""

    recordings_checked: int
    """Number of recording groups inspected."""

    collections_checked: int
    """Number of collection groups inspected."""

    indexes_checked: int
    """Number of recording and store indexes inspected."""

    @property
    def valid(self) -> bool:
        """Return whether no validation failures were found.

        Returns:
            True when the store conforms to all requested checks.
        """
        return not self.issues

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-compatible report.

        Returns:
            Stable validation summary and issue list.
        """
        return {
            "valid": self.valid,
            "recordings_checked": self.recordings_checked,
            "collections_checked": self.collections_checked,
            "indexes_checked": self.indexes_checked,
            "issues": [issue.as_dict() for issue in self.issues],
        }

    def format(self) -> str:
        """Return a human-readable validation report.

        Returns:
            Multiline validation summary.
        """
        summary = (
            f"valid={self.valid!r}, recordings={self.recordings_checked}, "
            f"collections={self.collections_checked}, "
            f"indexes={self.indexes_checked}"
        )
        if self.valid:
            return summary
        # Paths and messages can quote untrusted names and metadata.
        details = [
            escape_text(f"{issue.path}: {issue.message}")
            for issue in self.issues
        ]
        return "\n".join((summary, *details))


_READ_ERRORS = (
    KeyError,
    MemoryError,
    OSError,
    OverflowError,
    RecursionError,
    RuntimeError,
    TypeError,
    ValueError,
)
"""Failures reported as issues rather than raised.

Zarr format 3 reports a CRC32C mismatch as `ValueError`, while numcodecs
reports the Zarr format 2 filter mismatch as `RuntimeError`. Decoding a
deeply nested metadata document or listing deeply nested groups raises
`RecursionError`. An array whose declared shape is too large to read raises
`MemoryError`, or `OverflowError` when NumPy cannot represent the shape. An
unreadable file and a failed remote read raise `OSError`, because the store
boundary translates remote backend errors.
"""


def _issue_message(exc: BaseException) -> str:
    """Describe a failure that is reported as an issue.

    Args:
        exc: Failure raised while reading or hashing a resource.

    Returns:
        Nonempty issue message.
    """
    if isinstance(exc, MemoryError):
        return f"out of memory: {exc}" if str(exc) else "out of memory"
    return str(exc) or type(exc).__name__


async def _collect_keys(keys: AsyncIterator[str]) -> list[str]:
    """Collect keys from an asynchronous store listing.

    Args:
        keys: Asynchronous key iterator.

    Returns:
        Listed keys.
    """
    return [key async for key in keys]


def _child_group_names(group: Group) -> tuple[str, ...]:
    """List child groups, including children whose metadata is unreadable.

    Zarr parses every child's metadata document to list child groups, so one
    damaged document makes the whole listing fail. In that case, children are
    inspected one at a time. A child whose metadata cannot be read is listed,
    so that opening it reports the failure at its own path.

    Args:
        group: Recordings or collections group.

    Returns:
        Child names in sorted order.
    """
    try:
        return tuple(sorted(group.group_keys()))
    except _READ_ERRORS:
        pass
    keys = sync(_collect_keys(group.store.list_dir(group.path)))
    names = []
    for key in sorted(set(keys) - ZARR_METADATA_KEYS):
        try:
            child = group[key]
        except KeyError:
            # The key names a stray object rather than a Zarr node.
            continue
        except _READ_ERRORS:
            names.append(key)
            continue
        if isinstance(child, Group):
            names.append(key)
    return tuple(names)


def _child_array_names(group: Group) -> tuple[str, ...]:
    """List child arrays of the recordings or collections group.

    Args:
        group: Recordings or collections group.

    Returns:
        Array names in sorted order, or none when listing fails. A listing
        failure is reported for the affected child.
    """
    try:
        return tuple(sorted(group.array_keys()))
    except _READ_ERRORS:
        return ()


def _reserved_child_names(group: Group) -> tuple[str, ...]:
    """List child nodes named like a Zarr metadata document.

    These names are reserved, so only another tool can have written such a
    child. Zarr format 2 omits it from group listings, so the store is listed
    directly. A listed name is a child node when a node metadata document
    exists below it.

    Args:
        group: Recordings or collections group.

    Returns:
        Reserved names of child nodes, in sorted order.
    """
    store = group.store
    if not store.supports_listing:
        return ()
    parent = f"{group.path}/" if group.path else ""
    listed = set(sync(_collect_keys(store.list_dir(group.path))))
    return tuple(
        name
        for name in sorted(listed & ZARR_METADATA_KEYS)
        if any(
            sync(store.exists(f"{parent}{name}/{document}"))
            for document in ("zarr.json", ".zgroup", ".zarray")
        )
    )


_CONSOLIDATED_MESSAGE = (
    "group has consolidated metadata, which a SigMF-Zarr store must not "
    "contain"
)
"""Issue message for a group with consolidated metadata."""


def _root_has_consolidated_metadata(store: SigMFZarrStore) -> bool:
    """Return whether the root group has consolidated metadata.

    The store opens its root without consolidated metadata, so the root
    metadata documents are read directly.

    Args:
        store: Store to inspect.

    Returns:
        True when the root has a `.zmetadata` document in Zarr format 2, or a
        non-null `consolidated_metadata` field in Zarr format 3.
    """
    root = store._group.store_path
    if store.zarr_format == 2:
        return bool(sync((root / ".zmetadata").exists()))
    document = sync(
        (root / "zarr.json").get(prototype=default_buffer_prototype())
    )
    if document is None:
        return False
    metadata = json.loads(document.to_bytes())
    return (
        isinstance(metadata, dict)
        and metadata.get("consolidated_metadata") is not None
    )


def _has_consolidated_metadata(group: Group) -> bool:
    """Return whether a non-root group has consolidated metadata.

    Args:
        group: Group handle read from its own metadata document, before its
            consolidated metadata is removed.

    Returns:
        True when the group has a `.zmetadata` document in Zarr format 2, or a
        `consolidated_metadata` field in Zarr format 3.
    """
    if group.metadata.zarr_format == 2:
        return bool(sync((group.store_path / ".zmetadata").exists()))
    return group.metadata.consolidated_metadata is not None


def _readable_children(group: Group) -> list[tuple[str, Array[Any] | Group]]:
    """List the immediate children of a group whose metadata is readable.

    Zarr fails a whole listing when one child's metadata is damaged. In that
    case, children are read one at a time and unreadable children are skipped.
    Other checks report them.

    Args:
        group: Group without consolidated metadata.

    Returns:
        Child names paired with arrays and groups, which may carry their own
        consolidated metadata.
    """
    try:
        return list(group.members())
    except _READ_ERRORS:
        pass
    keys = sync(_collect_keys(group.store.list_dir(group.path)))
    children: list[tuple[str, Array[Any] | Group]] = []
    for key in sorted(set(keys) - ZARR_METADATA_KEYS):
        try:
            child = group[key]
        except _READ_ERRORS:
            continue
        children.append((key, child))
    return children


def _hierarchy_issues(store: SigMFZarrStore) -> list[ValidationIssue]:
    """Check rules that apply to every node of the store.

    Every group must lack consolidated metadata. Every node name below the root
    must not contain a control character or lone surrogate. Recording and
    collection names are checked when each resource opens. No array may have a
    structured or void dtype, because array hashes do not cover field names,
    and every array must store a chunk shape of positive integers. Nodes are
    listed one level at a time from their own metadata documents, so a
    consolidated copy cannot hide a node.

    Args:
        store: Store to inspect.

    Returns:
        One issue for each violation. Nothing below the root is checked when
        the store cannot list its keys.
    """
    issues = []
    try:
        if _root_has_consolidated_metadata(store):
            issues.append(ValidationIssue("/", _CONSOLIDATED_MESSAGE))
    except _READ_ERRORS as exc:
        issues.append(ValidationIssue("/", _issue_message(exc)))
    if not store._group.store.supports_listing:
        return issues
    # An explicit stack keeps deep hierarchies within the recursion limit.
    pending = [("", store._group)]
    while pending:
        path, group = pending.pop()
        try:
            issues.extend(_group_node_issues(path, group, pending))
        except _READ_ERRORS as exc:
            issues.append(ValidationIssue(path or "/", _issue_message(exc)))
    return issues


def _group_node_issues(
    path: str,
    group: Group,
    pending: list[tuple[str, Group]],
) -> list[ValidationIssue]:
    """Check the immediate children of one group for `_hierarchy_issues`.

    Args:
        path: Logical path of the group, empty for the root.
        group: Group without consolidated metadata.
        pending: Groups still to visit. Child groups are appended.

    Returns:
        One issue for each violation among the children.
    """
    issues = []
    for name, member in _readable_children(group):
        child_path = f"{path}/{name}" if path else name
        if path not in {"recordings", "collections"} and (
            has_invalid_name_character(name)
        ):
            issues.append(
                ValidationIssue(
                    child_path,
                    "name must not contain control characters or lone "
                    "surrogates",
                )
            )
        if isinstance(member, Group):
            if _has_consolidated_metadata(member):
                issues.append(
                    ValidationIssue(child_path, _CONSOLIDATED_MESSAGE)
                )
            pending.append((child_path, without_consolidated_metadata(member)))
        else:
            if _is_structured_dtype(member.dtype):
                issues.append(
                    ValidationIssue(
                        child_path,
                        "structured and void array dtypes are not permitted",
                    )
                )
            chunk_issue = _stored_chunk_shape_issue(child_path, member)
            if chunk_issue is not None:
                issues.append(chunk_issue)
    return issues


def _stored_chunk_shape_issue(
    path: str, array: Array[Any]
) -> ValidationIssue | None:
    """Check the chunk shape that an array's metadata document stores.

    Zarr 3.4 and later read a stored chunk size of 0 as 1 and only warn, so the
    parsed array can hide the violation. The document is read directly.

    Args:
        path: Logical path of the array.
        array: Array whose metadata document is checked.

    Returns:
        An issue if the stored chunk shape is not a list of positive integers,
        or None.
    """
    zarr_format = array.metadata.zarr_format
    name = "zarr.json" if zarr_format == 3 else ".zarray"
    document = sync(
        (array.store_path / name).get(prototype=default_buffer_prototype())
    )
    if document is None:
        return None
    metadata = json.loads(document.to_bytes())
    if not isinstance(metadata, dict):
        return None
    if zarr_format == 3:
        grid = metadata.get("chunk_grid")
        configuration = (
            grid.get("configuration") if isinstance(grid, dict) else None
        )
        chunks = (
            configuration.get("chunk_shape")
            if isinstance(configuration, dict)
            else None
        )
    else:
        chunks = metadata.get("chunks")
    if isinstance(chunks, list) and all(
        type(size) is int and size >= 1 for size in chunks
    ):
        return None
    return ValidationIssue(
        path, f"stored chunk shape {chunks!r} must hold positive integers"
    )


def _is_structured_dtype(dtype: object) -> bool:
    """Return whether an array dtype is a structured or void dtype.

    Args:
        dtype: Zarr or NumPy dtype object.

    Returns:
        True for NumPy kind `V`.
    """
    try:
        kind: str = np.dtype(cast(Any, dtype)).kind
    except TypeError:
        return False
    return kind == "V"


def _orphan_prefix_issues(store: SigMFZarrStore) -> list[ValidationIssue]:
    """Report names under `recordings/` and `collections/` without a node.

    An interrupted removal on a backend without a directory rename can delete a
    resource's metadata document but leave other keys under its name. Zarr
    omits such a name from group listings.

    Args:
        store: Store to inspect.

    Returns:
        One issue for each listed name that has no Zarr node metadata, or none
        when the store cannot list its keys.
    """
    documents = (
        ("zarr.json",) if store.zarr_format == 3 else (".zgroup", ".zarray")
    )
    issues = []
    for kind in ("recordings", "collections"):
        try:
            group = (
                store._recordings_group
                if kind == "recordings"
                else store._collections_group
            )
            issues.extend(_orphan_names(kind, group, documents))
        except _READ_ERRORS as exc:
            issues.append(ValidationIssue(kind, _issue_message(exc)))
    return issues


def _orphan_names(
    kind: str, group: Group, documents: tuple[str, ...]
) -> list[ValidationIssue]:
    """List names with keys but no node metadata for `_orphan_prefix_issues`.

    Args:
        kind: `recordings` or `collections`.
        group: Container group.
        documents: Node metadata document names for the Zarr format.

    Returns:
        One issue for each orphan name.
    """
    if not group.store.supports_listing:
        return []
    names = set(sync(_collect_keys(group.store.list_dir(group.path))))
    return [
        ValidationIssue(
            f"{kind}/{name}",
            "keys exist under this name, but it has no Zarr node metadata",
        )
        for name in sorted(names - ZARR_METADATA_KEYS)
        if not any(
            sync((group.store_path / name / document).exists())
            for document in documents
        )
    ]


def _attribute_issues(
    path: str, group: ReadOnlyGroup
) -> list[ValidationIssue]:
    """Check that every attribute in a group tree is finite, encodable JSON.

    Integrity hashes encode these attributes as canonical JSON, so values that
    another tool wrote, such as NaN, would otherwise surface only when a hash
    is calculated.

    Args:
        path: Logical path of `group`.
        group: Group whose attributes and descendants to check.

    Returns:
        One issue for each node with invalid attributes.
    """
    nodes: list[tuple[str, ReadOnlyArray | ReadOnlyGroup]] = [(path, group)]
    nodes.extend(
        (f"{path}/{name}", member)
        for name, member in sorted(group.members(max_depth=None))
    )
    issues = []
    for node_path, node in nodes:
        try:
            json_value(dict(node.attrs), name="attributes")
        except _READ_ERRORS as exc:
            issues.append(ValidationIssue(node_path, _issue_message(exc)))
    return issues


def _integrity_type_issue(
    path: str, attrs: Mapping[str, object]
) -> ValidationIssue | None:
    """Report an `integrity` attribute that is not a JSON object.

    Readers treat such a value as absent, so it would otherwise go unnoticed.

    Args:
        path: Logical path of the resource group.
        attrs: Resource group attributes.

    Returns:
        Issue for a malformed attribute, or None.
    """
    if INTEGRITY_ATTR in attrs and not isinstance(attrs[INTEGRITY_ATTR], dict):
        return ValidationIssue(
            path, f"{INTEGRITY_ATTR!r} attribute must be a JSON object"
        )
    return None


_EMPTY_NAMES: tuple[str, ...] = ()
"""Child names used after a listing failure."""


def _local_file_issues(root: Path) -> list[ValidationIssue]:
    """Report entries below a local store root that are unsafe to read.

    The walk uses `lstat` information only and never follows a link or opens a
    file. Zarr follows symbolic links, so a writable open could modify or
    delete files outside the store, and reading a FIFO or device can block or
    never end. Zarr also resolves keys inside a directory that cannot be
    listed, so a link hidden there would go unreported.

    Args:
        root: Local store root. A root that the caller names through a symbolic
            link is followed.

    Returns:
        One issue for each symbolic link, each entry that is neither a regular
        file nor a directory, and each directory that cannot be listed. None
        when `root` is not a directory.
    """
    if not root.is_dir():
        return []
    issues = []
    pending = [""]
    while pending:
        relative = pending.pop()
        try:
            with os.scandir(root / relative) as listing:
                entries = sorted(listing, key=lambda entry: entry.name)
        except OSError as exc:
            issues.append(
                ValidationIssue(
                    relative or "/",
                    f"directory cannot be listed: {exc.strerror or exc}",
                )
            )
            continue
        for entry in entries:
            path = f"{relative}/{entry.name}" if relative else entry.name
            try:
                if entry.is_symlink():
                    message = "symbolic link below the store root"
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                    continue
                elif entry.is_file(follow_symlinks=False):
                    continue
                else:
                    message = (
                        "neither a regular file nor a directory below the "
                        "store root"
                    )
            except OSError as exc:
                message = f"cannot be inspected: {exc.strerror or exc}"
            issues.append(ValidationIssue(path, message))
    return issues


def _reported[T](
    path: str,
    issues: list[ValidationIssue],
    default: T,
    read: Callable[[], T],
) -> T:
    """Run one store-wide read, reporting a failure instead of raising it.

    Args:
        path: Logical path to report a failure at.
        issues: Issue list to extend.
        default: Result to use after a failure.
        read: Read to run.

    Returns:
        Result of `read`, or `default` after a reported failure.
    """
    try:
        return read()
    except _READ_ERRORS as exc:
        issues.append(ValidationIssue(path, _issue_message(exc)))
        return default


def _store_index_issues(
    store: SigMFZarrStore,
) -> tuple[list[ValidationIssue], int]:
    """Validate every store-wide index.

    Args:
        store: Store whose indexes to validate.

    Returns:
        Validation issues and number of indexes checked.
    """
    try:
        issues = _attribute_issues("indexes", store.indexes)
        index_names = sorted(
            name
            for name, member in store.indexes.members(max_depth=None)
            if isinstance(member, ReadOnlyArray)
        )
    except _READ_ERRORS as exc:
        # Zarr parses every array document to list members, so one damaged
        # document prevents listing the others.
        return [ValidationIssue("indexes", _issue_message(exc))], 0
    for index_name in index_names:
        # `_hierarchy_issues` reports a malformed name once for every node.
        if has_invalid_name_character(index_name):
            continue
        try:
            store.index(index_name)
        except _READ_ERRORS as exc:
            issues.append(
                ValidationIssue(f"indexes/{index_name}", _issue_message(exc))
            )
    return issues, len(index_names)


def validate_store(
    store_or_path: SigMFZarrStore | str | PathLike[str],
) -> ValidationReport:
    """Inspect a store and report problems in deterministic path order.

    Before reading a local store, validation walks it without following links
    and reports every symbolic link, every entry that is neither a regular file
    nor a directory, such as a FIFO or device, and every directory that cannot
    be listed. If it finds any, it reads no content and reports only those
    entries. A store opened through an fsspec local file system, as in
    `local:///data/a.zarr`, is a local store. Validation also reports
    consolidated metadata, names with control characters or lone surrogates,
    structured array dtypes, and keys under `recordings/` or `collections/`
    that belong to no node.

    This operation raises `ValueError` if the root is not a SigMF-Zarr store.

    This operation raises `OSError` if the root store cannot be read.

    Args:
        store_or_path: An open store, a local path, or a store URL.

    Returns:
        Issues found while checking the store.
    """
    backend = (
        store_or_path._group.store_path
        if isinstance(store_or_path, SigMFZarrStore)
        else backend_store(
            store_location(store_or_path), read_only=True, storage_options=None
        )
    )
    local_root = backend_local_root(backend)
    if local_root is not None:
        file_issues = _local_file_issues(local_root)
        if file_issues:
            # Reading content could block, exhaust memory, or follow a link out
            # of the store.
            return ValidationReport(
                issues=tuple(
                    sorted(
                        file_issues,
                        key=lambda issue: (issue.path, issue.message),
                    )
                ),
                recordings_checked=0,
                collections_checked=0,
                indexes_checked=0,
            )
    store = (
        store_or_path
        if isinstance(store_or_path, SigMFZarrStore)
        else SigMFZarrStore.open(backend, mode="r")
    )
    # The local walk above has ruled out special files and links, so these
    # whole-store reads cannot block or leave the store.
    issues = _hierarchy_issues(store)
    issues.extend(_orphan_prefix_issues(store))
    integrity_issue = _integrity_type_issue("/", store.metadata())
    if integrity_issue is not None:
        issues.append(integrity_issue)
    # Store internals are used so that one unreadable child document does not
    # prevent listing the others.
    reserved_recordings = _reported(
        "recordings",
        issues,
        _EMPTY_NAMES,
        lambda: _reserved_child_names(store._recordings_group),
    )
    reserved_collections = _reported(
        "collections",
        issues,
        _EMPTY_NAMES,
        lambda: _reserved_child_names(store._collections_group),
    )
    recording_names = tuple(
        name
        for name in _reported(
            "recordings",
            issues,
            _EMPTY_NAMES,
            lambda: _child_group_names(store._recordings_group),
        )
        if name not in ZARR_METADATA_KEYS
    )
    collection_names = tuple(
        name
        for name in _reported(
            "collections",
            issues,
            _EMPTY_NAMES,
            lambda: _child_group_names(store._collections_group),
        )
        if name not in ZARR_METADATA_KEYS
    )
    issues.extend(
        ValidationIssue(
            f"{kind}/{name}",
            "name is reserved for Zarr metadata documents",
        )
        for kind, names in (
            ("recordings", reserved_recordings),
            ("collections", reserved_collections),
        )
        for name in names
    )
    issues.extend(
        ValidationIssue(f"{kind}/{name}", f"{kind} must contain only groups")
        for kind, group in (
            ("recordings", store._recordings_group),
            ("collections", store._collections_group),
        )
        for name in _child_array_names(group)
    )
    indexes_checked = 0

    try:
        json_value(store.metadata(), name="attributes")
    except ValueError as exc:
        issues.append(ValidationIssue("/", str(exc)))
    index_issues, store_indexes = _store_index_issues(store)
    issues.extend(index_issues)
    indexes_checked += store_indexes

    return ValidationReport(
        # Stable ordering makes text output and automated comparisons
        # independent of the backing store's traversal order.
        issues=tuple(
            sorted(issues, key=lambda issue: (issue.path, issue.message))
        ),
        recordings_checked=len(recording_names) + len(reserved_recordings),
        collections_checked=len(collection_names) + len(reserved_collections),
        indexes_checked=indexes_checked,
    )


__all__ = ["ValidationIssue", "ValidationReport", "validate_store"]
