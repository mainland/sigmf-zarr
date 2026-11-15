"""Read-only export planning and explicit projection of item indexes."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jsonschema
import numpy as np
from jsonschema import ValidationError
from sigmf import schema as sigmf_schema
from sigmf.error import SigMFFileError
from sigmf.sigmffile import SigMFFile

from sigmf_zarr.json import (
    JSONObject,
    json_object,
    json_object_list,
)
from sigmf_zarr.readonly import ReadOnlyArray, ReadOnlyGroup

if TYPE_CHECKING:
    from sigmf_zarr.store import SigMFRecording, SigMFZarrStore


@dataclass(frozen=True)
class SigMFExportPlan:
    """Detached preflight result of an export.

    A plan is never a cached authorization to publish data.
    """

    metadata: JSONObject
    """Proposed metadata after scope resolution and explicit index
    projection.
    """

    preserved: tuple[str, ...]
    """Metadata sections whose supported values remain present."""

    translated: tuple[str, ...]
    """Coordinates and selected index representations that change."""

    regenerated: tuple[str, ...]
    """Storage-dependent values produced for the exported representation."""

    omitted: tuple[str, ...]
    """Native paths with no selected interchange representation."""

    rejected: tuple[str, ...]
    """Reasons the proposed export cannot proceed."""

    samples_verified: bool
    """Whether this inspection checked every selected sample's encoding."""

    @property
    def lossless(self) -> bool:
        """Return whether the inspected export preserves all selected content.

        Returns:
            True after sample verification, without omissions or errors.
        """
        return self.samples_verified and not self.omitted and not self.rejected

    def as_dict(self) -> JSONObject:
        """Return a JSON report suitable for review or command output.

        Returns:
            Detached metadata and disposition lists.
        """
        return json_object(
            {
                "metadata": self.metadata,
                "preserved": list(self.preserved),
                "translated": list(self.translated),
                "regenerated": list(self.regenerated),
                "omitted": list(self.omitted),
                "rejected": list(self.rejected),
                "samples_verified": self.samples_verified,
                "lossless": self.lossless,
            },
            name="export plan",
        )


INDEX_NAMESPACE = "sigmf-zarr-indexes"
"""Namespace preserving selected index values and their original
descriptors.
"""


def _check_reserved_signal_fields(
    metadata: Mapping[str, object], *, namespace: str, name: str
) -> None:
    """Reject fields reserved by a namespace in captures and annotations.

    Args:
        metadata: SigMF document containing captures and annotations.
        namespace: Namespace that defines no fields in those sections.
        name: Context included in the failure message.

    Raises:
        ValueError: If a capture or annotation uses the namespace.
    """
    prefix = f"{namespace}:"
    for section in ("captures", "annotations"):
        entries = metadata.get(section)
        if not isinstance(entries, list):
            continue
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            reserved = sorted(key for key in entry if key.startswith(prefix))
            if reserved:
                raise ValueError(
                    f"{name} does not accept reserved {prefix!r} fields in "
                    f"{section} entry {index}: {reserved}"
                )


# Recording members that the format defines. Export represents `samples` and
# `item_metadata` and reports content of the others that it omits.
_RECORDING_MEMBERS = frozenset(
    {"samples", "channels", "extensions", "indexes", "item_metadata"}
)


def validate_sigmf_schema(metadata: JSONObject) -> None:
    """Check standard SigMF metadata against the SigMF core schema.

    Import and export apply this check. It uses the schema that sigmf-python
    selects and also requires captures and annotations to be ordered by
    `core:sample_start`. A declared `core:version` is checked as written.

    Args:
        metadata: SigMF metadata document with a `global` object. It is not
            modified.

    Raises:
        ValueError: If the metadata violates the SigMF schema.
    """
    checker = SigMFFile(metadata=deepcopy(dict(metadata)))
    global_info = metadata.get("global")
    # sigmf-python replaces core:version with its own version.
    if isinstance(global_info, dict) and "core:version" in global_info:
        checker.set_global_field("core:version", global_info["core:version"])
    try:
        checker.validate()
    except ValidationError as exc:
        raise ValueError(
            f"Metadata does not satisfy the SigMF schema: {exc.message}"
        ) from exc


def validate_sigmf_collection_schema(collection: JSONObject) -> None:
    """Check a collection object against the SigMF collection schema.

    Archive import and export apply this check. The schema that sigmf-python
    bundles describes each `core:streams` entry as an array, but the SigMF
    specification and sigmf-python itself write objects with `name` and `hash`
    fields. The check therefore omits `core:streams`. Archive import validates
    the field separately, and a store must not contain it.

    Args:
        collection: Contents of the `collection` object. It is not modified.

    Raises:
        ValueError: If the collection violates the SigMF collection schema.
    """
    schema = sigmf_schema.get_schema(
        schema_file=sigmf_schema.SCHEMA_COLLECTION
    )
    document = {
        "collection": {
            key: value
            for key, value in collection.items()
            if key != "core:streams"
        }
    }
    try:
        jsonschema.validate(document, schema)
    except ValidationError as exc:
        raise ValueError(
            "Collection metadata does not satisfy the SigMF collection "
            f"schema: {exc.message}"
        ) from exc


def _undefined_members(recording: SigMFRecording) -> list[str]:
    """List recording nodes outside the defined layout.

    Args:
        recording: Source recording.

    Returns:
        Paths of unknown recording members, of `channels/` members other than
        the channel subgroups, and of nodes inside channel subgroups.
        Attributes of `samples` and `channels/` are reported as
        `<path>/@attributes`.
    """
    undefined = []
    for name, member in recording.group.members():
        if name not in _RECORDING_MEMBERS:
            undefined.append(name)
        elif name == "samples" and member.attrs:
            undefined.append("samples/@attributes")
    channels = recording.channels
    if channels.attrs:
        undefined.append("channels/@attributes")
    expected = (
        {str(index) for index in range(recording.num_channels)}
        if "channel" in recording.sample_axes
        else set()
    )
    for name, member in channels.members():
        if name not in expected or not isinstance(member, ReadOnlyGroup):
            undefined.append(f"channels/{name}")
            continue
        undefined.extend(
            f"channels/{name}/{child}"
            for child, _ in member.members(max_depth=None)
        )
    return undefined


def export_omissions(
    recording: SigMFRecording,
    projected_indexes: Sequence[str] = (),
) -> tuple[str, ...]:
    """Identify omitted native paths without reading sample or index payloads.

    Args:
        recording: Source recording.
        projected_indexes: Explicitly selected item-index paths.

    Returns:
        Deterministically ordered omissions for the selected signal. These
        include nodes outside the defined recording layout.
    """
    omitted = _undefined_members(recording)
    if recording.indexes.attrs:
        omitted.append("indexes/@attributes")
    if len(recording.indexes):
        for name, member in recording.indexes.members(max_depth=None):
            if isinstance(member, ReadOnlyArray):
                if name not in projected_indexes:
                    omitted.append(f"indexes/{name}")
            elif member.attrs:
                omitted.append(f"indexes/{name}/@attributes")
    if len(recording.extensions) or recording.extensions.attrs:
        omitted.append("extension groups or arrays")
    if "channel" in recording.sample_axes:
        omitted.extend(
            f"channels/{index}/@attributes"
            for index in range(recording.num_channels)
            if recording.channel_metadata(index)
        )
    return tuple(sorted(omitted))


def _index_value(
    recording: SigMFRecording,
    name: str,
    item: int,
) -> JSONObject:
    """Preserve one scalar, its category interpretation, and its descriptors.

    Args:
        recording: Source recording.
        name: Explicit index path.
        item: Selected batch item.

    Returns:
        Self-describing JSON value bundle.

    Raises:
        ValueError: If the index is not a valid dense item target.
    """
    index = recording.index(name)
    if index.attrs.get("axis") != "item" or index.ndim != 1:
        raise ValueError(f"Projected index {name!r} must be item-aligned")
    attributes = json_object(dict(index.attrs), name="index attributes")
    if "validity" in attributes:
        raise ValueError("Nullable indexes require an explicit projection")
    raw = np.asarray(index[item]).item()
    value = json_object({"value": raw}, name=f"index {name}")["value"]
    labels = attributes.get("labels")
    result: JSONObject = {"value": value, "attributes": attributes}
    if labels is not None:
        if (
            not isinstance(labels, list)
            or not labels
            or not all(isinstance(label, str) and label for label in labels)
            or len(set(labels)) != len(labels)
            or type(raw) is not int
            or not 0 <= raw < len(labels)
        ):
            raise ValueError(f"Invalid category lookup for index {name!r}")
        result["label"] = labels[raw]
    return result


def resolve_projected_indexes(
    recording: SigMFRecording, names: Sequence[str]
) -> None:
    """Require every projected index to exist before any other export check.

    A missing index raises `KeyError` even when another check would reject the
    export. A malformed or invalid index is left for the export checks to
    reject.

    This operation raises `KeyError` if a projected index does not exist.

    Args:
        recording: Source recording.
        names: Item-index paths to project.
    """
    for name in names:
        with suppress(ValueError):
            recording.index(name)


def project_item_indexes(
    recording: SigMFRecording,
    metadata: JSONObject,
    names: Sequence[str],
    item_index: int | None,
) -> JSONObject:
    """Project explicit indexes into a lossless, namespaced JSON bundle.

    Args:
        recording: Source recording.
        metadata: Prepared interchange metadata, copied before modification.
        names: Unique item-index paths to preserve.
        item_index: Selected item, required when names is nonempty.

    Returns:
        Metadata with values and descriptors in a declared extension.

    Raises:
        ValueError: If selection is invalid or extension JSON conflicts.
    """
    result = json_object(metadata, name="export metadata")
    if not names:
        return result
    if item_index is None or len(set(names)) != len(names):
        raise ValueError("Index projection requires an item and unique names")
    values: JSONObject = {
        name: _index_value(recording, name, item_index) for name in names
    }
    global_info = json_object(result["global"], name="global")
    field = f"{INDEX_NAMESPACE}:values"
    if field in global_info and global_info[field] != values:
        raise ValueError(f"Index projection conflicts with {field}")
    declaration: JSONObject = {
        "name": INDEX_NAMESPACE,
        "version": "0.1.0",
        "optional": True,
    }
    extensions = json_object_list(
        global_info.get("core:extensions", []), name="core:extensions"
    )
    existing = [e for e in extensions if e.get("name") == INDEX_NAMESPACE]
    if existing and existing != [declaration]:
        raise ValueError("Index projection extension declaration conflicts")
    if not existing:
        extensions.append(declaration)
    global_info["core:extensions"] = list(extensions)
    global_info[field] = values
    result["global"] = global_info
    return result


def plan_sigmf_export(
    store: SigMFZarrStore,
    recording_name: str,
    *,
    item_index: int | None = None,
    project_indexes: Sequence[str] = (),
    force: bool = False,
    verify_samples: bool = True,
) -> SigMFExportPlan:
    """Inspect an export without creating files or changing the source.

    Export revalidates independently, so a plan is not safe to reuse after a
    source mutation. Sample verification streams the selected signal and also
    verifies declared recording integrity. For one batch item, it verifies the
    recording metadata hash but not the whole-recording sample hash. Unknown
    field meanings are preserved as JSON, not certified by this operation.

    Args:
        store: Open source store.
        recording_name: Existing recording name.
        item_index: Selected batch item, or None for an unbatched recording.
        project_indexes: Explicit item indexes to preserve in extension JSON.
        force: Permit stale sample-span metadata, matching export behavior.
        verify_samples: Stream samples to check exact encoding and hashes.

    Returns:
        Structured dispositions, metadata, and any rejection diagnostics.

    Raises:
        KeyError: If the recording or a projected index does not exist.
    """  # pydoclint noqa: DOC503
    from sigmf_zarr.sigmf import (
        _export_metadata,
        _iter_sigmf_data_chunks,
        _validate_export_integrity,
    )

    metadata: JSONObject = {}
    omitted: tuple[str, ...] = ()
    rejected: tuple[str, ...] = ()
    verified = False
    recording = store.recordings[recording_name]
    resolve_projected_indexes(recording, project_indexes)
    try:
        metadata = _export_metadata(
            recording,
            item_index=item_index,
            force=force,
            project_indexes=project_indexes,
        )
        omitted = export_omissions(recording, project_indexes)
        global_info = json_object(metadata["global"], name="global")
        if "core:version" not in global_info:
            # Report the version that sigmf-python writes.
            global_info["core:version"] = SigMFFile().get_global_field(
                "core:version"
            )
            metadata["global"] = global_info
        # Use SigMF's selected core schema. Extension payloads are preserved,
        # but checking their scientific meanings requires their own validator.
        validate_sigmf_schema(metadata)
        if verify_samples:
            _validate_export_integrity(recording, samples=item_index is None)
            global_info = json_object(metadata["global"], name="global")
            digest = hashlib.sha512()
            for chunk in _iter_sigmf_data_chunks(
                recording,
                item_index=item_index,
                global_metadata=global_info,
            ):
                digest.update(chunk.tobytes())
            declared = global_info.get("core:sha512")
            if (
                isinstance(declared, str)
                and declared.lower() != digest.hexdigest()
            ):
                raise ValueError("core:sha512 does not match exported samples")
            global_info["core:sha512"] = digest.hexdigest()
            metadata["global"] = global_info
            verified = True
    except (ValueError, SigMFFileError) as exc:
        rejected = (str(exc),)
    translated = [f"indexes/{name}" for name in project_indexes]
    if item_index is not None:
        translated.insert(0, "item capture coordinates")
    return SigMFExportPlan(
        metadata,
        ("global", "captures", "annotations") if metadata else (),
        tuple(translated),
        ("core:sha512", "dataset filename"),
        omitted,
        rejected,
        verified,
    )


__all__ = ["SigMFExportPlan", "plan_sigmf_export"]
