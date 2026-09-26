"""Read-only export planning and explicit projection of item indexes."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import jsonschema
from jsonschema import ValidationError
from sigmf import schema as sigmf_schema
from sigmf.sigmffile import SigMFFile

from sigmf_zarr.json import (
    JSONObject,
)

if TYPE_CHECKING:
    pass


# Recording members that the format defines. Export represents `samples` and
# `item_metadata` and reports content of the others that it omits.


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
    fields. The check therefore omits `core:streams`, which callers validate
    separately.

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


__all__ = []
