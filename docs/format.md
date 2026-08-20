# Format model

SigMF-Zarr is a SigMF-inspired Zarr container. It keeps SigMF metadata as JSON
objects on Zarr groups, stores sample data in chunked Zarr arrays, and adds
axis-aware metadata indexes for ML and analysis workflows.

The format is intentionally not a byte-for-byte translation of a SigMF archive.
Recordings remain the primary organizational unit, while Zarr provides
hierarchical storage, chunking, compression, and efficient array access.

## Root layout

A SigMF-Zarr store is a Zarr group with two required root attributes:

- The `schema_name` attribute must be the string `sigmf-zarr`.
- The `schema_version` attribute must be the integer `1`. Neither the JSON
  value `true` nor the floating-point value `1.0` is the integer `1`.

The root group has three required child groups:

```text
/
|-- recordings/
|-- collections/
`-- indexes/
```

These groups have distinct roles:

- The `recordings/` group contains one Zarr group per recording.
- The `collections/` group contains named groups that reference related
  recordings.
- The `indexes/` group contains optional store-wide index arrays.

A store must not contain consolidated metadata. In Zarr format 2, consolidated
metadata is a `.zmetadata` document. In Zarr format 3, it is the
`consolidated_metadata` field of a group's `zarr.json`. It copies the metadata
of a group's descendants, and Zarr readers use the copy in place of the node
metadata documents. A copy that differs from those documents would show other
readers content that the integrity hashes do not cover, and writes made through
the node documents would not be visible through it. SigMF-Zarr readers ignore
consolidated metadata at every level of the hierarchy. SigMF-Zarr writers do
not create or update consolidated metadata. When a writer rewrites the
`zarr.json` of a Zarr format 3 group, the new document has no
`consolidated_metadata` field.

### Physical Zarr format

The logical SigMF-Zarr schema can be stored using Zarr format 2 or Zarr format
3. New stores use Zarr format 3 by default. Readers auto-detect either physical
format. A store has one physical format. Writers must reject a request for the
other format rather than create a second hierarchy beside the existing one.
The Python implementation uses zarr-python 3.2 or newer for both. Zarr format 2
compatibility does not require or support the older zarr-python 2.x runtime.

The logical groups, arrays, attributes, and SigMF-Zarr metadata fields are the
same in both formats.

## Collections

Collections live at `collections/<collection_name>/`. A collection group has
two required attributes:

- The `metadata` attribute is a JSON object that describes the collection.
- The `recording_ids` attribute is a list of recording names that the collection
  references.

Each recording identifier must name a recording in the store. The Python API
rejects creating a collection that references a missing recording. Readers
should tolerate dangling references written by other tools.

Collections are useful for representing relationships among recordings without
moving or duplicating sample arrays.
