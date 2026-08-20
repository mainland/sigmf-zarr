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

The `recordings/` and `collections/` groups must contain only groups.
Validation reports an array in either group.

A key below `recordings/<name>/` or `collections/<name>/` belongs to a resource
only when `<name>` has Zarr group metadata. An interrupted removal on a backend
without a directory rename can delete that metadata and leave other keys. Zarr
omits such a name from group listings. When the store can list its keys,
validation reports each name under either group that has keys but no node
metadata.

A store in a local directory must contain only regular files and directories
below its root. Zarr follows a symbolic link, so a write through the store
could modify or delete files outside it, and a read of a FIFO or device could
block or exhaust memory. Validation lists the store without following links
and reports each symbolic link, each other non-regular entry, and each
directory that it cannot list. If it finds one, it reads no store content.

A store must not contain consolidated metadata. In Zarr format 2, consolidated
metadata is a `.zmetadata` document. In Zarr format 3, it is the
`consolidated_metadata` field of a group's `zarr.json`. It copies the metadata
of a group's descendants, and Zarr readers use the copy in place of the node
metadata documents. A copy that differs from those documents would show other
readers content that the integrity hashes do not cover, and writes made through
the node documents would not be visible through it. SigMF-Zarr readers ignore
consolidated metadata at every level of the hierarchy, and validation reports
each group that has it. SigMF-Zarr writers do not create or update consolidated
metadata. When a writer rewrites the `zarr.json` of a Zarr format 3 group, the
new document has no `consolidated_metadata` field.

Recording and collection identifiers must be nonempty names of immediate child
groups. Identifiers must not be `.` or `..`, contain `/` or `\`, or contain a
NUL character.

Recording and collection identifiers, and every `/`-separated segment of an
index, split, or extension-array name, must be Unicode text without control
characters or lone surrogates. These are the code points in Unicode categories
`Cc` and `Cs`. A lone surrogate has no UTF-8 encoding. Python uses one to
represent a file-name byte that is not valid UTF-8. A control character, such
as a line feed or an escape, can forge terminal output when a name is printed.
Writers reject such names. Validation reports such a name for any node below
the root.

Names compare by Unicode code point without normalization. Canonically
equivalent names in different normalization forms identify distinct resources.

The Zarr metadata document names `.zarray`, `.zattrs`, `.zgroup`, `.zmetadata`,
and `zarr.json` are reserved in both Zarr formats. A recording or collection
identifier must not be a reserved name. No `/`-separated segment of an index,
split, or extension-array name may be a reserved name. In each Zarr format, a
child with such a name either replaces its parent's metadata document or is
omitted from group listings. Validation reports a recording or collection with
a reserved name.

### Physical Zarr format

The logical SigMF-Zarr schema can be stored using Zarr format 2 or Zarr format
3. New stores use Zarr format 3 by default. Readers auto-detect either physical
format. A store has one physical format. Writers must reject a request for the
other format rather than create a second hierarchy beside the existing one.
The Python implementation uses zarr-python 3.2 or newer for both. Zarr format 2
compatibility does not require or support the older zarr-python 2.x runtime.

The logical groups, arrays, attributes, and SigMF-Zarr metadata fields are the
same in both formats. Their physical array encodings differ:

- Zarr format 3 uses serializers and codec pipelines.
- Zarr format 2 uses numcodecs filters and a single compressor. Variable-length
  string arrays use the VLenUTF8 filter. The `item_metadata` array places a
  CRC32C filter after VLenUTF8 and before compression.
- Array sharding is available only in Zarr format 3. Writers must reject shard
  settings when creating a Zarr format 2 store.

A recording created through the Python API without explicit chunks uses logical
chunks of approximately 1 MiB along its growth axis: `item` for a batched
recording and `time` otherwise. Each chunk holds complete items, or complete
I/Q and channel planes. The chunk length does not depend on the initial
recording length, because appends extend that axis. With an explicit shard
shape, the chunk length is the largest divisor of the shard length that does
not exceed that size, so every shard holds whole chunks.

## Recording layout

Each recording lives at `recordings/<recording_name>/`:

```text
recordings/<recording_name>/
|-- samples
|-- channels/
|-- extensions/
|-- indexes/
`-- item_metadata (optional)
```

The recording group stores core metadata as Zarr group attributes:

- The `global` attribute contains the SigMF-like global metadata object.
- The `captures` attribute contains a list of SigMF-like capture metadata
  objects.
- The `annotations` attribute contains a list of SigMF-like annotation metadata
  objects.

The `channels/`, `extensions/`, and `indexes/` groups are required, even when
they are empty. The `samples` array stores the recording's sample tensor. The
`extensions/` group is reserved for extension-owned data that does not fit the
generic index model. The `indexes/` group stores dense metadata arrays aligned
with sample axes. The `channels/` group stores per-channel metadata when the
sample tensor declares a `channel` axis. The optional `item_metadata` array
stores structured metadata for individual items in a batched recording.

## SigMF-Zarr metadata extension

The normative namespace definition is
[`sigmf-zarr.sigmf-ext.md`](sigmf-zarr.sigmf-ext.md). This chapter specifies
the larger Zarr container model around those SigMF metadata fields.

The `global`, `captures`, and `annotations` attributes must satisfy the SigMF
core schema for every field that they contain. In particular, `core:datatype`,
`core:version`, `core:sample_rate`, `core:sha512`, `core:sample_start`, and
`core:sample_count` must have the types and forms that the schema defines, and
captures and annotations must be sorted by `core:sample_start`. A recording may
omit `core:datatype` until export. `validate_store()` checks the shared
recording metadata against the schema of the installed sigmf package, but not
per-item metadata.

SigMF-Zarr-specific recording metadata is represented as a SigMF extension in
the recording `global` object. A recording must declare exactly one
`sigmf-zarr` extension in `global["core:extensions"]`, with the version and
optional flag shown here:

```json
{
  "name": "sigmf-zarr",
  "version": "0.1.0",
  "optional": true
}
```

The extension defines these `global` fields. Every field is required:

`sigmf-zarr:dtype`
: NumPy dtype string for the element type stored in `samples`, such as
  `<f4`. The dtype must be a Boolean, signed integer, unsigned integer,
  floating-point, or complex type, which are the NumPy kinds `b`, `i`, `u`,
  `f`, and `c`. Text, byte-string, date-time, time-delta, object, void, and
  structured dtypes are not sample dtypes. The value must use little-endian
  byte order (`<`), or `|` for a dtype with no byte order, such as `|i1`. The
  value must be the canonical NumPy dtype string, which is the `str` attribute
  of the NumPy dtype, such as `<f4`, `<c8`, or `|i1`. Other spellings of the
  same dtype, such as `float32`, `f4`, `=f4`, or `>i1`, are not permitted,
  because they would change the metadata hash of identical content. In Zarr
  format 2, where the array dtype carries a byte order, the `samples` array
  dtype must equal this value. Writers convert big-endian sample values to
  little-endian byte order, so one source records the same dtype and metadata
  hashes in both Zarr formats. `validate_store()` reports a dtype of another
  kind, a big-endian value, and a non-canonical spelling.

`sigmf-zarr:sample-shape`
: Shape of one logical sample tensor. For an unbatched recording, this is the
  full `samples` shape. For a homogeneous batched recording, this excludes the
  leading runtime `item` axis. Every dimension must be positive.

`sigmf-zarr:sample-axes`
: Axis names corresponding to `sigmf-zarr:sample-shape`.

`sigmf-zarr:num-channels`
: Number of simultaneous sample channels. This is the declared `channel` axis
  length, or `1` when no explicit channel axis exists.

`sigmf-zarr:checksum`
: Chunk-level checksum applied to sample data. Its value is `crc32c` or `null`.
  A recording without sample checksums must declare the field with the value
  `null` rather than omit it.

These fields describe the stored `samples` array, and a writer must keep them
consistent with it. The Python API maintains them during creation and appends
and rejects direct assignment through `set_global_field()`.

A recording is treated as batched when
`samples.ndim == len(sigmf-zarr:sample-shape) + 1`. The leading runtime axis is
then named `item`.

## Sample axes

Sample axes make the tensor layout explicit. The stored
`sigmf-zarr:sample-axes` list must:

- Have the same length as `sigmf-zarr:sample-shape`
- Contain no duplicate axis names
- Contain exactly one `time` axis
- Not contain the reserved `item` axis
- Contain at most one `iq` axis
- Contain at most one `channel` axis
- Use an `iq` axis of length `2` when `iq` is present
- Contain no `iq` axis when `sigmf-zarr:dtype` is complex

Common unbatched RF layouts include:

```text
(time)
(iq, time)
(channel, iq, time)
```

Common homogeneous batch layouts include:

```text
(item, iq, time)
(item, channel, iq, time)
```

In batched layouts, `item` is a runtime axis derived from the `samples` array
shape. It is not written into `sigmf-zarr:sample-axes`.

## Per-item metadata

A batched recording may contain an `item_metadata` array with shape `(N,)`,
where `N` is the length of the runtime `item` axis. The array uses
variable-length UTF-8 strings, and every element is a JSON object. An empty
object means that the item uses only shared recording metadata.

An item metadata object may contain these keys:

`global`
: Object whose fields shallowly override the shared recording `global` object.
  It must not contain `core:extensions` or `sigmf-zarr:*` storage fields.

`captures`
: List of capture objects appended to the shared `captures` list for the item.

`annotations`
: List of annotation objects appended to the shared `annotations` list for the
  item.

No other top-level keys are permitted. The array is optional, and its presence
is derived directly from the recording group rather than duplicated in global
metadata. It is valid only for batched recordings and must always remain
aligned with the item axis. Appending samples extends an existing metadata
array with `{}` entries unless metadata for the new items is supplied
explicitly.

Every `item_metadata` chunk is protected by CRC32C. In Zarr format 3, CRC32C
is the final bytes-to-bytes codec after compression. In Zarr format 2, the
filter pipeline is VLenUTF8 followed by CRC32C, followed by the array
compressor. Readers must reject an `item_metadata` array without CRC32C.

The fill value of the `item_metadata` array must be the empty string. Zarr
reads a missing chunk as fill values, and the empty string is not a JSON
object, so a missing chunk is invalid. Readers must reject any other fill
value, including `null`, before reading entries. Otherwise a small store that
declares a very long item axis could make a reader decode one chunk of valid
fill values after another without bound.

The fill-value rule bounds reads of missing chunks only. A stored chunk can
compress many entries into a few bytes, so a reader that decodes every entry
must bound its own work.

Dense scalar fields such as modulation class or SNR should remain typed
recording indexes. `item_metadata` is intended for irregular or nested
per-example metadata.

## Channel metadata

The required `channels/` group is empty when no explicit `channel` axis is
declared. When a channel axis exists, it contains exactly one numbered subgroup
per channel:

```text
channels/
|-- 0/
|-- 1/
`-- ...
```

Each subgroup's attributes form a free-form JSON metadata object for that
channel.
Applications should use namespaced fields for domain-specific values such as
antenna position, polarization, receiver identity, and calibration. The group
names must be the contiguous decimal indexes from `0` through
`sigmf-zarr:num-channels - 1`.

The `item` and `channel` axes are orthogonal. Items are independent examples.
Channels are simultaneous receivers that share the same time axis.

The implementation can infer default axes for common shapes:

- Rank 1: `(time)`
- Rank 2 with first dimension `2`: `(iq, time)`
- Rank 2 with second dimension `2`: `(time, iq)`
- Rank 2 otherwise: `(channel, time)`
- Rank 3 with middle dimension `2`: `(channel, iq, time)`
- Rank 3 with first dimension `2`: `(iq, channel, time)`
- Rank 3 with last dimension `2`: `(time, channel, iq)`

For other shapes, writers should provide `sample_axes` explicitly.

## Captures and appends

Capture and annotation metadata follows the SigMF model and is stored in the
recording `captures` and `annotations` attributes.

When `append_samples(..., capture=...)` receives capture metadata, the writer
adds a capture entry to `captures`. If the entry does not already include
`core:sample_start`, SigMF-Zarr fills it in:

- For batched recordings, `core:sample_start` defaults to the old `item` count
- For unbatched recordings, `core:sample_start` defaults to `core:offset`
  (zero when absent) plus the old `time` sample count

Unbatched appends extend the explicit `time` axis and update
`sigmf-zarr:sample-shape`. Batched appends extend the leading runtime `item`
axis and keep `sigmf-zarr:sample-shape` unchanged.

## Metadata indexes

Indexes are dense one-dimensional Zarr arrays that materialize metadata values
along a sample axis. They are useful for labels, quality metrics, frequency
bins, time-varying parameters, and ML dataset metadata.

SigMF-Zarr has two index scopes:

- Recording-level indexes under `recordings/<recording_name>/indexes/`
- Store-wide indexes under root `indexes/`

### Recording-level indexes

A recording-level index lives at:

```text
recordings/<recording_name>/indexes/<index_name>
```

The array must be one-dimensional. Its length must match the length of the
runtime sample axis named by its `axis` attribute. Runtime axes are:

- For unbatched recordings: `sigmf-zarr:sample-axes`
- For batched recordings: `("item", *sigmf-zarr:sample-axes)`

Validation and axis invalidation include indexes at every depth below the
`indexes/` group.

Each recording-level index has these attributes:

`axis`
: Required. Runtime sample axis indexed by the array, such as `item`, `time`,
  `channel`, or a custom sample axis.

`field`
: Required. Metadata field represented by the index, such as
  `example:snr`, `example:mod_class`, or an application-specific namespaced
  field.

`kind`
: Required. Describes the index kind. The default value is `metadata`.

`unit`
: Optional string. Unit for numeric values, such as `dB` or `Hz`.

`labels`
: Optional. Lookup values for encoded indexes. For example, an integer label
  index can store human-readable class names in `labels`.

`sigmf-zarr:valid`
: Optional Boolean. The value `false` marks an index whose mutation did not
  complete or whose aligned axis changed. Absence or `true` means valid.
  Readers must reject an invalid index until a writer repairs or replaces it.
  Readers must also reject an index whose `sigmf-zarr:valid` value is not a
  Boolean, such as `0` or `"false"`.

`sigmf-zarr:invalid-reason`
: Optional string explanation accompanying `sigmf-zarr:valid=false`. Readers
  must reject an index whose `sigmf-zarr:invalid-reason` value is not a string.

`validity`
: Reserved. Its presence declares that some index values are missing and that
  a validity mask identifies the present values. Schema version 1 does not
  define the mask representation. A reader that requires one value for every
  position, such as queries, splits, the PyTorch adapter, and index projection
  during export, must reject an index that declares `validity`.

An index array is a materialized metadata vector, not an automatically
maintained secondary index. If a writer appends samples after creating an
axis-aligned index, the index becomes invalid and the writer must update or
replace it before use.

## Logical integrity

Sample chunks use CRC32C by default. In Zarr format 3, CRC32C is the final
bytes-to-bytes codec for each logical chunk, after compression, so reads detect
corruption before decompression. In Zarr format 2, CRC32C is a numcodecs filter
applied before the single compressor and is verified after decompression. For
sharded Zarr format 3 arrays, CRC32C is part of the inner logical-chunk codec
pipeline. The shard index retains its own Zarr checksum independently. Zarr
format 2 does not support sharding.

Writers may disable sample checksums explicitly, in which case
`sigmf-zarr:checksum` is `null`. Readers must verify that this metadata field
agrees with the sample array codec pipeline.

## Store-wide indexes

Store-wide indexes live under root `indexes/`:

```text
indexes/<index_name>
```

These arrays are also one-dimensional, but schema version 1 does not require
standard attributes for them. They are intended for cross-recording lookup
data, manifests, or other container-level query aids. String values are stored
as variable-length UTF-8 arrays, and JSON object indexes can be stored as JSON
strings and decoded by the Python API. Store-wide indexes use the same optional
`sigmf-zarr:valid` and `sigmf-zarr:invalid-reason` mutation markers as
recording-level indexes.

## Collections

Collections live at `collections/<collection_name>/`. A collection group has
two required attributes:

- The `metadata` attribute is a JSON object that describes the collection.
- The `recording_ids` attribute is a list of recording names that the collection
  references.

Each recording identifier must name a recording in the store. The Python API
rejects creating a collection that references a missing recording and rejects
removing a recording that a collection references. Readers should tolerate
dangling references written by other tools.

Collections are useful for representing relationships among recordings without
moving or duplicating sample arrays.

## Dataset-specific metadata

Dataset-specific metadata should use namespaced fields. Prefer generic
recording-level indexes when the data is dense and aligned with a sample axis.
Use `extensions/` only when the data is structured in a way that does not fit a
one-dimensional axis-aligned index.
