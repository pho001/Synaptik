<!-- docusaurus
title: Tensors, host values and state
sidebar_position: 4
-->

# Tensors, host values and state

Use `Tensor` to describe a calculation, `HostValue` to supply or read one concrete value, `DeviceBuffer` to keep that value resident, and `StateSnapshot` to keep exact named state. See [your first computation](../start/first-computation.md) and [shape/dtype terminology](../appendix/glossary.md#shape) for the starting concepts.

## Four different objects

| Representation | What it means | Storage and lifetime | Typical use |
|---|---|---|---|
| `Tensor` | Symbolic expression, logical descriptor and operation dependencies | Does not own numerical tensor storage | Define a graph, differentiate, capture a model |
| `HostValue` | One concrete typed dense host value | Immutable owned heap bytes, no close/arena lifetime | Inputs, detached result readback, preprocessing output |
| `DeviceBuffer` | Concrete runtime/device value | Explicit native ownership/lease and close discipline | Upload, bind and execute without host materialization |
| `StateSnapshot` | Exact named schema plus detached raw host values | Immutable owned host bytes; projections may share only internal immutable arrays | Cold persistence, inspection and restoration |

A `TensorDescriptor` is a dtype and shape, not a fifth storage container. A symbolic dimension can be part of a graph descriptor, but `HostValue` and persisted state require concrete extents. An ordinary layer/model is a recipe and named structure; it is not an array owner that automatically contains current device-trained weights.

```mermaid
flowchart TB
  T[Tensor expressions + Model recipe] --> C[Captured logical graph]
  C --> K[Compiler specialization and backend code]
  H[HostValue: concrete inputs] -->|upload| B[Borrowed input DeviceBuffers]
  K --> E[Runtime execution]
  B --> E
  S[Owned current DeviceState] --> E
  E --> N[Validated replacement DeviceState]
  E --> O[Result buffers]
  N -->|explicit cold readback| V[StateSnapshot]
  O -->|explicit readback| R[Detached HostValue]
  V --> P[Checkpoint / model artifact]
```

The arrows labeled readback are real transfers; defining a tensor or reading its descriptor is not a transfer. Backend memory management and execution synchronization are described in [execution](execution.md) and the [backend reference](../backends/index.md).

## Host values preserve type, not just approximate numbers

**Host-only excerpt.** Import `io.github.pho001.synaptik.execution.HostValue` and `io.github.pho001.synaptik.tensor.shape.Shape`. The first value preserves INT64 lanes exactly; the second holds RGB data normalized by explicit CPU arithmetic.

```java
var input = HostValue.longs(Shape.of(2), 9_007_199_254_740_993L, -7L);
// INT64 [2], exact signed integer lanes; no conversion through double.
var image = HostValue.floats(Shape.of(1, 1, 3), 18f / 255, 52f / 255, 86f / 255);
// FLOAT32 HWC [1,1,3], normalized RGB values chosen explicitly by application preprocessing.
```

Typed `floats`, `doubles`, `ints` and `longs` factories copy source lanes. `copyOf(descriptor, byte[]|MemorySegment)` copies exact native-order raw storage and validates its byte count; BOOL bytes must be 0 or 1. `readFrom(descriptor, source, order)` borrows a stream and reads exactly one value, changing lane byte order but never dtype. These are not approximate numerical-conversion APIs.

`fromNestedArray` supports rectangular primitive arrays; its explicit-dtype overload performs the documented conversions, unlike raw copy. In that import convention `short` carries raw BFLOAT16 bits, `byte` is BOOL truth data and a nonzero byte becomes one. Integer-to-integer conversions do not detour through floating point. Range/linspace/seeded distribution factories construct actual host values, unlike a symbolic tensor initializer. Consult [execution API](../reference/api/index.md) for all host factory parameters and [frontend](../reference/frontend/index.md) for symbolic operations.

Host values/snapshots have a per-value heap-array ceiling of `Integer.MAX_VALUE - 8` bytes; total available heap still matters. That cold-data limit is not a promise that every allowed size is allocatable and does not impose the same ceiling on low-level device APIs.

## Named state is an exact contract

A [state](../appendix/glossary.md#state) declaration is `StateEntry(name, role, descriptor)`. Paths are slash-separated Unicode strings preserved without normalization. Empty paths/segments, `.`/`..` segments, backslashes, controls and malformed UTF-16 reject. `encoder/weight` and `Encoder/weight` differ. Every persisted extent must be static and the dense byte-size product must fit a signed long.

`StateSchema(entries)` copies and sorts by Java `String.compareTo`; duplicate names reject. Schema equality means exact names, roles, dtypes and extents, not matching position, similar numerical contents or equal byte counts. `entries()` is immutable, `indexOf(name)` returns canonical metadata position, and `entry(name)` resolves an exact path.

The three roles convey semantics rather than storage placement:

- `PARAMETER`: declared trainable/model parameter state. Actual optimizer selection is explicit; the role alone does not make every parameter selected.
- `BUFFER`: persistent nonparameter state, such as running statistics or generated optimizer/scaler/schedule slots according to their schema.
- `RNG`: persistent random-generator state used by graph execution. It is distinct from CPU `SampleContext` augmentation coordinates.

Roles do not impose a dtype restriction or decide host versus device allocation. A parameter's role is not interchangeable with a buffer's role even if their descriptors match.

**Host-only excerpt.** Round-trip exact named bytes against a separately declared schema without opening a runtime.

<ApiExample file="DataPersistenceExamples.java" region="stateRoundTrip" />

`StateSnapshot.of(schema, values)` copies a `Map<String,byte[]>`; `copyOf(schema, values)` copies a `Map<String,MemorySegment>`. Both require **exact** key coverage and exact raw lengths. Segment sources must be alive and accessible to the calling thread. Factories retain no caller arrays, arenas, Tensor objects or native allocations. `data(name)` exposes read-only snapshot-owned native-order bytes. `project(schema)` permits an exact declaration subset, sharing only immutable owned bytes; it neither converts values nor invents missing entries.

For a dtype width $w$ bits and extents $d_0,\ldots,d_{r-1}$, dense payload bytes are

$$n = \left(\prod_{i=0}^{r-1} d_i\right)\frac{w}{8}.$$

Here $r$ is rank, each $d_i$ a nonnegative static extent, and $n$ the required raw byte count. The empty product for rank zero is one (a scalar); an extent zero gives an empty payload. BOOL has an eight-bit storage lane and permits only canonical 0/1 bytes. Overflow is rejected rather than wrapped.

## Current device state and replacement

A session owns current runtime state, while its runtime itself is borrowed. Device execution borrows caller inputs; closing a session does not transfer ownership of those inputs/results to it. A checked training transition validates and installs the new state before releasing the previous lease. Host loss readback follows that commit: a later readback failure cannot roll the device update back.

A device-state projection retains independent buffer leases for an exact schema subset; it is not a numerical copy. Host `StateSnapshot.project` similarly shares immutable internal storage, but it is already detached from all native lifetimes. Neither operation is an implicit snapshot of asynchronously changing arbitrary memory. Follow the owning session/runtime access rules.

Model-only initialization creates fresh generated optimizer/scaler state. Full-schema resume supplies those exact current values instead. Restore validates and uploads replacement state before swapping it into the session. Thus three operations with superficially similar weights have different meanings: initialize a model, resume full training state, or reset training state for a new phase. The [persistence guide](persistence.md) chooses the correct boundary.

## Related topics

- [State API reference](../reference/persistence/state.md) and [generated Java API](../reference/api/index.md).
- [Persistence](persistence.md): exact raw bytes and portable programs.
- [Data](data.md): deterministic CPU transforms and batching.
- [Training](training.md), [execution](execution.md), [NN](../reference/nn/index.md).
- [Architecture](../architecture/index.md) and [glossary](../appendix/glossary.md).
