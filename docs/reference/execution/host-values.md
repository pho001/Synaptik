<!-- docusaurus
title: HostValue factories and exact carriers
-->

# HostValue factories and exact carriers

Use `HostValue` to supply concrete bytes to execution or keep a detached result after execution. It owns immutable dense native-order storage; it is not a `Tensor` subclass or a device allocation. Shape is fully static; total storage is at most `Integer.MAX_VALUE - 8` bytes. All explicit shape arguments count logical lanes, including scalar and empty shapes. See [execution ownership](../../guides/execution.md) for resource lifetimes.

<ApiExample file="TrainingExamples.java" region="hostValues" />

## Exact import and export

| API | Every explicit parameter |
| --- | --- |
| `copyOf(descriptor,byte[])` | `descriptor`: concrete dtype/shape and exact expected byte count; `source`: native-order dense bytes copied into owned storage |
| `copyOf(descriptor,MemorySegment)` | Same declaration; `source`: readable segment of exactly that size, copied without retaining its arena |
| `readFrom(descriptor,source,order)` | Concrete declaration; borrowed input stream; byte order of source lanes, converted to native order without changing dtype. Reads exactly one value; truncated/invalid encodings throw `IOException` |
| `floats(shape,float...)` | Explicit shape and exact row-major F32 lanes; no numeric conversion |
| `doubles(shape,double...)` | Shape and exact F64 lanes |
| `ints(shape,int...)` | Shape and exact I32 lanes |
| `longs(shape,long...)` | Shape and exact I64 lanes, including integers not exactly representable in double |
| `fromNestedArray(source)` | Rectangular primitive array, rank at least one; infers carrier semantics described below |
| `fromNestedArray(dataType,source)` | Destination logical dtype and the same source import rules; numeric conversion follows explicit cast rules |
| `stack(values)` | Nonempty equal-descriptor samples; returns copied storage with leading sample-count axis |
| `stack(descriptor,values)` | Cached batch descriptor, exactly prepending sample count to each sample shape; same nonempty samples |

Primitive nested float/double/int/long infer F32/F64/I32/I64. **short means raw BF16**, not signed integer input; byte means BOOL truth values, normalizing nonzero bytes to one; boolean means BOOL. Raw `copyOf` BOOL bytes instead must already be canonical 0 or 1. Empty dimensions are accepted, with unobservable trailing dimensions recorded as zero. Ragged arrays, boxed arrays, Object/char arrays, and null children reject before publication. Destination conversion preserves exact integer carriers before narrowing; it does not route long through double. Integer narrowing retains low bits; floating-to-integer conversion truncates and saturates according to the frontend cast rules.

`descriptor()` returns the immutable logical declaration. `data()` exposes a read-only native-order segment independent of the source/runtime. `toByteArray()` copies bytes; `toFloatArray`, `toDoubleArray`, `toIntArray`, and `toLongArray` copy only the exact matching F32/F64/I32/I64 dtype and reject others rather than converting them.

## Grids

`range(dataType,long start,long end,long step)` emits a rank-one exact signed-long grid $x_i=start+i\,step$ while before the exclusive end. `dataType` must be integral or floating, not BOOL; emitted INT32 values must fit. Start/end define direction; step must be nonzero and point toward a distinct end. Checked count arithmetic handles crossing zero and `Long.MIN_VALUE` steps without wrapping.

`range(dataType,double start,double end,double step)` is floating-only. All bounds/step are finite, with nonzero correctly directed step and distinct bounds. The first sample preserves start, including signed zero; subsequent samples use `Math.fma(i,step,start)`. Endpoints are excluded before destination dtype narrowing, so narrowing can still round a sample to the destination's rounded end. Both overloads reject oversized output instead of truncating.

## Seeded distributions

All random factories take `dataType`, concrete `shape`, and `seed` for a **fresh** `java.util.Random` per call. Repeating identical arguments on the same JDK repeats samples; compatibility with graph RNG bits is not promised. Samples are generated in row-major order. These are CPU preparation factories, not symbolic random nodes.

| Factory | Additional parameters and sampling rules |
| --- | --- |
| `randomNormal(type,shape,seed,mean,std)` | Floating dtype; finite mean; finite nonnegative standard deviation (either signed zero accepted). Calls `nextGaussian` once/lane and evaluates mean + draw * std without fusion |
| `randomUniform(type,shape,seed,min,max)` | Floating dtype; finite strictly ordered bounds. Calls `nextDouble(min,max)` once/lane; low-dtype rounding can reach the rounded upper bound |
| `randomInt(type,shape,seed,min,max)` | I32 or I64; strictly ordered signed bounds, both representable in that carrier including exclusive upper bound. Uses exact bounded `nextInt`/`nextLong`, never floating conversion |
| `randomBernoulli(type,shape,seed,probability)` | Any dtype including BOOL; finite probability in `[0,1]`. Calls `nextDouble` for every lane even at probability zero/one, emitting typed zero/one according to draw < probability |

Normal/uniform floating conversion stores F64 directly, narrows once to F32, follows F64-to-F32-to-BF16 for BF16, and rounds directly from F64 for F16/FP8. Overflow/underflow are retained, not replaced with a fabricated finite value. Scalar and empty shapes are valid, but argument bounds still validate for empty output.

<ApiExample file="TrainingExamples.java" region="seededHostFactories" />

```mermaid
flowchart LR
  A[Primitive source or seeded host samples] --> V[Validate shape, count, carrier]
  V --> C[Explicit dtype conversion if requested]
  C --> H[Owned immutable HostValue]
  H --> U[Explicit runtime upload]
```

## Related topics

[Execution APIs](index.md), [data adapters](sources.md), [frontend dtype/casts](../frontend/index.md), [precision](../../guides/precision.md), [data guide](../../guides/data.md).
