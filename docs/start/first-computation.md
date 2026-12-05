<!-- docusaurus
title: Your first computation
sidebar_position: 3
-->

# Your first computation: describe, compile, execute, read

A Java expression can construct a description of a calculation without immediately performing that calculation. In Synaptik, this is the normal role of [Tensor](../appendix/glossary.md#tensor). Understanding that distinction prevents a common mistake: expecting a symbolic input declaration to already contain a Java array or expecting a shape inspection to read a GPU value.

## Describe values before allocating their numerical storage

The following example uses `Tensor`, `Shape` and `ScalarValue` from `tensor`, `tensor.shape` and `tensor.dtype`. `Shape.of(2, 3)` means two rows and three columns; `ScalarValue.float32(2)` provides both the fill value and its dtype. No hidden variable or initializer supplies the data.

<ApiExample file="GettingStartedExamples.java" region="symbolicReduction" />

Axis indices start at zero. Reducing axis 1 adds the three entries in each row. Keeping that axis leaves a size-one dimension, so the result is a two-dimensional `[2, 1]` Tensor rather than a one-dimensional `[2]` Tensor. The represented sums are six, but the code has not requested native execution or host readback.

See the [frontend catalogue](../reference/frontend/index.md) for reduction overloads, negative axes, dtype admission and shape rules. A shape is a logical description, not a promise that all of its values have been allocated.

## Supply input values and execute a real graph

Now declare an input whose values are supplied separately. We will compute a scalar loss

$$
L(x)=\sum_{i=0}^{2} x_i^2
$$

for $x=(2,-3,4)$. Here $i$ indexes one of the three input entries. The result is $4+9+16=29$. The same captured program will also publish the derivative with respect to $x$, explained in the [next chapter](./first-gradient.md).

The fragment additionally uses `List`, `ByteBuffer` and `ByteOrder` from the JDK, `GraphCapture`/`CaptureRequest` from `graph.capture`, and `Runtimes`/`RuntimeConfiguration` from `runtime`. The shared [example source](../../examples/src/documentation/java/io/github/pho001/synaptik/examples/docs/GettingStartedExamples.java) contains the complete imports without wrapping each fragment in another application.

<ApiExample file="GettingStartedExamples.java" region="executeWithGradient" />

## Follow the boundaries

```mermaid
flowchart TD
    Expression[Typed Tensor expressions] --> Capture[Capture selected outputs and gradients]
    Capture --> Lower[Specialize and lower the logical graph]
    Lower --> Compile[Compile for an explicit runtime target]
    Bytes[Host FLOAT32 input bytes] --> Upload[Upload to a device buffer]
    Compile --> Execute[Execute the compiled function]
    Upload --> Execute
    Execute --> Results[Owned device result buffers]
    Results --> Read[Explicit toHost readback]
    Read --> Java[Java float values]
```

The host byte order is specified because the raw upload ABI expects native-order dense bytes, not a serialized portable checkpoint. The input's descriptor provides its dtype and shape; its bytes provide the actual values. A mismatched buffer is not repaired by silently changing the graph.

`runtime.lower(graph)` prepares the backend program. `runtime.compile(...)` returns a reusable compiled-function lease. `execute(...)` completes synchronously and returns owned device results; it does not automatically materialize every output as a Java array. `toHost()` is the explicit readback requested here.

The `try` block makes ownership visible. Results, input buffers, compiled functions and the runtime are closed in reverse order. Closing a symbolic Tensor is not part of this pattern because Tensor is not the owner of those native resources.

## What to reuse in an application

Do not compile the same static program for every batch. Keep the runtime and compiled function/session alive, supply new inputs and close each result when it is no longer needed. Higher-level [execution sessions](../guides/execution.md) and [training runners](../guides/training.md) organize this lifecycle without adding a second mathematical engine.

## Related topics

- [Your first gradient](./first-gradient.md)
- [Tensors, host values and named state](../guides/tensors-and-state.md)
- [Compilers and backend selection](../backends/index.md)
- [Java API reference](../reference/api/index.md)
