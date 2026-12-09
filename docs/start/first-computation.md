<!-- docusaurus
title: Your first computation
sidebar_position: 3
-->

# Your first computation: describe, compile, execute, read

Describe a sum of squares, supply three numbers and read back `29.0` from Java. The key distinction: a [Tensor](../appendix/glossary.md#tensor) describes a value. Declaring an input does not attach a Java array, and inspecting its shape does not read a device value.

## Describe values before allocating their numerical storage

**Symbolic example.** `Tensor`, `Shape` and `ScalarValue` come from `tensor`, `tensor.shape` and `tensor.dtype`. Fill a `[2, 3]` matrix with FLOAT32 twos and sum each row. The expression represents `[[6], [6]]` with shape `[2, 1]`; it does not allocate or read back device values.

<ApiExample file="GettingStartedExamples.java" region="symbolicReduction" />

Axes start at zero, so axis 1 is the column axis. Keeping it after reduction leaves a size-one dimension: `[2, 1]` rather than `[2]`.

See the [frontend catalogue](../reference/frontend/index.md) for reduction overloads, negative axes, dtype admission and shape rules. A shape is a logical description, not a promise that all of its values have been allocated.

## Supply input values and execute a real graph

**Runnable program.** [Install the SDK](./install-sdk.md) and a CPU backend, then save this as `FirstComputation.java`. Enable JVM native access and use `"iree"` instead of `"xla"` if you installed IREE. The program binds `[2, -3, 4]` to `x` and prints `29.0`.

```java
import java.util.Map;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

public class FirstComputation {
    public static void main(String[] args) {
        var shape = Shape.of(3);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var sumOfSquares = x.mul(x).sum();
        var values = HostValue.floats(shape, 2, -3, 4);

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var result = Execution.on(runtime).compute(sumOfSquares, Map.of(x, values));
            System.out.println(result.toFloatArray()[0]); // 29.0
        }
    }
}
```

`x` declares the input, `values` contains its data and `compute` evaluates the expression. The scalar is $2^2+(-3)^2+4^2=29$. For the derivative, see [Your first gradient](./first-gradient.md).

## What `compute` does for this one-shot call

```mermaid
flowchart TD
    Expression[Typed Tensor expressions] --> Capture[Capture selected output]
    Capture --> Lower[Specialize and lower the logical graph]
    Lower --> Compile[Compile for an explicit runtime target]
    Bytes[Host FLOAT32 input bytes] --> Upload[Upload to a device buffer]
    Compile --> Execute[Execute the compiled function]
    Upload --> Execute
    Execute --> Results[Owned device result buffers]
    Results --> Read[Explicit toHost readback]
    Read --> Java[Java float values]
```

`compute` handles capture, compilation, upload and readback for you. It closes the temporary native resources and returns a detached `HostValue`. The `try` block closes the runtime you opened. For explicit control over buffers and reusable compiled code, see the [execution guide](../guides/execution.md).

## What to reuse in an application

Do not compile the same static program for every batch. Keep the runtime and compiled function/session alive, supply new inputs and close each result when it is no longer needed. Higher-level [execution sessions](../guides/execution.md) and [training runners](../guides/training.md) organize this lifecycle without adding a second mathematical engine.

## Related topics

- [Your first gradient](./first-gradient.md)
- [Tensors, host values and named state](../guides/tensors-and-state.md)
- [Compilers and backend selection](../backends/index.md)
- [Java API reference](../reference/api/index.md)
