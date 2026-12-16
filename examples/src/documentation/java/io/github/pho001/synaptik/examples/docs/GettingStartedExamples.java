package io.github.pho001.synaptik.examples.docs;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;

/** Shared introductory fragments: symbolic construction is distinct from numerical execution. */
public final class GettingStartedExamples {
    private GettingStartedExamples() {}

    public static void symbolicReduction() {
        // @start region="symbolicReduction"
        Shape inputShape = Shape.of(2, 3); // Two rows, three columns.
        ScalarValue fillValue = ScalarValue.float32(2); // Value 2, dtype FLOAT32.
        Tensor x = Tensor.full(inputShape, fillValue);
        // x represents [[2, 2, 2], [2, 2, 2]], shape [2, 3].
        int axis = 1; // Sum the columns within each row.
        boolean keepDimensions = true; // Keep the reduced axis with size 1.
        Tensor rowSums = x.sum(axis, keepDimensions);
        // rowSums represents [[6], [6]], FLOAT32, shape [2, 1].
        // No numerical execution occurred; x remains the original expression.
        // @end region="symbolicReduction"
        if (!rowSums.descriptor().shape().equals(Shape.of(2, 1)))
            throw new AssertionError("Reduction retained the wrong axis");
    }

    public static void executeWithGradient() {
        // @start region="executeWithGradient"
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(3));
        // x declares three input values. It does not own their numerical storage.
        Tensor loss = x.mul(x).sum(); // L = sum(x_i * x_i), a scalar expression.
        var request = CaptureRequest.withGradients(List.of(loss), loss, List.of(x))
                .withInputs(List.of(x)); // Fix the physical input order explicitly.
        var graph = GraphCapture.capture(request);

        var host = ByteBuffer.allocate(3 * Float.BYTES).order(ByteOrder.nativeOrder());
        host.putFloat(2).putFloat(-3).putFloat(4);
        // Host bytes now contain FLOAT32 [2, -3, 4].
        var configuration = RuntimeConfiguration.cpu("xla"); // Explicit provider and target.
        float value;
        float[] gradient = new float[3];
        try (var runtime = Runtimes.open(configuration);
             var function = runtime.compile(StableHloLowering.lower(
                     graph, ShapeBindings.empty(), runtime.device().target(), TraceContext.disabled()));
             var input = runtime.upload(x.descriptor(), host.array());
             var result = function.execute(List.of(input))) {
            // Execution has completed. The result still owns device buffers, not Java arrays.
            value = ByteBuffer.wrap(result.forwardOutputs().getFirst().toHost())
                    .order(ByteOrder.nativeOrder()).getFloat();
            ByteBuffer.wrap(result.gradient(0, 0).toHost()).order(ByteOrder.nativeOrder())
                    .asFloatBuffer().get(gradient);
            // value = 29: 2^2 + (-3)^2 + 4^2.
            // gradient = [4, -6, 8]: dL/dx_i = 2*x_i. Input values are unchanged.
        }
        // @end region="executeWithGradient"
        if (Math.abs(value - 29) > 1e-5f || !Arrays.equals(gradient, new float[]{4, -6, 8}))
            throw new AssertionError("Unexpected forward or gradient values");
    }

    public static void symbolicModel() {
        // @start region="symbolicModel"
        Model model = Model.builder()
                .input(DataType.FLOAT32, 2, 3) // A batch of 2 examples, each with 3 features.
                .linear(4) // Four output features; declares a weight and bias.
                .relu() // Keep positive activations; replace negative activations with zero.
                .linear(1) // One output feature per example.
                .build();
        // model.outputDescriptor() has FLOAT32 shape [2, 1].
        // Parameters are named declarations, not initialized physical arrays.
        // Forward execution and parameter initialization are separate operations.
        // @end region="symbolicModel"
        if (!model.outputDescriptor().shape().equals(Shape.of(2, 1)) || model.parameters().size() != 4)
            throw new AssertionError("Unexpected model output or parameter declarations");
    }

    /** Executes the examples and checks actual results, not just successful construction. */
    public static void verify() {
        symbolicReduction();
        symbolicModel();
        executeWithGradient();
    }
}
