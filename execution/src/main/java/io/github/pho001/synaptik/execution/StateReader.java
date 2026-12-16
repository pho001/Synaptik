package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.runtime.CompiledFunction;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import java.lang.foreign.MemorySegment;
import java.util.List;

/** Owner-confined single-entry compiled-reader cache; offsets are runtime inputs, not code. */
final class StateReader implements AutoCloseable {
    private CompiledFunction function;

    HostValue read(DeviceRuntime runtime, DeviceBuffer source, long offset, int count, TraceContext trace) {
        var output = source.descriptor().withShape(Shape.of(count));
        if (offset == 0 && count == source.descriptor().shape().elementCount()) {
            return HostValue.adopt(output, source.toHost());
        }
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(count));
        if (function != null && (!function.module().inputs().equals(List.of(source.descriptor(), indices))
                || !function.device().equals(source.device()))) {
            close();
        }
        if (function == null) {
            Tensor data = Tensor.input(source.descriptor());
            Tensor index = Tensor.input(indices);
            Tensor selected = data.reshape(Shape.of(source.descriptor().shape().elementCount())).gather(index, 0);
            var captured = GraphCapture.capture(CaptureRequest.forward(List.of(selected))
                    .withInputs(List.of(data, index)), trace);
            var device = source.device();
            var module = StableHloLowering.lower(captured, ShapeBindings.empty(), device.target(), trace);
            function = runtime.compile(module, device);
        }
        long[] positions = new long[count];
        for (int i = 0; i < count; i++) positions[i] = offset + i;
        try (var index = runtime.upload(source.device(), indices, MemorySegment.ofArray(positions));
             var result = function.execute(List.of(source, index))) {
            return HostValue.adopt(output, result.forwardOutputs().getFirst().toHost());
        }
    }

    /**
     * Releases owned resources idempotently without closing borrowed runtime/data owners; an active runner must first stop and join.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     */
    @Override public void close() {
        CompiledFunction previous = function;
        function = null;
        if (previous != null) previous.close();
    }
}
