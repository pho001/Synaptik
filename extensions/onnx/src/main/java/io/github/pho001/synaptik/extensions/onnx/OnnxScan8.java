package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Function;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;

final class OnnxScan8 {
    private OnnxScan8() {}

    record Layout(int carries, List<Boolean> reverse) {}

    static Layout layout(Map<String, AttributeProto> attrs, int inputCount, int bodyOutputCount) {
        long count = integerAttribute(attrs.get("num_scan_inputs"), 0);
        require(count > 0 && count < inputCount, "Invalid Scan-8 num_scan_inputs");
        int streams = (int) count;
        int carries = inputCount - 1 - streams;
        require(bodyOutputCount > 0 && bodyOutputCount >= carries, "Scan-8 body has too few outputs");
        var reverse = Arrays.stream(OnnxControl.scanDirections(attrs, "directions", streams)).mapToObj(value -> value != 0).toList();
        return new Layout(carries, reverse);
    }

    static OnnxControl.Result scan(List<Tensor> inputs, Layout layout,
                                   Function<List<TensorDescriptor>, OnnxControl.Body> parse,
                                   Supplier<Tensor> rng, boolean observe) {
        int carries = layout.carries();
        var lengths = inputs.getFirst();
        var values = inputs.subList(1, inputs.size());
        require(values.stream().allMatch(Objects::nonNull), "Scan-8 states and sequences must be named");
        var descriptors = new ArrayList<TensorDescriptor>(values.size());
        for (int i = 0; i < values.size(); i++) {
            var value = values.get(i);
            var shape = value.descriptor().shape();
            int removed = i < carries ? 1 : 2;
            require(shape.isRanked() && shape.rank() >= removed,
                    "Scan-8 states require a batch axis and sequences require batch and time axes");
            descriptors.add(dropAxes(value, removed));
        }
        if (lengths != null) {
            var descriptor = lengths.descriptor();
            require(descriptor.dataType() == DataType.INT64 && descriptor.shape().isRanked() && descriptor.shape().rank() == 1,
                    "Scan-8 sequence_lens must be INT64[B]");
        }
        var body = parse.apply(descriptors);
        var state = body.rng() == null ? Optional.<Tensor>empty() : Optional.of(rng.get());
        var step = state.isEmpty() ? body : body.carryRng(0, 0);
        var formals = new ArrayList<>(step.formals());
        formals.addAll(step.capturedFormals());
        var source = FunctionBody.recomputing(formals, step.outputs());
        var initial = values.subList(0, carries);
        var sequences = values.subList(carries, values.size());
        var prefix = Optional.ofNullable(lengths);
        var outputs = body.runtimeDependent() || state.isPresent()
                ? Scan.applyBatchedRuntime(initial, sequences, body.captures(), prefix, layout.reverse(), source, state)
                : Scan.applyBatched(initial, sequences, body.captures(), prefix, layout.reverse(), source);
        return OnnxControl.separateRng(outputs, state.isEmpty() ? -1 : 0, observe);
    }

    private static TensorDescriptor dropAxes(Tensor tensor, int axes) {
        var descriptor = tensor.descriptor();
        if (axes == 0) return descriptor;
        var shape = descriptor.shape();
        return descriptor.withShape(
                Shape.ofDimensions(shape.dimensions().subList(axes, shape.rank()).toArray(Dimension[]::new)));
    }

}
