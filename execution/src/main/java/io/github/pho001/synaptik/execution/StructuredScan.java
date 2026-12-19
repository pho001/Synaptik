package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.StructuredExecution.Frame;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Function;

import static io.github.pho001.synaptik.execution.StructuredExecution.host;
import static io.github.pho001.synaptik.execution.StructuredExecution.slotShape;
import static io.github.pho001.synaptik.execution.StructuredExecution.type;
import static io.github.pho001.synaptik.execution.StructuredNumericalValues.axis;
import static io.github.pho001.synaptik.execution.StructuredNumericalValues.view;

/** Copies only the input slices a region consumes and writes emissions directly to their final layout. */
final class StructuredScan {
    private StructuredScan() {}

    static void run(Scan scan, Frame frame, Function<List<Object>, Frame> evaluate) {
        var inputs = frame.slots(scan.inputs());
        int states = scan.carried(), streams = scan.inputAxes().size(), emissions = scan.outputAxes().size();
        boolean batched = scan.batched();
        int batch = batched ? Math.toIntExact(batchExtent(slotShape(inputs.get(states)))) : 1;
        var source = new Slice[inputs.size()];
        var members = new Shape[inputs.size()];
        for (int i = 0; i < inputs.size(); i++) {
            var input = inputs.get(i);
            if (batched || i >= states) {
                int along = i < states ? 0 : scan.inputAxes().get(i - states);
                source[i] = new Slice(input, along, batched && i >= states);
                members[i] = source[i].member;
            } else members[i] = slotShape(input);
            require(!batched || batchExtent(slotShape(input)) == batch, "Scan batch extents differ");
        }
        int time = Math.toIntExact(source[states].extent);
        for (int i = 0; i < streams; i++) require(source[states + i].extent == time, "Scan input time extents differ");
        var limits = scan.lengths().map(name -> StructuredNumericalValues.integers(frame.get(name), true, "Scan-8 sequence lengths"))
                .orElse(null);
        require(limits == null || limits.shape().equals(Shape.of(batch)), "Scan-8 sequence lengths must be INT64[B]");
        boolean padded = false;
        if (limits != null) for (int row = 0; row < batch; row++) {
            long limit = limits.at(row);
            require(limit >= 0 && limit <= time, "Scan-8 sequence length is outside the time extent");
            padded |= limit < time;
        }
        var arguments = new Object[inputs.size()];
        var initialTypes = new ValueType[states];
        var actual = Arrays.asList(arguments);
        var output = new Emission[emissions];
        for (int i = 0; i < emissions; i++)
            if (scan.outputs().get(states + i).type() instanceof ValueType.Sequence sequence)
                output[i] = new SequenceEmission(sequence);
        var finalStates = batched && batch > 0 ? new Output[states] : null;
        var body = scan.body();
        // Keep only the current carries alive between invocations of the body.
        try (var carries = new Frame(null)) {
            for (int row = 0; row < batch; row++) {
                for (int i = 0; i < states; i++) {
                    var initial = batched ? source[i].read(0, row) : inputs.get(i);
                    carries.bind(body.inputs().get(i).name(), initial);
                    arguments[i] = initial;
                    initialTypes[i] = type(initial);
                }
                int limit = limits == null ? time : (int) limits.at(row);
                for (int step = 0; step < limit; step++) {
                    for (int i = 0; i < streams; i++) {
                        int at = scan.reverseInputs().get(i) ? limit - 1 - step : step;
                        arguments[states + i] = source[states + i].read(row, at);
                    }
                    try (var values = evaluate.apply(actual)) {
                        for (int s = 0; s < states; s++) {
                            var next = values.result(body.outputs().get(s));
                            require(initialTypes[s].equals(type(next)), "Scan carried tensor changed dtype or shape");
                            carries.bind(body.inputs().get(s).name(), next);
                            arguments[s] = next;
                        }
                        for (int i = 0; i < emissions; i++) {
                            var value = values.result(body.outputs().get(states + i));
                            if (output[i] == null) output[i] = Output.emission(type(value), slotShape(value), scan.outputAxes().get(i),
                                    batched, batch, time, padded);
                            int at = scan.reverseOutputs().get(i) ? time - 1 - step : step;
                            output[i].put(value, row, at);
                        }
                    }
                }
                if (finalStates != null) for (int s = 0; s < states; s++) {
                    var value = arguments[s];
                    if (finalStates[s] == null) finalStates[s] = new Output(type(value), members[s], 0, batch, 1, false, false);
                    finalStates[s].put(value, 0, row);
                }
            }
            var result = new ArrayList<Object>(scan.outputs().size());
            for (int s = 0; s < states; s++) result.add(finalStates == null
                    ? batched ? inputs.get(s) : arguments[s] : finalStates[s].finish());
            for (int i = 0; i < emissions; i++) {
                if (output[i] == null) {
                    int index = states + i;
                    var member = emptyMember(scan, index, scan.outputAxes().get(i), members, frame);
                    output[i] = Output.emission(body.outputs().get(index).type(), member, scan.outputAxes().get(i),
                            batched, batch, time, padded);
                }
                result.add(output[i].finish());
            }
            frame.publish(scan.outputs(), result);
        }
    }

    private static Shape emptyMember(Scan scan, int index, int along, Shape[] members, Frame frame) {
        var port = scan.body().outputs().get(index);
        var declared = declaredShape(scan.outputs().get(index).type());
        Shape fromResult = declared.isRanked() ? remove(declared, axis(along, declared.rank(), "Scan output"), scan.batched()) : declared;
        if (fromResult.isFullyStatic()) return fromResult;
        var fromBody = declaredShape(port.type());
        if (fromBody.isFullyStatic()) return fromBody;

        var body = scan.body();
        String name = port.name();
        boolean local = false;
        for (var step : body.steps().reversed()) {
            if (step instanceof Builtin builtin && builtin.kind() == Kind.IDENTITY && builtin.outputs().getFirst().name().equals(name)) {
                name = builtin.inputs().getFirst();
                continue;
            }
            for (var produced : step.outputs()) if (produced.name().equals(name)) {
                local = true;
                if (!fromBody.isRanked()) fromBody = declaredShape(produced.type());
                break;
            }
            if (local) break;
        }
        if (fromBody.isFullyStatic()) return fromBody;
        if (!local) {
            for (int i = 0; i < members.length; i++) if (body.inputs().get(i).name().equals(name)) return members[i];
            var captured = frame.findSlot(name);
            if (captured != null) return slotShape(captured);
        }
        try {
            var formals = new ArrayList<TensorDescriptor>(members.length);
            var actual = new ArrayList<TensorDescriptor>(members.length);
            for (int i = 0; i < members.length; i++) {
                formals.add(new TensorDescriptor(DataType.INT64, declaredShape(body.inputs().get(i).type())));
                actual.add(new TensorDescriptor(DataType.INT64, members[i]));
            }
            var bindings = ShapeBindings.infer(formals, actual, ShapeBindings.empty());
            var output = fromBody.isRanked() ? fromBody : fromResult;
            var shapeGraph = GraphCapture.capture(CaptureRequest.forward(List.of(Tensor.input(DataType.INT64, output))));
            var resolved = GraphSpecializer.specialize(shapeGraph, bindings);
            return resolved.graph().value(resolved.forwardOutputs().getFirst()).descriptor().shape();
        } catch (IllegalArgumentException | IllegalStateException failure) {
            throw new IllegalArgumentException("Cannot infer the shape of empty Scan emission " + port.name(), failure);
        }
    }

    private static Shape declaredShape(ValueType type) {
        return switch (type) {
            case ValueType.Tensor tensor -> tensor.descriptor().shape();
            case ValueType.Text text -> text.shape();
            case ValueType.Complex complex -> complex.shape();
            default -> throw new IllegalArgumentException("Scan requires dense tensors");
        };
    }

    private static Shape remove(Shape shape, int axis, boolean batched) {
        var dims = new Dimension[shape.rank() - (batched ? 2 : 1)];
        int out = 0;
        for (int i = batched ? 1 : 0; i < shape.rank(); i++) if (i != axis) dims[out++] = shape.dimension(i);
        return Shape.ofDimensions(dims);
    }

    private static long batchExtent(Shape shape) {
        require(shape.rank() >= 1, "Scan-8 values require a batch axis");
        return ((StaticDimension) shape.dimension(0)).size();
    }

    private static long product(long[] dims, int from, int to) {
        long count = 1;
        for (int i = from; i < to; i++) count = Math.multiplyExact(count, dims[i]);
        return count;
    }

    private static final class Slice {
        private final Object input;
        private final Shape member;
        private final long elements;
        private final long extent;
        private final long count;
        private final long inner;

        Slice(Object input, int along, boolean batched) {
            this.input = input;
            var source = slotShape(input);
            elements = source.elementCount();
            int axis = axis(along, source.rank(), "Scan input");
            require(!batched || axis != 0, "Scan-8 time axis cannot be the batch axis");
            this.member = remove(source, axis, batched);
            var dims = source.toLongArray();
            extent = dims[axis];
            count = member.elementCount();
            inner = count == 0 || elements == 0 ? 0 : product(dims, axis + 1, dims.length);
        }

        Value read(int batch, int position) {
            if (count == 0) return new StructuredNumericalValues.Remap(type(input), member).finish();
            var value = host(input);
            if (extent == 1 && batch == 0 && elements == count) return view(value, member);
            var slice = new StructuredNumericalValues.Remap(value, member);
            int chunk = Math.toIntExact(inner);
            int row = Math.toIntExact(extent * chunk);
            int start = Math.toIntExact(batch * (extent * count) + (long) position * chunk);
            for (int at = 0; at < count; at += chunk, start += row) slice.copy(value, start, at, chunk);
            return slice.finish();
        }
    }

    private interface Emission {
        void put(Object input, int batch, int step);
        Value finish();
    }

    private static final class SequenceEmission implements Emission {
        private final ValueType.Sequence type;
        private final List<Value> elements = new ArrayList<>();

        SequenceEmission(ValueType.Sequence type) { this.type = type; }

        @Override public void put(Object input, int batch, int step) { elements.add(host(input)); }

        @Override public Value finish() { return SequenceValue.of(type.element(), elements); }
    }

    private static final class Output implements Emission {
        private final ValueType type;
        private final Shape member;
        private final StructuredNumericalValues.Remap values;
        private final int time;
        private final int count;
        private final int chunk;

        static Output emission(ValueType type, Shape member, int along, boolean batched, int batch, int time, boolean padded) {
            return new Output(type, member, batched ? 0 : along, time, batch, batched, padded);
        }

        Output(ValueType type, Shape member, int along, int time, int batch, boolean batched, boolean padded) {
            this.type = type;
            this.member = member;
            this.time = time;
            require(member.isFullyStatic(), "Scan emission shape is not concrete");
            var element = member.toLongArray();
            int axis = axis(along, element.length + 1, "Scan output");
            int prefix = batched ? 1 : 0;
            var dims = new long[element.length + 1 + prefix];
            if (batched) dims[0] = batch;
            dims[prefix + axis] = time;
            System.arraycopy(element, 0, dims, prefix, axis);
            System.arraycopy(element, axis, dims, prefix + axis + 1, element.length - axis);
            values = new StructuredNumericalValues.Remap(type, Shape.of(dims));
            count = values.count() == 0 ? 0 : Math.toIntExact(member.elementCount());
            chunk = count == 0 ? 0 : Math.toIntExact(product(element, axis, element.length));
            if (padded && values.count() != 0) {
                require(!(type instanceof ValueType.Tensor tensor)
                        || tensor.descriptor().encodedDataType().orElse(null) != EncodedDataType.FLOAT8E8M0,
                        "Scan-8 padding is not defined for FLOAT8E8M0");
                values.initializeZeros();
            }
        }

        @Override public void put(Object input, int batch, int step) {
            require(type.accepts(type(input)) && member.equals(slotShape(input)), "Scan emission changed dtype or shape");
            if (count == 0) return;
            var value = host(input);
            int row = time * chunk;
            int target = batch * time * count + step * chunk;
            for (int from = 0; from < count; from += chunk, target += row) values.copy(value, from, target, chunk);
        }

        @Override public Value finish() { return values.finish(); }
    }

    private static void require(boolean valid, String message) {
        if (!valid) throw new IllegalArgumentException(message);
    }
}
