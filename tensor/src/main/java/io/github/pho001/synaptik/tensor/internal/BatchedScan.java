package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.ops.EncodedOps;
import io.github.pho001.synaptik.tensor.ops.IfOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;

/** Batch-major scan with a lazy, differentiable valid-prefix guard around each step. */
public final class BatchedScan {
    private BatchedScan() {}

    public static List<Tensor> fixed(List<Tensor> states, List<Tensor> streams, List<Tensor> invariants,
                                    Tensor lengths, List<Boolean> reverse, FunctionBody body) {
        var domain = validate(states, streams, invariants, lengths, reverse, body, null);
        states = domain.states();
        streams = domain.streams();
        lengths = domain.lengths();
        int carries = states.size(), values = carries + streams.size();
        var batchStreams = new ArrayList<Tensor>(values + 1);
        batchStreams.addAll(states);
        var batchCaptures = new ArrayList<>(invariants);
        Tensor positions = null;
        if (lengths != null || reverse.contains(true)) {
            var limit = RuntimeShapeOps.extent(streams.getFirst(), 1);
            var valid = lengths == null ? limit.expand(Shape.ofDimensions(domain.batch())) : checked(lengths, limit);
            // Reverse each valid prefix before the time scan; the same operation is its adjoint.
            for (int i = 0; i < streams.size(); i++) {
                var stream = streams.get(i);
                batchStreams.add(reverse.get(i) ? new TensorProducer(new IndexOperation.ReverseSequence(0, 1),
                        List.of(stream, valid)).output(0) : stream);
            }
            if (lengths != null) {
                var coordinates = Tensor.iota(Shape.ofDimensions(domain.time()), 0, DataType.INT64);
                positions = Tensor.input(coordinates.descriptor());
                batchCaptures.add(coordinates);
                batchStreams.add(valid);
            }
        } else {
            batchStreams.addAll(streams);
        }
        var rows = axisFormals(batchStreams);
        var rowInvariants = new ArrayList<>(formals(invariants));
        var initial = rows.subList(0, carries);
        var rowStreams = rows.subList(carries, values);
        List<Tensor> row;
        if (positions == null) {
            row = fixedTime(initial, rowStreams, rowInvariants, body.formals().subList(0, values),
                    body.formals().subList(values, body.formals().size()), body.outputs());
        } else {
            row = fixedMaskedTime(initial, rowStreams, rowInvariants, positions, rows.getLast(), body);
            rowInvariants.add(positions);
        }
        return domain.publish(Scan.apply(List.of(), batchStreams, batchCaptures,
                new ScanBody(List.of(), rows, rowInvariants, List.of(), row), false).outputs());
    }

    private static List<Tensor> fixedMaskedTime(List<Tensor> initial, List<Tensor> streams, List<Tensor> invariants,
                                               Tensor positions, Tensor length, FunctionBody body) {
        var sequences = new ArrayList<>(streams);
        sequences.add(positions);
        var captures = new ArrayList<>(invariants);
        captures.add(length);
        var stepFormals = new ArrayList<>(formals(initial));
        stepFormals.addAll(axisFormals(streams));
        var blockInvariants = new ArrayList<>(formals(invariants));
        var arguments = new ArrayList<>(stepFormals);
        arguments.addAll(blockInvariants);
        var position = Tensor.input(DataType.INT64, Shape.scalar());
        var validLength = Tensor.input(length.descriptor());
        stepFormals.add(position);
        blockInvariants.add(validLength);
        var inactive = formals(arguments);
        int carries = initial.size();
        var pad = new ArrayList<>(inactive.subList(0, carries));
        for (var type : body.outputDescriptors().subList(carries, body.outputs().size())) pad.add(zero(type));
        var outputs = IfOps.apply(position.lessThan(validLength), arguments, body, FunctionBody.recomputing(inactive, pad));
        return fixedTime(initial, sequences, captures, stepFormals, blockInvariants, outputs);
    }

    private static List<Tensor> fixedTime(List<Tensor> initial, List<Tensor> streams, List<Tensor> invariants,
                                         List<Tensor> formals, List<Tensor> captureFormals, List<Tensor> outputs) {
        int carries = initial.size();
        var step = new ScanBody(formals.subList(0, carries), formals.subList(carries, formals.size()), captureFormals,
                outputs.subList(0, carries), outputs.subList(carries, outputs.size()));
        var result = Scan.apply(initial, streams, invariants, step, false);
        var values = new ArrayList<>(result.finalCarry());
        values.addAll(result.outputs());
        return values;
    }

    private record Domain(Dimension batch, Dimension time, int rng, List<Tensor> states,
                          List<Tensor> streams, Tensor lengths, Tensor checked) {
        List<Tensor> publish(List<Tensor> results) {
            if (checked == null) return results;
            return results.stream().map(value -> ExtentChecks.checkedView(value, value.descriptor().shape(),
                    RuntimeShapeOps.shape(value), checked)).toList();
        }
    }

    private static Domain validate(List<Tensor> states, List<Tensor> streams, List<Tensor> invariants, Tensor lengths,
                                   List<Boolean> reverse, FunctionBody body, Tensor randomState) {
        if (streams.isEmpty() || streams.size() != reverse.size())
            throw new IllegalArgumentException("Batched scan requires at least one stream and one direction per stream");
        var shape = streams.getFirst().descriptor().shape();
        if (!shape.isRanked() || shape.rank() < 2)
            throw new IllegalArgumentException("Batched scan streams require batch and time axes");
        var batch = shape.dimension(0);
        var time = shape.dimension(1);
        int rng = randomState == null ? 0 : 1, carries = states.size() + rng;
        var expected = new ArrayList<TensorDescriptor>();
        if (randomState != null) {
            var type = new TensorDescriptor(DataType.INT64, Shape.of(2));
            if (!type.equals(randomState.descriptor())) throw new IllegalArgumentException("Batched scan RNG must be INT64[2]");
            expected.add(type);
        }
        for (var state : states) expected.add(sample(state, 1));
        for (var stream : streams) expected.add(sample(stream, 2));
        for (var value : invariants) expected.add(value.descriptor());
        if (!expected.equals(body.inputDescriptors()) || body.outputs().size() < carries || body.outputs().size() == rng)
            throw new IllegalArgumentException("Batched scan body inputs or output arity do not match its operands");
        for (int i = 0; i < carries; i++) if (!expected.get(i).equals(body.outputDescriptors().get(i)))
            throw new IllegalArgumentException("Batched scan carries must keep their descriptors");
        for (int i = carries; i < body.outputs().size(); i++) if (!body.outputDescriptors().get(i).shape().isRanked())
            throw new IllegalArgumentException("Batched scan emissions must have known rank");
        if (lengths != null && (lengths.descriptor().dataType() != DataType.INT64 || lengths.descriptor().hasLogicalFormat()
                || !lengths.descriptor().shape().isRanked() || lengths.descriptor().shape().rank() != 1))
            throw new IllegalArgumentException("Batched scan lengths must be INT64[B]");

        if (aligned(states, batch, null) && aligned(streams, batch, time)
                && (lengths == null || batch.equals(lengths.descriptor().shape().dimension(0))))
            return new Domain(batch, time, rng, states, streams, lengths, null);

        var checks = new ExtentChecks(Dimension::equals);
        var first = streams.getFirst();
        var batchSize = RuntimeShapeOps.extent(first, 0);
        var timeSize = RuntimeShapeOps.extent(first, 1);
        var alignedStates = states.stream().map(value -> align(value, batch, batchSize, null, null, checks)).toList();
        var alignedStreams = streams.stream().map(value -> align(value, batch, batchSize, time, timeSize, checks)).toList();
        var alignedLengths = lengths == null ? null : align(lengths, batch, batchSize, null, null, checks);
        return new Domain(batch, time, rng, alignedStates, alignedStreams, alignedLengths, checks.checkedZero());
    }

    private static Tensor checked(Tensor lengths, Tensor limit) {
        // Use checked indexing so a standard writer can preserve rejection without a custom assertion.
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var invalid = lengths.lessThan(zero).logicalOr(lengths.greaterThan(limit));
        return lengths.add(ExtentChecks.checkedIndexZero(invalid));
    }

    public static List<Tensor> runtime(List<Tensor> states, List<Tensor> streams, List<Tensor> invariants,
                                       Tensor lengths, List<Boolean> reverse, FunctionBody body, Tensor randomState) {
        var domain = validate(states, streams, invariants, lengths, reverse, body, randomState);
        states = domain.states();
        streams = domain.streams();
        lengths = domain.lengths();

        var first = streams.getFirst();
        var captures = new ArrayList<Tensor>(states.size() + streams.size() + invariants.size() + 1);
        captures.addAll(states);
        captures.addAll(streams);
        int valueCount = captures.size();
        if (lengths != null) captures.add(checked(lengths, RuntimeShapeOps.extent(first, 1)));
        captures.addAll(invariants);
        var rowIndex = Tensor.input(DataType.INT64, Shape.scalar());
        var rowCondition = Tensor.input(DataType.BOOL, Shape.scalar());
        var rowFormals = new ArrayList<>(List.of(rowIndex, rowCondition));
        var rngInitial = randomState == null ? List.<Tensor>of() : List.of(randomState);
        var stateFormals = formals(rngInitial);
        rowFormals.addAll(stateFormals);
        var locals = formals(captures);
        rowFormals.addAll(locals);

        var initial = new ArrayList<>(stateFormals);
        for (int i = 0; i < states.size(); i++) initial.add(locals.get(i).gather(rowIndex, 0));
        var rowStreams = locals.subList(states.size(), valueCount).stream().map(value -> value.gather(rowIndex, 0)).toList();
        var rowLength = lengths == null ? null : locals.get(valueCount).gather(rowIndex, 0);
        var row = time(initial, rowStreams, locals.subList(valueCount + (lengths == null ? 0 : 1), locals.size()),
                rowLength, body, reverse);
        var step = new ArrayList<>(List.of(rowCondition));
        step.addAll(row);
        // Check before entering any row, even if only the next RNG is live.
        // The cursor stays a direct loop carry, not an ordinary tensor operand.
        var rowLimit = RuntimeShapeOps.extent(first, 0);
        if (domain.checked() != null) rowLimit = rowLimit.add(domain.checked());
        var results = new ArrayList<>(RuntimeControlOps.loop(rowLimit, flag(), rngInitial, captures,
                FunctionBody.recomputing(rowFormals, step), true, false));
        for (int i = domain.rng(); i < results.size(); i++)
            results.set(i, results.get(i).reshape(prepend(domain.batch(), row.get(i).descriptor().shape())));
        return List.copyOf(results);
    }

    private static List<Tensor> time(List<Tensor> initial, List<Tensor> streams, List<Tensor> captures,
                                     Tensor length, FunctionBody body, List<Boolean> reverse) {
        int carries = initial.size();
        var first = streams.getFirst();
        var limit = RuntimeShapeOps.extent(first, 0);
        var time = first.descriptor().shape().dimension(0);
        var operands = new ArrayList<>(streams);
        operands.addAll(captures);
        operands.add(length == null ? limit : length);
        var index = Tensor.input(limit.descriptor());
        var condition = Tensor.input(DataType.BOOL, Shape.scalar());
        var arguments = new ArrayList<>(List.of(index));
        arguments.addAll(body.formals().subList(0, carries));
        arguments.addAll(formals(operands));
        var stepFormals = new ArrayList<>(arguments);
        stepFormals.add(1, condition);
        List<Tensor> outputs;
        if (length == null) outputs = step(body, arguments, carries, reverse);
        else {
            var active = formals(arguments);
            var inactive = formals(arguments);
            var pad = new ArrayList<>(inactive.subList(1, 1 + carries));
            for (var type : body.outputDescriptors().subList(carries, body.outputs().size())) pad.add(zero(type));
            outputs = RuntimeControlOps.conditional(index.lessThan(arguments.getLast()), arguments,
                    FunctionBody.recomputing(active, step(body, active, carries, reverse)),
                    FunctionBody.recomputing(inactive, pad));
        }
        var next = new ArrayList<>(List.of(condition));
        next.addAll(outputs);
        var value = RuntimeControlOps.loop(limit, flag(), initial, operands,
                FunctionBody.recomputing(stepFormals, next), true, false);
        var result = new ArrayList<>(value.subList(0, carries));
        for (int i = carries; i < value.size(); i++)
            result.add(value.get(i).reshape(prepend(time, body.outputDescriptors().get(i).shape())));
        return result;
    }

    private static List<Tensor> step(FunctionBody body, List<Tensor> arguments, int carries, List<Boolean> reverse) {
        var inputs = new ArrayList<>(arguments.subList(1, 1 + carries));
        var index = arguments.getFirst();
        Tensor reversed = null;
        for (int i = 0; i < reverse.size(); i++) {
            boolean backwards = reverse.get(i);
            if (backwards && reversed == null) reversed = arguments.getLast().sub(ScalarValue.int64(1)).sub(index);
            inputs.add(arguments.get(1 + carries + i).gather(backwards ? reversed : index, 0));
        }
        inputs.addAll(arguments.subList(1 + carries + reverse.size(), arguments.size() - 1));
        return TensorExpressions.inline(body, inputs);
    }

    private static TensorDescriptor sample(Tensor value, int axes) {
        var shape = value.descriptor().shape();
        if (!shape.isRanked() || shape.rank() < axes)
            throw new IllegalArgumentException("Batched scan states require a batch axis and streams require batch and time axes");
        return dropAxes(value, axes);
    }

    private static boolean aligned(List<Tensor> values, Dimension batch, Dimension time) {
        return values.stream().allMatch(value -> aligned(value.descriptor().shape(), batch, time));
    }

    private static boolean aligned(Shape shape, Dimension batch, Dimension time) {
        return batch.equals(shape.dimension(0)) && (time == null || time.equals(shape.dimension(1)));
    }

    private static Tensor align(Tensor value, Dimension batch, Tensor batchSize, Dimension time, Tensor timeSize,
                                ExtentChecks checks) {
        var shape = value.descriptor().shape();
        if (aligned(shape, batch, time)) return value;
        var dimensions = shape.dimensions().toArray(Dimension[]::new);
        var message = "Batched scan batch and time axes must match";
        checks.match(value, 0, batch, batchSize, message);
        dimensions[0] = batch;
        int start = 1;
        var leading = batchSize.expandDims(0);
        if (time != null) {
            checks.match(value, 1, time, timeSize, message);
            dimensions[1] = time;
            leading = Tensor.stack(0, batchSize, timeSize);
            start++;
        }
        var sizes = start == shape.rank() ? leading
                : Tensor.concat(0, leading, RuntimeShapeOps.shape(value, start, shape.rank()));
        return ExtentChecks.checkedView(value, Shape.ofDimensions(dimensions), sizes, null);
    }

    private static List<Tensor> axisFormals(List<Tensor> operands) {
        return operands.stream().map(value -> Tensor.input(dropAxes(value, 1))).toList();
    }

    private static TensorDescriptor dropAxes(Tensor value, int axes) {
        var shape = value.descriptor().shape();
        return value.descriptor().withShape(Shape.ofDimensions(
                shape.dimensions().subList(axes, shape.rank()).toArray(Dimension[]::new)));
    }

    private static Shape prepend(Dimension leading, Shape shape) {
        var axes = new Dimension[shape.rank() + 1];
        axes[0] = leading;
        for (int i = 0; i < shape.rank(); i++) axes[i + 1] = shape.dimension(i);
        return Shape.ofDimensions(axes);
    }

    private static List<Tensor> formals(List<Tensor> operands) {
        return operands.stream().map(value -> Tensor.input(value.descriptor())).toList();
    }

    private static Tensor flag() { return Tensor.scalar(ScalarValue.bool(true)); }

    private static Tensor zero(TensorDescriptor type) {
        var fill = Tensor.full(type.shape(), ScalarValue.zero(type.dataType()));
        if (type.encodedDataType().isPresent())
            return EncodedOps.cast(fill, type.encodedDataType().orElseThrow(), null, true, CastRounding.UP);
        if (type.narrowInteger().isPresent())
            return new TensorProducer(new IndexOperation.NarrowIntegerCast(type.narrowInteger().orElseThrow()), List.of(fill)).output(0);
        return fill;
    }
}
