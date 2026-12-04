package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.EncodedOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Supplier;

/** Standard composition of batch rows, optionally carrying one explicit cursor between rows. */
final class StructuredBatchScan {
    private StructuredBatchScan() {}

    record Lowered(List<Step> before, Scan scan) {}

    record Cursor(Port start, Port next) {}

    static Lowered lower(Scan source, Block body, Cursor cursor, Map<String, Port> scope, Supplier<String> fresh) {
        int carried = source.carried();
        int streams = source.inputAxes().size();
        int extra = cursor == null ? 0 : 1;
        int firstStream = extra + carried;
        var operands = new ArrayList<Port>(source.inputs().size());
        for (var name : source.inputs()) operands.add(lookup(scope, name));
        var rowTime = rowTime(source, operands, fresh);
        var distinctStreams = operands.subList(carried, operands.size()).stream().distinct().toList();
        var before = new ArrayList<Step>();
        Port agreement = null;
        if (distinctStreams.size() > 1) {
            var check = StructuredOps.scanTimeAgreement(distinctStreams, fresh.get(), fresh);
            before.addAll(check.steps());
            agreement = check.outputs().getFirst();
        }
        Port lengths = null;
        var sourceLengths = source.lengths();
        if (sourceLengths.isPresent()) {
            var input = lookup(scope, sourceLengths.orElseThrow());
            var time = extent(before, operands.get(carried), 1, fresh);
            var controls = agreement == null ? List.of(input, time) : List.of(input, time, agreement);
            lengths = add(before, StructuredOps.kernel(controls, List.of(fresh.get()), args -> {
                var prefix = args.getFirst();
                var zero = RuntimeControlOps.scanLengthWitness(prefix, args.get(1).gather(integer(0), 0));
                if (args.size() == 3) zero = zero.add(args.get(2).squeeze(0));
                return List.of(prefix.add(zero));
            }));
        } else if (agreement != null) {
            var first = operands.get(carried);
            var time = extent(before, first, 1, fresh);
            var axes = constant(before, 1, fresh);
            operands.set(carried, slice(before, first, agreement, time, Optional.of(axes), fresh));
        }

        var rowCursor = cursor == null ? null : new Port(fresh.get(), cursor.start().type());
        var rowFormals = new ArrayList<Port>(operands.size() + 2);
        if (rowCursor != null) rowFormals.add(rowCursor);
        for (int i = 0; i < operands.size(); i++) {
            var member = source.body().inputs().get(i).type();
            if (i >= carried) member = ValueTypes.withShape(member, ValueTypes.insertAxis(ValueTypes.shape(member), 0, rowTime));
            rowFormals.add(new Port(fresh.get(), member));
        }
        Port rowLength = null;
        if (lengths != null) {
            var lengthType = ((ValueType.Tensor) lengths.type()).descriptor().withShape(Shape.scalar());
            rowLength = new Port(fresh.get(), new ValueType.Tensor(lengthType));
            rowFormals.add(rowLength);
        }
        var row = new ArrayList<Step>();
        var innerOperands = new ArrayList<Port>(rowFormals.subList(extra, firstStream));
        if (rowCursor != null) innerOperands.add(rowCursor);
        if (rowLength == null) {
            innerOperands.addAll(rowFormals.subList(firstStream, rowFormals.size()));
        } else {
            var begin = constant(row, 0, fresh);
            var end = add(row, StructuredOps.kernel(List.of(rowLength), List.of(fresh.get()), args -> List.of(args.getFirst().expandDims(0))));
            for (int i = 0; i < streams; i++)
                innerOperands.add(slice(row, rowFormals.get(firstStream + i), begin, end, Optional.empty(), fresh));
        }
        var outputNames = body.outputs().stream().map(ignored -> fresh.get()).toList();
        var inner = StructuredOps.scan(Optional.empty(), false, innerOperands, Collections.nCopies(streams, 0),
                source.reverseInputs(), Collections.nCopies(source.outputAxes().size(), 0), source.reverseOutputs(), body, outputNames);
        row.add(inner);

        var results = new ArrayList<Port>(source.outputs().size() + extra);
        if (rowCursor != null) results.add(inner.outputs().get(carried));
        for (int i = 0; i < carried; i++)
            results.add(rowResult(inner.outputs().get(i), source.outputs().get(i), false, rowTime));
        Port widths = null, axis = null;
        if (rowLength != null && !source.outputAxes().isEmpty()) {
            var time = extent(row, rowFormals.get(firstStream), 0, fresh);
            widths = add(row, StructuredOps.kernel(List.of(time, rowLength), List.of(fresh.get()), args ->
                    List.of(Tensor.concat(0, integer(0).expandDims(0), args.getFirst().sub(args.get(1))))));
            axis = constant(row, 0, fresh);
        }
        for (int i = carried; i < source.outputs().size(); i++) {
            var output = inner.outputs().get(extra + i);
            var result = rowResult(output, source.outputs().get(i), true, rowTime);
            results.add(widths == null ? result : pad(row, output, widths, axis, ValueTypes.shape(result.type()), fresh));
        }
        var outerBody = new Block(rowFormals, row, results);
        var outerInputs = new ArrayList<String>(rowFormals.size());
        if (cursor != null) outerInputs.add(cursor.start().name());
        for (var operand : operands) outerInputs.add(operand.name());
        if (lengths != null) outerInputs.add(lengths.name());
        var outerResults = new ArrayList<Port>(results.size());
        if (cursor != null) outerResults.add(cursor.next());
        outerResults.addAll(source.outputs());
        int outerStreams = outerInputs.size() - extra;
        return new Lowered(before, new Scan(Optional.empty(), false, outerInputs, Collections.nCopies(outerStreams, 0),
                Collections.nCopies(outerStreams, false), Collections.nCopies(source.outputs().size(), 0),
                Collections.nCopies(source.outputs().size(), false), outerBody, outerResults));
    }

    private static Port rowResult(Port inner, Port outer, boolean history, Dimension time) {
        var shape = ValueTypes.shape(outer.type());
        if (!shape.isRanked()) return inner;
        var axes = shape.dimensions().subList(1, shape.rank()).toArray(Dimension[]::new);
        if (history) axes[0] = time; // Bind empty history to the original time axis of a row formal.
        return new Port(inner.name(), ValueTypes.withShape(inner.type(), Shape.ofDimensions(axes)));
    }

    private static Dimension rowTime(Scan scan, List<Port> operands, Supplier<String> fresh) {
        // An empty batch cannot reveal a row result. Name the shared time extent
        // when necessary so the row formal can still bind it after an ONNX round trip.
        var stream = ValueTypes.shape(operands.get(scan.carried()).type());
        var time = stream.isRanked() ? stream.dimension(1) : null;
        if (time != null && (time.isStatic() || time instanceof DynamicDimension)) return time;
        var existing = new HashSet<String>();
        for (var ports : List.of(operands, scan.body().inputs(), scan.body().outputs(), scan.outputs()))
            for (var port : ports) {
                var shape = ValueTypes.shape(port.type());
                if (shape.isRanked()) for (var dimension : shape.dimensions())
                    if (dimension instanceof DynamicDimension symbol) existing.add(symbol.symbol());
            }
        String symbol;
        do { symbol = fresh.get(); } while (existing.contains(symbol));
        return new DynamicDimension(symbol);
    }

    private static Port pad(List<Step> steps, Port input, Port widths, Port axis, Shape result, Supplier<String> fresh) {
        String name = fresh.get();
        if (input.type() instanceof ValueType.Tensor) return add(steps, StructuredOps.kernel(List.of(input, widths, axis),
                List.of(name), args -> {
                    var source = args.getFirst();
                    return List.of(new TensorProducer(new Operation.PadFromSizes(result, IndexOperation.PadMode.CONSTANT, true),
                            List.of(source, zero(source), args.get(1), args.get(2))).output(0));
                }));
        var typed = ValueUpdateOps.pad(input, widths, Optional.empty(), Optional.of(axis), IndexOperation.PadMode.CONSTANT, name);
        return add(steps, new ValueOperation(typed.kind(), typed.inputs(), List.of(new Port(name, ValueTypes.withShape(input.type(), result))),
                typed.integers(), typed.text()));
    }

    private static Tensor zero(Tensor value) {
        var type = value.descriptor();
        var zero = Tensor.scalar(ScalarValue.zero(type.dataType()));
        var encoded = type.encodedDataType().orElse(null);
        if (encoded != null) return EncodedOps.cast(zero, encoded, null, true, CastRounding.UP);
        var narrow = type.narrowInteger().orElse(null);
        return narrow == null ? zero : new TensorProducer(new IndexOperation.NarrowIntegerCast(narrow), List.of(zero)).output(0);
    }

    private static Port extent(List<Step> steps, Port input, int axis, Supplier<String> fresh) {
        String name = fresh.get();
        return add(steps, input.type() instanceof ValueType.Tensor
                ? StructuredOps.kernel(List.of(input), List.of(name), args -> List.of(RuntimeShapeOps.shape(args.getFirst(), axis, axis + 1)))
                : ValueLayoutOps.shapeOf(input, axis, axis + 1, name));
    }

    private static Port slice(List<Step> steps, Port input, Port begin, Port end, Optional<Port> axes, Supplier<String> fresh) {
        String name = fresh.get();
        if (!(input.type() instanceof ValueType.Tensor))
            return add(steps, ValueIndexingOps.slice(input, begin, end, axes, Optional.empty(), name));
        var operands = axes.isPresent() ? List.of(input, begin, end, axes.orElseThrow()) : List.of(input, begin, end);
        return add(steps, StructuredOps.kernel(operands, List.of(name), args ->
                List.of(RuntimeShapeOps.slice(args.getFirst(), args.get(1), args.get(2), args.size() == 4 ? args.get(3) : null, null))));
    }

    private static Port constant(List<Step> steps, long value, Supplier<String> fresh) {
        return add(steps, StructuredOps.kernel(List.of(), List.of(fresh.get()), ignored -> List.of(integer(value).expandDims(0))));
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    private static Port lookup(Map<String, Port> scope, String name) {
        var port = scope.get(name);
        if (port == null) throw new IllegalArgumentException("Explicit cursor replay requires a typed Scan operand: " + name);
        return port;
    }

    private static Port add(List<Step> steps, Step step) {
        steps.add(step);
        return step.outputs().getFirst();
    }
}
