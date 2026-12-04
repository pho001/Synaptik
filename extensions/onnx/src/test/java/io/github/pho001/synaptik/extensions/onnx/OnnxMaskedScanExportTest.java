package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxMaskedScanExportTest {
    @TempDir Path directory;
    private static final double INF = Double.POSITIVE_INFINITY;
    private static final double NAN = Double.NaN;

    @Test void nestedIfSkipsTheUnselectedBranchAndPaddedRows() throws Exception {
        var row = Shape.of(3);
        var timeMajor = Shape.of(3, 3);
        var initial = Tensor.input(DataType.FLOAT64, row);
        var yesIndices = Tensor.input(DataType.INT64, timeMajor);
        var noIndices = Tensor.input(DataType.INT64, timeMajor);
        var flags = Tensor.input(DataType.INT64, row);
        var table = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var lengths = Tensor.input(DataType.INT64, row);
        var h = Tensor.input(initial.descriptor());
        var yes = Tensor.input(DataType.INT64, row);
        var no = Tensor.input(yes.descriptor());
        var flag = Tensor.input(DataType.INT64, Shape.scalar());
        var values = Tensor.input(table.descriptor());
        var next = h.add(If.apply(flag.greaterThan(Tensor.scalar(ScalarValue.int64(0))), List.of(yes, no, values),
                lookupBranch(row, true), lookupBranch(row, false)).getFirst());
        var axes = List.of(OptionalInt.of(0), OptionalInt.of(0), OptionalInt.empty());
        var scan = Scan.apply(List.of(initial), List.of(yesIndices, noIndices, flags), List.of(table), lengths, 1, axes,
                new ScanBody(List.of(h), List.of(yes, no, flag), List.of(values), List.of(next), List.of(next)), true);
        var model = artifact(List.of(initial, yesIndices, noIndices, flags, table, lengths),
                List.of(scan.finalCarry().getFirst(), scan.outputs().getFirst()),
                List.of("initial", "yes", "no", "flags", "table", "lengths"), List.of("last", "history"));
        // All padding and all unselected branches have out-of-bounds indices. Only
        // the selected access, at a valid time and row, may be evaluated.
        var input = List.of(floats(row, 10, 20, 30), longs(timeMajor, 99, 1, 2, 99, 99, 99, 99, 99, 3),
                longs(timeMajor, 99, 99, 99, 99, 99, 0, 99, 99, 99), longs(row, 1, 0, 1),
                floats(Shape.of(4), 5, 7, 11, 13), longs(row, 0, 1, 3));
        bothCpus(roundTrip(model, "nested-if"), List.of(new Sample(input, List.of(
                floats(row, 10, 27, 49), floats(timeMajor, 0, 27, 49, 0, 0, 38, 0, 0, 43)))), List.of());
        OnnxConformance.checkNativeExport(directory.resolve("nested-if.onnx"), "native-masked-scan-if");
    }

    private static FunctionBody lookupBranch(Shape row, boolean positive) {
        var yes = Tensor.input(DataType.INT64, row);
        var no = Tensor.input(DataType.INT64, row);
        var table = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var value = table.gather(positive ? yes : no, 0);
        return FunctionBody.recomputing(List.of(yes, no, table), List.of(positive ? value : value.neg()));
    }

    @Test void nestedWhileSkipsZeroTripsAndPaddedRows() throws Exception {
        var row = Shape.of(3);
        var timeMajor = Shape.of(3, 3);
        var scalar = Shape.scalar();
        var initial = Tensor.input(DataType.FLOAT64, row);
        var indices = Tensor.input(DataType.INT64, timeMajor);
        var bounds = Tensor.input(DataType.INT64, row);
        var table = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var lengths = Tensor.input(DataType.INT64, row);
        var h = Tensor.input(initial.descriptor());
        var index = Tensor.input(DataType.INT64, row);
        var bound = Tensor.input(DataType.INT64, scalar);
        var values = Tensor.input(table.descriptor());
        var count = Tensor.scalar(ScalarValue.int64(0));
        var one = Tensor.scalar(ScalarValue.int64(1));
        var condition = List.of(h, count, index, bound, values).stream().map(t -> Tensor.input(t.descriptor())).toList();
        var body = List.of(h, count, index, bound, values).stream().map(t -> Tensor.input(t.descriptor())).toList();
        var lookup = body.get(4).gather(body.get(2), 0);
        var first = Tensor.input(lookup.descriptor());
        var later = Tensor.input(lookup.descriptor());
        var delta = If.apply(body.get(1).lessThan(one), List.of(lookup),
                FunctionBody.recomputing(List.of(first), List.of(first)),
                FunctionBody.recomputing(List.of(later), List.of(later.mul(ScalarValue.float64(2))))).getFirst();
        var next = While.apply(List.of(h, count), List.of(index, bound, values),
                FunctionBody.recomputing(condition, List.of(condition.get(1).lessThan(condition.get(3)))),
                FunctionBody.recomputing(body, List.of(body.getFirst().add(delta), body.get(1).add(one)))).getFirst();
        var scan = Scan.apply(List.of(initial), List.of(indices, bounds), List.of(table), lengths, 1,
                List.of(OptionalInt.of(0), OptionalInt.empty()),
                new ScanBody(List.of(h), List.of(index, bound), List.of(values), List.of(next), List.of(next)), false);
        var model = artifact(List.of(initial, indices, bounds, table, lengths),
                List.of(scan.finalCarry().getFirst(), scan.outputs().getFirst()),
                List.of("initial", "indices", "bounds", "table", "lengths"), List.of("last", "history"));
        var start = floats(row, 10, 20, 30);
        var data = longs(timeMajor, 99, 99, 99, 99, 1, 2, 99, 99, 3);
        var trips = longs(row, 0, 2, 3);
        var lookupTable = floats(Shape.of(4), 5, 7, 11, 13);
        // Even active rows have invalid indices at t=0: a zero-trip loop cannot evaluate its body.
        // Later time steps have multiple trips but must not evaluate the padded rows.
        bothCpus(roundTrip(model, "nested-while"), List.of(
                new Sample(List.of(start, data, trips, lookupTable, longs(row, 0, 2, 3)), List.of(
                        floats(row, 10, 41, 128), floats(timeMajor, 0, 20, 30, 0, 41, 63, 0, 0, 128))),
                new Sample(List.of(start, data, trips, lookupTable, longs(row, 0, 0, 0)),
                        List.of(start, floats(timeMajor, new double[9])))), List.of());
        OnnxConformance.checkNativeExport(directory.resolve("nested-while.onnx"), "native-masked-scan-while");
    }

    @Test void nestedWhilePullbackSkipsZeroTripsAndPaddedRows() throws Exception {
        var row = Shape.of(3);
        var timeMajor = Shape.of(3, 3);
        var initial = Tensor.input(DataType.FLOAT64, row);
        var stream = Tensor.input(DataType.FLOAT64, timeMajor);
        var bounds = Tensor.input(DataType.INT64, row);
        var lengths = Tensor.input(DataType.INT64, row);
        var h = Tensor.input(initial.descriptor());
        var x = Tensor.input(initial.descriptor());
        var bound = Tensor.input(DataType.INT64, Shape.scalar());
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var one = Tensor.scalar(ScalarValue.int64(1));
        var signature = List.of(h, zero, x, bound);
        var condition = signature.stream().map(t -> Tensor.input(t.descriptor())).toList();
        var body = signature.stream().map(t -> Tensor.input(t.descriptor())).toList();
        var doubled = body.getFirst().mul(ScalarValue.float64(2));
        var a = Tensor.input(h.descriptor());
        var b = Tensor.input(x.descriptor());
        var c = Tensor.input(h.descriptor());
        var d = Tensor.input(x.descriptor());
        // The stream only contributes on the first trip. The later branch has no stream cotangent.
        var updated = If.apply(body.get(1).lessThan(one), List.of(doubled, body.get(2)),
                FunctionBody.recomputing(List.of(a, b), List.of(a.add(b))),
                FunctionBody.recomputing(List.of(c, d), List.of(c))).getFirst();
        var next = While.apply(List.of(h, zero), List.of(x, bound),
                FunctionBody.recomputing(condition, List.of(condition.get(1).lessThan(condition.get(3)))),
                FunctionBody.recomputing(body, List.of(updated, body.get(1).add(one)))).getFirst();
        var scan = Scan.apply(List.of(initial), List.of(stream, bounds), List.of(), lengths, 1,
                List.of(OptionalInt.of(0), OptionalInt.empty()),
                new ScanBody(List.of(h), List.of(x, bound), List.of(), List.of(next), List.of(next)), false);
        var last = scan.finalCarry().getFirst();
        var history = scan.outputs().getFirst();
        var gradient = last.sum().add(history.sum()).backward();
        var model = artifact(List.of(initial, stream, bounds, lengths),
                List.of(last, history, gradient.get(initial), gradient.get(stream)),
                List.of("initial", "stream", "bounds", "lengths"), List.of("last", "history", "d_initial", "d_stream"));
        var start = floats(row, 10, 20, 30);
        var data = floats(timeMajor, NAN, NAN, NAN, NAN, 2, 3, NAN, NAN, 5);
        var trips = longs(row, 0, 2, 1);
        var empty = floats(timeMajor, new double[9]);
        bothCpus(roundTrip(model, "nested-while-pullback"), List.of(
                new Sample(List.of(start, data, trips, longs(row, 0, 2, 3)), List.of(
                        floats(row, 10, 84, 257), floats(timeMajor, 0, 20, 30, 0, 84, 126, 0, 0, 257),
                        floats(row, 1, 9, 21), floats(timeMajor, 0, 0, 0, 0, 4, 10, 0, 0, 2))),
                new Sample(List.of(start, data, trips, longs(row, 0, 0, 0)),
                        List.of(start, empty, floats(row, 1, 1, 1), empty))),
                List.of(List.of(start, data, trips, longs(row, 0, 2, 4))));
        OnnxConformance.checkNativeExport(directory.resolve("nested-while-pullback.onnx"), "native-masked-scan-while-pullback");
    }

    @Test void nestedWhilePullbackSumsSharedWeightsOnlyAcrossActiveRows() throws Exception {
        var rows = Shape.of(3, 2);
        var timeMajor = Shape.of(3, 3, 2);
        var batch = Shape.of(3);
        var weightShape = Shape.of(2);
        var initial = Tensor.input(DataType.FLOAT64, rows);
        var stream = Tensor.input(DataType.FLOAT64, timeMajor);
        var bounds = Tensor.input(DataType.INT64, batch);
        var weights = Tensor.input(DataType.FLOAT64, weightShape);
        var lengths = Tensor.input(DataType.INT64, batch);
        var h = Tensor.input(initial.descriptor());
        var x = Tensor.input(initial.descriptor());
        var bound = Tensor.input(DataType.INT64, Shape.scalar());
        var w = Tensor.input(weights.descriptor());
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var signature = List.of(h, zero, x, bound, w);
        var condition = signature.stream().map(t -> Tensor.input(t.descriptor())).toList();
        var body = signature.stream().map(t -> Tensor.input(t.descriptor())).toList();
        var updated = body.getFirst().mul(body.get(4)).add(body.get(2));
        var next = While.apply(List.of(h, zero), List.of(x, bound, w),
                FunctionBody.recomputing(condition, List.of(condition.get(1).lessThan(condition.get(3)))),
                FunctionBody.recomputing(body, List.of(updated, body.get(1).add(ScalarValue.int64(1))))).getFirst();
        var scan = Scan.apply(List.of(initial), List.of(stream, bounds), List.of(weights), lengths, 1,
                List.of(OptionalInt.of(0), OptionalInt.empty()),
                new ScanBody(List.of(h), List.of(x, bound), List.of(w), List.of(next), List.of(next)), false);
        var last = scan.finalCarry().getFirst();
        var history = scan.outputs().getFirst();
        var gradient = last.sum().add(history.sum()).backward();
        var model = artifact(List.of(initial, stream, bounds, weights, lengths),
                List.of(last, history, gradient.get(initial), gradient.get(weights)),
                List.of("initial", "stream", "bounds", "weights", "lengths"),
                List.of("last", "history", "d_initial", "d_weights"));
        var start = floats(rows, 5, 7, 1, 2, 3, 4);
        var data = floats(timeMajor, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, 1, 2, 3, 4, NAN, NAN, NAN, NAN, 1, 2);
        var trips = longs(batch, 0, 2, 1);
        var parameters = floats(weightShape, 2, 3);
        bothCpus(roundTrip(model, "nested-while-shared-pullback"), List.of(
                new Sample(List.of(start, data, trips, parameters, longs(batch, 0, 2, 3)), List.of(
                        floats(rows, 5, 7, 7, 26, 43, 158),
                        floats(timeMajor, 0, 0, 1, 2, 3, 4, 0, 0, 7, 26, 21, 52, 0, 0, 0, 0, 43, 158),
                        floats(rows, 1, 1, 9, 19, 21, 64), floats(weightShape, 127, 328))),
                new Sample(List.of(start, data, trips, floats(weightShape, NAN, NAN), longs(batch, 0, 0, 0)), List.of(
                        start, floats(timeMajor, new double[18]), floats(rows, 1, 1, 1, 1, 1, 1), floats(weightShape, 0, 0)))),
                List.of(List.of(start, data, trips, parameters, longs(batch, 0, 2, 4))));
        OnnxConformance.checkNativeExport(directory.resolve("nested-while-shared-pullback.onnx"), "native-masked-scan-while-shared-pullback");
    }

    @Test void nestedIfPullbackUsesOnlySavedValuesFromTheSelectedBranch() throws Exception {
        var row = Shape.of(3);
        var timeMajor = Shape.of(3, 3);
        var initial = Tensor.input(DataType.FLOAT64, row);
        var stream = Tensor.input(DataType.FLOAT64, timeMajor);
        var flags = Tensor.input(DataType.INT64, row);
        var lengths = Tensor.input(DataType.INT64, row);
        var h = Tensor.input(initial.descriptor());
        var x = Tensor.input(initial.descriptor());
        var flag = Tensor.input(DataType.INT64, Shape.scalar());
        var a = Tensor.input(x.descriptor());
        var b = Tensor.input(x.descriptor());
        var shifted = a.add(ScalarValue.float64(1));
        var next = h.add(If.apply(flag.greaterThan(Tensor.scalar(ScalarValue.int64(0))), List.of(x),
                new FunctionBody(List.of(a), List.of(shifted.mul(shifted))),
                new FunctionBody(List.of(b), List.of(b.neg()))).getFirst());
        var scan = Scan.apply(List.of(initial), List.of(stream, flags), List.of(), lengths, 1,
                List.of(OptionalInt.of(0), OptionalInt.empty()),
                new ScanBody(List.of(h), List.of(x, flag), List.of(), List.of(next), List.of(next)), false);
        var last = scan.finalCarry().getFirst();
        var history = scan.outputs().getFirst();
        var gradient = last.sum().add(history.sum()).backward();
        var model = artifact(List.of(initial, stream, flags, lengths),
                List.of(last, history, gradient.get(initial), gradient.get(stream)),
                List.of("initial", "stream", "flags", "lengths"), List.of("last", "history", "d_initial", "d_stream"));
        var start = floats(row, 10, 20, 30);
        var data = floats(timeMajor, NAN, 2, 3, NAN, NAN, 4, NAN, NAN, 5);
        var select = longs(row, 1, 0, 1);
        var empty = floats(timeMajor, new double[9]);
        bothCpus(roundTrip(model, "nested-if-pullback"), List.of(
                new Sample(List.of(start, data, select, longs(row, 0, 1, 3)), List.of(
                        floats(row, 10, 29, 78), floats(timeMajor, 0, 29, 46, 0, 0, 42, 0, 0, 78),
                        floats(row, 1, 2, 4), floats(timeMajor, 0, 12, 32, 0, 0, -3, 0, 0, 24))),
                new Sample(List.of(start, data, select, longs(row, 0, 0, 0)),
                        List.of(start, empty, floats(row, 1, 1, 1), empty))), List.of());
        OnnxConformance.checkNativeExport(directory.resolve("nested-if-pullback.onnx"), "native-masked-scan-if-pullback");
    }

    @Test void reverseScanPreservesTimeAndSkipsCheckedOperationsInInactiveRows() throws Exception {
        var start = floats(Shape.of(3, 2), 10, 100, 1, 10, 2, 20);
        var indices = longs(Shape.of(3, 2, 3), 99, 1, 2, 99, 2, 4, 99, 3, 1, 99, 4, 3, 99, 99, 4, 99, 99, 2);
        var factors = floats(Shape.of(3), 2, 3, 5);
        var table = floats(Shape.of(5), 0, 1, 2, 3, 4);
        var expected = List.of(floats(Shape.of(3, 2), 10, 100, 13, 70, 88, 622),
                floats(Shape.of(3, 3, 2), 0, 0, 13, 70, 88, 622, 0, 0, 6, 34, 43, 309, 0, 0, 0, 0, 14, 102),
                floats(Shape.of(3, 2, 3), 0, 1, 2, 0, 2, 4, 0, 3, 1, 0, 4, 3, 0, 0, 4, 0, 0, 2));
        var models = roundTrip(forward(3), "forward");
        bothCpus(models, List.of(new Sample(List.of(start, indices, factors, table, longs(Shape.of(3), 0, 2, 3)), expected)),
                List.of(List.of(start, indices, factors, table, longs(Shape.of(3), -1, 2, 3)),
                        List.of(start, indices, factors, table, longs(Shape.of(3), 0, 2, 4)),
                        List.of(start, indices, factors, table, longs(Shape.of(3), 1, 2, 3))));
        OnnxConformance.checkNativeExport(directory.resolve("forward.onnx"), "native-masked-scan");
    }

    @Test void exportsNativeBatchMajorReverseScanAndCombinedPullback() throws Exception {
        var row = Shape.of(2, 2);
        var series = Shape.of(2, 3, 2);
        var lengthsShape = Shape.of(2);
        var initial = Tensor.input(DataType.FLOAT64, row);
        var stream = Tensor.input(DataType.FLOAT64, series);
        var lengths = Tensor.input(DataType.INT64, lengthsShape);
        var carry = Tensor.input(DataType.FLOAT64, Shape.of(2));
        var sample = Tensor.input(carry.descriptor());
        var next = carry.add(sample.mul(sample));
        var scan = Scan.applyBatchedRuntime(List.of(initial), List.of(stream), List.of(), Optional.of(lengths),
                List.of(true), FunctionBody.recomputing(List.of(carry, sample), List.of(next, next)), Optional.empty());
        var last = scan.getFirst();
        var history = scan.getLast();
        var gradient = last.sum().add(history.sum()).backward().get(stream);
        var file = directory.resolve("batch-major.synmodel");
        Artifacts.save(file, artifact(List.of(initial, stream, lengths), List.of(last, history, gradient),
                List.of("initial", "stream", "lengths"), List.of("last", "history", "d_stream")));
        var model = Artifacts.loadCurrent(file);
        var exported = directory.resolve("batch-major.onnx");
        Onnx.write(exported, model);
        var start = floats(row, 7, 9, 1, 10);
        var data = floats(series, NAN, NAN, NAN, NAN, NAN, NAN, 2, 3, 4, 5, NAN, NAN);
        var zeros = floats(series, new double[12]);
        bothCpus(List.of(model, Onnx.read(exported)), List.of(
                new Sample(List.of(start, data, longs(lengthsShape, 0, 2)), List.of(
                        floats(row, 7, 9, 21, 44), floats(series, 0, 0, 0, 0, 0, 0, 17, 35, 21, 44, 0, 0),
                        floats(series, 0, 0, 0, 0, 0, 0, 8, 12, 24, 30, 0, 0))),
                new Sample(List.of(start, data, longs(lengthsShape, 0, 0)), List.of(start, zeros, zeros))),
                List.of(List.of(start, data, longs(lengthsShape, 0, 4))));
        OnnxConformance.checkNativeExport(exported, "native-batch-major-scan");
    }

    @Test void replaysCapturedMaskedScanWithRetainedHistoryAndJointRuntimePullback() throws Exception {
        var initial = Tensor.input(DataType.FLOAT64, Shape.of(2));
        var stream = Tensor.input(DataType.FLOAT64,
                Shape.ofDimensions(new DynamicDimension("time"), new StaticDimension(2)));
        var lengths = Tensor.input(DataType.INT64, Shape.of(2));
        var inputs = List.of(initial, stream, lengths);
        var names = List.of("initial", "stream", "lengths");
        var ports = List.of(new Port(names.get(0), new ValueType.Tensor(initial.descriptor())),
                new Port(names.get(1), new ValueType.Tensor(stream.descriptor())),
                new Port(names.get(2), new ValueType.Tensor(lengths.descriptor())));
        var kernel = StructuredOps.kernel(ports, List.of("last", "history", "previous"), args -> {
            var carry = Tensor.input(initial.descriptor());
            var sample = Tensor.input(initial.descriptor());
            var previous = carry.mul(ScalarValue.float64(2));
            var next = previous.add(sample);
            var body = new ScanBody(List.of(carry), List.of(sample), List.of(), List.of(next), List.of(next));
            var scan = Scan.apply(List.of(args.getFirst()), List.of(args.get(1)), List.of(), args.getLast(), 1,
                    List.of(OptionalInt.of(0)), body, true);
            return List.of(scan.finalCarry().getFirst(), scan.outputs().getFirst(),
                    scan.residuals().get(body.retainedValues().indexOf(previous)));
        });
        var row = StructuredAdjoints.denseRow(new Block(ports, List.of(kernel), kernel.outputs()), names).orElseThrow();
        var closed = row.bind(inputs.stream().map(Tensor::descriptor).toList());
        var result = TensorExpressions.inline(closed, inputs);
        var loss = result.get(0).sum().add(result.get(1).sum());
        var gradients = RuntimeAutograd.vjp(FunctionBody.recomputing(inputs, List.of(loss)), 0, inputs,
                Tensor.scalar(ScalarValue.float64(1)), List.of(0, 1));
        var model = artifact(inputs, List.of(result.get(0), result.get(1), result.get(2), gradients.get(0), gradients.get(1)),
                names, List.of("last", "history", "previous", "d_initial", "d_stream"));
        var models = roundTrip(model, "captured-masked-scan");
        var start = floats(Shape.of(2), 1, 3);
        var data = floats(Shape.of(3, 2), 2, 11, 5, NAN, 7, NAN);
        var empty = floats(Shape.of(0, 2));
        bothCpus(models, List.of(
                new Sample(List.of(start, data, longs(Shape.of(2), 3, 1)), List.of(
                        floats(Shape.of(2), 48, 17), floats(Shape.of(3, 2), 48, 17, 23, 0, 9, 0),
                        floats(Shape.of(3, 2), 46, 6, 18, 0, 2, 0), floats(Shape.of(2), 22, 4),
                        floats(Shape.of(3, 2), 2, 2, 5, 0, 11, 0))),
                new Sample(List.of(start, empty, longs(Shape.of(2), 0, 0)),
                        List.of(start, empty, empty, floats(Shape.of(2), 1, 1), empty))),
                List.of(List.of(start, empty, longs(Shape.of(2), 0, 1))), true);
        OnnxConformance.checkNativeExport(directory.resolve("captured-masked-scan.onnx"), "native-captured-masked-scan");
    }

    @Test void zeroTimeStillValidatesLengths() throws Exception {
        var start = floats(Shape.of(3, 2), 10, 100, 1, 10, 2, 20);
        var indices = longs(Shape.of(0, 2, 3));
        var factors = floats(Shape.of(0));
        var table = floats(Shape.of(5), 0, 1, 2, 3, 4);
        bothCpus(roundTrip(forward(0), "empty-time"),
                List.of(new Sample(List.of(start, indices, factors, table, longs(Shape.of(3), 0, 0, 0)),
                        List.of(start, floats(Shape.of(0, 3, 2)), floats(Shape.of(0, 2, 3))))),
                List.of(List.of(start, indices, factors, table, longs(Shape.of(3), 0, 1, 0))));
    }

    @Test void symbolicTimeReversesOnlyValidRowsAndValidatesCarryOnlyAtZeroTime() throws Exception {
        var time = new DynamicDimension("time");
        var start = floats(Shape.of(3, 2), 10, 100, 1, 10, 2, 20);
        var table = floats(Shape.of(5), 0, 1, 2, 3, 4);
        var empty = List.of(start, longs(Shape.of(0, 2, 3)), floats(Shape.of(0)), table, longs(Shape.of(3), 0, 0, 0));
        var one = List.of(start, longs(Shape.of(1, 2, 3), 99, 1, 2, 99, 2, 4), floats(Shape.of(1), 2), table,
                longs(Shape.of(3), 0, 1, 1));
        var last = floats(Shape.of(3, 2), 10, 100, 3, 22, 6, 44);
        var tooLong = List.of(start, empty.get(1), empty.get(2), table, longs(Shape.of(3), 0, 0, 1));
        var negative = List.of(start, one.get(1), one.get(2), table, longs(Shape.of(3), -1, 1, 1));
        var invalid = List.of(tooLong, negative);
        bothCpus(roundTrip(forward(time, false), "symbolic-time"), List.of(
                new Sample(empty, List.of(start, floats(Shape.of(0, 3, 2)), floats(Shape.of(0, 2, 3)))),
                new Sample(one, List.of(last, floats(Shape.of(1, 3, 2), 0, 0, 3, 22, 6, 44),
                        floats(Shape.of(1, 2, 3), 0, 1, 2, 0, 2, 4)))), invalid, true);
        bothCpus(roundTrip(forward(time, true), "symbolic-carry"), List.of(
                new Sample(empty, List.of(start)), new Sample(one, List.of(last))), invalid, true);
        OnnxConformance.checkNativeExport(directory.resolve("symbolic-time.onnx"), "native-symbolic-masked-scan");
        OnnxConformance.checkNativeExport(directory.resolve("symbolic-carry.onnx"), "native-symbolic-masked-scan-carry");
    }

    @Test void reverseCotangentPresenceIsIndependentForEachRaggedRow() throws Exception {
        var row = Shape.of(3);
        var timeMajor = Shape.of(3, 3);
        var initial = Tensor.input(DataType.FLOAT64, row);
        var sequence = Tensor.input(DataType.FLOAT64, timeMajor);
        var lengths = Tensor.input(DataType.INT64, row);
        var h = Tensor.input(initial.descriptor());
        var x = Tensor.input(initial.descriptor());
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(), lengths, 1, List.of(OptionalInt.of(0)),
                new ScanBody(List.of(h), List.of(x), List.of(), List.of(h.mul(x)), List.of(h)), false);
        var last = scan.finalCarry().getFirst();
        var history = scan.outputs().getFirst();
        var gradient = history.sum().backward();
        var model = artifact(List.of(initial, sequence, lengths), List.of(last, history, gradient.get(initial), gradient.get(sequence)),
                List.of("initial", "sequence", "lengths"), List.of("last", "history", "d_initial", "d_sequence"));
        assertTrue(model.program().inference().graph().graph().nodes().stream().anyMatch(node ->
                node.operation() instanceof GraphOperation.Scan backward && backward.reverse()
                        && backward.lengthAware() && backward.activity().isPresent()));
        var start = floats(row, 7, 1, 1);
        var factors = floats(timeMajor, NAN, INF, 2, NAN, NAN, 3, NAN, NAN, NAN);
        var padded = floats(timeMajor, new double[9]);
        bothCpus(roundTrip(model, "backward"), List.of(
                new Sample(List.of(start, factors, longs(row, 0, 1, 2)), List.of(floats(row, 7, INF, 6),
                        floats(timeMajor, 0, 1, 1, 0, 0, 2, 0, 0, 0), floats(row, 0, 1, 3),
                        floats(timeMajor, 0, 0, 1, 0, 0, 0, 0, 0, 0))),
                new Sample(List.of(start, factors, longs(row, 0, 0, 0)), List.of(start, padded, floats(row, 0, 0, 0), padded))),
                List.of());
    }

    @Test void backwardReducesSharedWeightContributionsBeforeUpdatingTheTimeCarry() throws Exception {
        sharedWeight(3);
    }

    @Test void sharedGradientAccumulatesAcrossLongRaggedPrefixes() throws Exception {
        sharedWeight(9);
    }

    private void sharedWeight(int time) throws Exception {
        var row = Shape.of(3);
        var timeMajor = Shape.of(time, 3);
        var scalar = Shape.scalar();
        var initial = Tensor.input(DataType.FLOAT64, row);
        var sequence = Tensor.input(DataType.FLOAT64, timeMajor);
        var weight = Tensor.input(DataType.FLOAT64, scalar);
        var lengths = Tensor.input(DataType.INT64, row);
        var h = Tensor.input(initial.descriptor());
        var x = Tensor.input(initial.descriptor());
        var w = Tensor.input(weight.descriptor());
        var next = h.add(x.mul(w));
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(weight), lengths, 1, List.of(OptionalInt.of(0)),
                new ScanBody(List.of(h), List.of(x), List.of(w), List.of(next), List.of(next)), false);
        var last = scan.finalCarry().getFirst();
        var history = scan.outputs().getFirst();
        var gradient = last.sum().add(history.sum()).backward();
        var model = artifact(List.of(initial, sequence, weight, lengths),
                List.of(last, history, gradient.get(initial), gradient.get(sequence), gradient.get(weight)),
                List.of("initial", "sequence", "weight", "lengths"), List.of("last", "history", "d_initial", "d_sequence", "d_weight"));
        assertTrue(model.program().inference().graph().graph().nodes().stream().anyMatch(node ->
                node.operation() instanceof GraphOperation.Scan backward && backward.reverse()
                        && backward.activity().isPresent() && backward.carryCount() > backward.rowCarryCount()));
        var start = floats(row, 7, 1, 1);
        if (time > 3) {
            bothCpus(roundTrip(model, "shared-weight-long"), List.of(
                    longSharedWeightSample(time, time), longSharedWeightSample(time, time - 1)), List.of());
            return;
        }
        var sequenceValues = floats(timeMajor, NAN, 2, 3, NAN, NAN, 4, NAN, NAN, NAN);
        bothCpus(roundTrip(model, "shared-weight"), List.of(
                new Sample(List.of(start, sequenceValues, floats(scalar, .5), longs(row, 0, 1, 2)),
                        List.of(floats(row, 7, 2, 4.5), floats(timeMajor, 0, 2, 2.5, 0, 0, 4.5, 0, 0, 0),
                                floats(row, 1, 2, 3), floats(timeMajor, 0, 1, 1.5, 0, 0, 1, 0, 0, 0), floats(scalar, 21))),
                new Sample(List.of(start, sequenceValues, floats(scalar, .5), longs(row, 0, 0, 0)),
                        List.of(start, floats(timeMajor, new double[9]), floats(row, 1, 1, 1),
                                floats(timeMajor, new double[9]), floats(scalar, 0)))), List.of());
    }

    private static Sample longSharedWeightSample(int time, int longest) {
        var row = Shape.of(3);
        var timeMajor = Shape.of(time, 3);
        var scalar = Shape.scalar();
        var values = new double[time * 3];
        var histories = new double[values.length];
        var deltas = new double[values.length];
        java.util.Arrays.fill(values, NAN);
        int[] valid = {0, 4, longest};
        var lastValues = new double[]{7, 1, 1};
        for (int column = 1; column < 3; column++) {
            int length = valid[column];
            for (int i = 0; i < length; i++) {
                values[3 * i + column] = i + 1;
                histories[3 * i + column] = 1 + (i + 1) * (i + 2) * .25;
                deltas[3 * i + column] = (length + 1 - i) * .5;
            }
            lastValues[column] = 1 + length * (length + 1) * .25;
        }
        double weightGradient = 30 + longest * (longest + 1) * (longest + 5) / 6.0;
        return new Sample(List.of(floats(row, 7, 1, 1), floats(timeMajor, values), floats(scalar, .5), longs(row, 0, 4, longest)),
                List.of(floats(row, lastValues), floats(timeMajor, histories), floats(row, 1, 5, longest + 1),
                        floats(timeMajor, deltas), floats(scalar, weightGradient)));
    }

    private static ModelArtifact forward(int time) {
        return forward(new StaticDimension(time), false);
    }

    private static ModelArtifact forward(Dimension time, boolean carryOnly) {
        var initial = Tensor.input(DataType.FLOAT64, Shape.of(3, 2));
        var indices = Tensor.input(DataType.INT64, Shape.ofDimensions(time, new StaticDimension(2), new StaticDimension(3)));
        var factors = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(time));
        var table = Tensor.input(DataType.FLOAT64, Shape.of(5));
        var lengths = Tensor.input(DataType.INT64, Shape.of(3));
        var h = Tensor.input(initial.descriptor());
        var index = Tensor.input(DataType.INT64, Shape.of(2, 3));
        var factor = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var data = Tensor.input(table.descriptor());
        var lookup = data.gather(index, 0);
        var next = h.mul(factor).add(lookup.permute(1, 0));
        var body = new ScanBody(List.of(h), List.of(index, factor), List.of(data), List.of(next), List.of(next));
        var scan = Scan.apply(List.of(initial), List.of(indices, factors), List.of(table), lengths, 1,
                List.of(OptionalInt.of(1), OptionalInt.empty()), body, true);
        if (carryOnly)
            return artifact(List.of(initial, indices, factors, table, lengths), scan.finalCarry(),
                    List.of("initial", "indices", "factors", "table", "lengths"), List.of("last"));
        return artifact(List.of(initial, indices, factors, table, lengths),
                List.of(scan.finalCarry().getFirst(), scan.outputs().getFirst(),
                        scan.residuals().get(body.retainedValues().indexOf(lookup))),
                List.of("initial", "indices", "factors", "table", "lengths"), List.of("last", "history", "saved_lookup"));
    }

    private static ModelArtifact artifact(List<Tensor> inputs, List<Tensor> results, List<String> inputNames, List<String> outputNames) {
        var graph = GraphCapture.capture(CaptureRequest.forward(results).withInputs(inputs));
        var schema = new StateSchema(List.of());
        var stateful = new StatefulGraph(graph, schema, List.of(), results.size());
        var program = new ModelProgram(stateful, Optional.empty(), Map.of()).withPortNames(inputNames, outputNames);
        return new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
    }

    private record Sample(List<HostValue> inputs, List<HostValue> outputs) {}

    private List<ModelArtifact> roundTrip(ModelArtifact artifact, String name) throws Exception {
        var saved = directory.resolve(name + ".synmodel");
        Artifacts.save(saved, artifact);
        var nativeModel = Artifacts.loadCurrent(saved);
        var onnx = directory.resolve(name + ".onnx");
        Onnx.write(onnx, nativeModel);
        var proto = ModelProto.parseFrom(Files.readAllBytes(onnx));
        assertTrue(proto.getOpsetImport(0).getVersion() >= 9);
        var time = body(node(proto.getGraph(), "Scan"), "body");
        var row = body(node(time, "Scan"), "body");
        node(row, "If");
        if (name.equals("backward")) {
            var scans = proto.getGraph().getNodeList().stream().filter(candidate -> candidate.getOpType().equals("Scan")).toList();
            var backwardTime = body(scans.getLast(), "body");
            var backwardRow = body(node(backwardTime, "Scan"), "body");
            node(body(node(backwardRow, "If"), "then_branch"), "If");
        }
        var imported = Onnx.read(onnx);
        assertEquals(nativeModel.program().portNames(), imported.program().portNames());
        var importedFile = directory.resolve(name + "-imported.synmodel");
        Artifacts.save(importedFile, imported);
        return List.of(nativeModel, Artifacts.loadCurrent(importedFile));
    }

    private static NodeProto node(GraphProto graph, String kind) {
        return graph.getNodeList().stream().filter(candidate -> candidate.getOpType().equals(kind)).findFirst().orElseThrow();
    }

    private static GraphProto body(NodeProto node, String name) {
        return node.getAttributeList().stream().filter(attribute -> attribute.getName().equals(name)).findFirst().orElseThrow().getG();
    }

    private static void bothCpus(List<ModelArtifact> models, List<Sample> samples, List<List<HostValue>> invalid) throws Exception {
        bothCpus(models, samples, invalid, false);
    }

    private static void bothCpus(List<ModelArtifact> models, List<Sample> samples, List<List<HostValue>> invalid,
                                 boolean polymorphic) throws Exception {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (int i = 0; i < models.size(); i++) {
                    String context = provider + (i == 0 ? " native" : " roundtrip");
                    var builder = Execution.on(runtime).load(models.get(i));
                    try (var session = assertDoesNotThrow(
                            () -> (polymorphic ? builder.polymorphic() : builder).compileInference(), context)) {
                        for (var sample : samples) {
                            var actual = assertDoesNotThrow(() -> session.run(sample.inputs()), context);
                            assertEquals(sample.outputs().size(), actual.size(), context);
                            for (int slot = 0; slot < actual.size(); slot++) {
                                assertEquals(sample.outputs().get(slot).descriptor(), actual.get(slot).descriptor(), context);
                                assertArrayEquals(sample.outputs().get(slot).toDoubleArray(), actual.get(slot).toDoubleArray(), 0,
                                        context + " output " + slot);
                            }
                        }
                        for (var inputs : invalid) assertThrows(IllegalArgumentException.class, () -> session.run(inputs), context);
                    }
                }
            }
        }
    }

    private static HostValue floats(Shape shape, double... values) { return HostValue.doubles(shape, values); }
    private static HostValue longs(Shape shape, long... values) { return HostValue.longs(shape, values); }
}
