package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.*;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.concurrent.atomic.AtomicInteger;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class PolymorphicSessionTest {
    @TempDir Path directory;

    @Test void rawFunctionUsesActualTypedShapesAndBoundedReusableCodeLeases() {
        var n = new DynamicDimension("N");
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(n));
        Tensor y = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(n));
        try (var runtime = XlaBackend.open();
             var function = Execution.on(runtime).function(x.add(y)).inputs(x, y).compilePolymorphic(2)) {
            for (int size : new int[]{1, 2, 2, 3, 1, 4}) {
                double[] values = new double[size]; java.util.Arrays.fill(values, size);
                var input = HostValue.doubles(Shape.of(size), values);
                var output = function.run(List.of(input, input)).getFirst();
                for (double value : output.toDoubleArray()) assertEquals(2 * size, value);
                assertTrue(function.specializationCount() <= 2);
            }
            int compiled = function.specializationCount();
            assertThrows(IllegalArgumentException.class, () -> function.run(List.of(
                    HostValue.doubles(Shape.of(2), 1, 2), HostValue.doubles(Shape.of(3), 1, 2, 3))));
            assertEquals(compiled, function.specializationCount());
            assertArrayEquals(new double[]{2, 4}, function.run(List.of(
                    HostValue.doubles(Shape.of(2), 1, 2), HostValue.doubles(Shape.of(2), 1, 2))).getFirst().toDoubleArray());
        }
    }

    @Test void unrankedSourceOnlyAliasRebindsEveryConcreteInputShape() {
        var x = Tensor.input(DataType.INT64, Shape.unranked());
        try (var runtime = XlaBackend.open();
             var function = Execution.on(runtime).function(x).inputs(x).compilePolymorphic(2)) {
            var scalar = HostValue.longs(Shape.scalar(), 7);
            var vector = HostValue.longs(Shape.of(2), 3, 5);
            for (var input : List.of(scalar, vector, scalar)) {
                var output = function.run(List.of(input)).getFirst();
                assertEquals(input.descriptor(), output.descriptor());
                assertArrayEquals(input.toLongArray(), output.toLongArray());
            }
            assertEquals(2, function.specializationCount());
        }
    }

    @Test void rankCutsPassConcreteDescriptorsToLaterShapeValueStaging() {
        var x = Tensor.input(DataType.INT64, Shape.unranked());
        var unknown = Shape.unranked();
        var squeezed = new TensorProducer(new Operation.ShapeTransformFrom(unknown, Operation.ShapeTransform.SQUEEZE_ALL),
                List.of(x)).output(0);
        var transposed = new TensorProducer(new IndexOperation.Permute(List.of(Integer.MIN_VALUE)), List.of(squeezed)).output(0);
        var shape = new TensorProducer(new IndexOperation.ShapeOf(Integer.MIN_VALUE, Integer.MAX_VALUE), List.of(transposed)).output(0);
        var filled = new TensorProducer(new Operation.FullFromShape(unknown, ScalarValue.int64(9)), List.of(shape)).output(0);
        try (var runtime = XlaBackend.open();
             var function = Execution.on(runtime).function(transposed, shape, filled).inputs(x).compilePolymorphic(2)) {
            var inputs = List.of(HostValue.longs(Shape.of(2, 1, 3), 1, 2, 3, 4, 5, 6),
                    HostValue.longs(Shape.of(1, 6), 6, 5, 4, 3, 2, 1));
            for (int i : List.of(0, 1, 0)) {
                var outputs = function.run(List.of(inputs.get(i)));
                var expected = i == 0 ? Shape.of(3, 2) : Shape.of(6);
                assertEquals(expected, outputs.getFirst().descriptor().shape());
                assertArrayEquals(i == 0 ? new long[]{1, 4, 2, 5, 3, 6} : new long[]{6, 5, 4, 3, 2, 1},
                        outputs.getFirst().toLongArray());
                assertArrayEquals(expected.toLongArray(), outputs.get(1).toLongArray());
                assertEquals(expected, outputs.getLast().descriptor().shape());
                assertArrayEquals(new long[]{9, 9, 9, 9, 9, 9}, outputs.getLast().toLongArray());
            }
        }
    }

    @Test void rankCutRejectsIncompatibleDeclaredOutputBeforePublishingState() {
        var x = Tensor.input(DataType.INT64, Shape.unranked());
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var squeezed = new TensorProducer(new Operation.ShapeTransformFrom(Shape.of(3), Operation.ShapeTransform.SQUEEZE_ALL),
                List.of(x)).output(0);
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(squeezed, rng.add(ScalarValue.int64(1))))
                .withInputs(List.of(x, rng)));
        var schema = new StateSchema(List.of(new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        var graph = new StatefulGraph(captured, schema, List.of(new StateBinding(1, OptionalInt.of(1))), 1);
        var program = new ModelProgram(graph, Optional.empty(), Map.of());
        var initial = HostValue.longs(Shape.of(2), 0, 40);
        try (var runtime = XlaBackend.open();
             var session = new InferenceSession(runtime, runtime.uploadState(StateSnapshot.of(schema,
                     Map.of("rng", initial.toByteArray()))), program, null, null, ShapeBindings.empty(), TraceContext.disabled(), 2)) {
            var valid = HostValue.longs(Shape.of(1, 3), 1, 2, 3);
            assertArrayEquals(new long[]{1, 2, 3}, session.run(List.of(valid)).getFirst().toLongArray());
            var committed = session.snapshot();
            assertThrows(IllegalArgumentException.class,
                    () -> session.run(List.of(HostValue.longs(Shape.of(2, 2), 1, 2, 3, 4))));
            assertThrows(IllegalArgumentException.class,
                    () -> session.run(List.of(HostValue.longs(Shape.of(1, 2), 1, 2))));
            assertState(committed, session.snapshot());
            assertArrayEquals(new long[]{1, 2, 3}, session.run(List.of(valid)).getFirst().toLongArray());
            assertArrayEquals(new long[]{2, 42},
                    HostValue.copyOf(initial.descriptor(), session.snapshot().data("rng")).toLongArray());
        }
    }

    @Test void failedFrozenGraphSpecializationPublishesNoCacheEntryAndKeepsPriorVariantUsable() {
        var n = new DynamicDimension("N"); var m = new DynamicDimension("M");
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(n));
        Tensor shapeInput = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(m));
        try (var runtime = XlaBackend.open();
             var function = Execution.on(runtime).function(x.reshape(shapeInput.descriptor().shape()))
                     .inputs(x, shapeInput).compilePolymorphic(1)) {
            var two = HostValue.doubles(Shape.of(2), 1, 2);
            assertArrayEquals(new double[]{1, 2}, function.run(List.of(two, two)).getFirst().toDoubleArray());
            assertEquals(1, function.specializationCount());
            assertThrows(IllegalArgumentException.class, () -> function.run(List.of(two,
                    HostValue.doubles(Shape.of(3), 1, 2, 3))));
            assertEquals(1, function.specializationCount());
            assertArrayEquals(new double[]{1, 2}, function.run(List.of(two, two)).getFirst().toDoubleArray());
        }
    }

    @Test void rawFunctionSpecializesByAxesValuesAndKeepsItsCacheBounded() {
        var x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        var axes = Tensor.input(DataType.INT64, Shape.of(1));
        var shape = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()),
                DimensionExpressions.unknown(0, Optional.empty()));
        var computed = axes.add(io.github.pho001.synaptik.tensor.dtype.ScalarValue.int64(1));
        var result = new TensorProducer(new Operation.SumWithAxes(shape, true, false), List.of(x, computed)).output(0);
        var values = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        var rows = HostValue.longs(Shape.of(1), -2);
        var columns = HostValue.longs(Shape.of(1), -1);
        try (var runtime = XlaBackend.open()) {
            var builder = Execution.on(runtime).function(result).inputs(x, axes);
            assertThrows(IllegalArgumentException.class, builder::compile);
            try (var function = builder.compilePolymorphic(1)) {
                assertArrayEquals(new float[]{6, 15}, function.run(List.of(values, rows)).getFirst().toFloatArray());
                assertArrayEquals(new float[]{5, 7, 9}, function.run(List.of(values, columns)).getFirst().toFloatArray());
                assertThrows(IllegalArgumentException.class,
                        () -> function.run(List.of(values, HostValue.longs(Shape.of(1), 1))));
                assertEquals(1, function.specializationCount());
                assertArrayEquals(new float[]{6, 15}, function.run(List.of(values, rows)).getFirst().toFloatArray());
            }
        }
    }

    @Test void computedShapePreludeLendsDataAndDualUseShapeValuesToEachInvocation() {
        var x = Tensor.input(DataType.INT64, Shape.of(8));
        var data = x.add(ScalarValue.int64(1)).slice(new long[]{0}, new long[]{6}, new int[]{0}, new long[]{1});
        var axes = data.slice(new long[]{0}, new long[]{1}, new int[]{0}, new long[]{1});
        var tail = data.slice(new long[]{1}, new long[]{4}, new int[]{0}, new long[]{1});
        var shape = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()),
                DimensionExpressions.unknown(0, Optional.empty()));
        var sums = new TensorProducer(new Operation.SumWithAxes(shape, true, false),
                List.of(data.reshape(2, 3), axes)).output(0);
        var events = new ArrayList<TraceEvent>();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var function = Execution.on(runtime).function(sums, axes, tail).inputs(x).compilePolymorphic(1)) {
            for (int base : List.of(1, 3)) {
                var input = HostValue.longs(Shape.of(8), -1, base, base + 1, base + 2, base + 3, base + 4, 0, 0);
                events.clear();
                try (var argument = runtime.upload(input.descriptor(), input.data());
                     var result = function.execute(List.of(argument))) {
                    assertStageInvocations(events, List.of(1, 3), List.of(2, 3));
                    var output = result.forwardOutputs();
                    assertArrayEquals(new long[]{base + 3, 2 * base + 5, 2 * base + 7},
                            HostValue.adopt(output.get(0).descriptor(), output.get(0).toHost()).toLongArray());
                    assertArrayEquals(new long[]{0},
                            HostValue.adopt(output.get(1).descriptor(), output.get(1).toHost()).toLongArray());
                    assertArrayEquals(new long[]{base + 1, base + 2, base + 3},
                            HostValue.adopt(output.get(2).descriptor(), output.get(2).toHost()).toLongArray());
                }
            }
            assertEquals(1, function.specializationCount());
        }
    }

    @Test void computedShapePreludeReadsOldStateAndLendsAStatePublicationWithoutCommittingIt() {
        var offset = Tensor.input(DataType.INT64, Shape.of(1));
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        var update = rng.add(ScalarValue.int64(1));
        var axes = update.slice(new long[]{0}, new long[]{1}, new int[]{0}, new long[]{1}).add(offset);
        var shape = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()),
                DimensionExpressions.unknown(0, Optional.empty()));
        var sums = new TensorProducer(new Operation.SumWithAxes(shape, true, false), List.of(x, axes)).output(0);
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(sums, update)).withInputs(List.of(offset, rng, x)));
        var schema = new StateSchema(List.of(new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        var inference = new StatefulGraph(captured, schema, List.of(new StateBinding(1, OptionalInt.of(1))), 1);
        var program = new ModelProgram(inference, Optional.empty(), Map.of());
        var traceEvents = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(traceEvents::add);
        var initial = HostValue.longs(Shape.of(2), 0, 40);
        var values = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        var minusOne = HostValue.longs(Shape.of(1), -1);
        try (var runtime = XlaBackend.open(trace);
             var xDevice = runtime.upload(values.descriptor(), values.data());
             var offsetDevice = runtime.upload(minusOne.descriptor(), minusOne.data());
             var session = new InferenceSession(runtime, runtime.uploadState(StateSnapshot.of(schema,
                     Map.of("rng", initial.toByteArray()))), program, null, null, ShapeBindings.empty(), trace, 2)) {
            traceEvents.clear();
            try (var result = session.infer(List.of(offsetDevice, xDevice))) {
                assertStageInvocations(traceEvents, List.of(3, 4), List.of(2, 2));
                var output = result.outputs().getFirst();
                assertArrayEquals(new float[]{5, 7, 9}, HostValue.adopt(output.descriptor(), output.toHost()).toFloatArray());
            }
            var committed = session.snapshot();
            assertArrayEquals(new long[]{1, 41}, HostValue.copyOf(initial.descriptor(), committed.data("rng")).toLongArray());
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(HostValue.longs(Shape.of(1), 5), values)));
            assertState(committed, session.snapshot());
            assertArrayEquals(new float[]{6, 15}, session.run(List.of(minusOne, values)).getFirst().toFloatArray());
            assertArrayEquals(new long[]{2, 42},
                    HostValue.copyOf(initial.descriptor(), session.snapshot().data("rng")).toLongArray());
        }
    }

    @Test void chainedShapePreludesCarryBoundedDescriptorsAndReuseTheirVariants() {
        var x = Tensor.input(DataType.INT64, Shape.of(6));
        var request = Tensor.input(DataType.INT64, Shape.of(2));
        var rows = DimensionExpressions.unknown(0, Optional.empty());
        var columns = DimensionExpressions.unknown(0, Optional.empty());
        var matrix = new TensorProducer(new Operation.ReshapeFromShape(Shape.ofDimensions(rows, columns), true),
                List.of(x, request.add(ScalarValue.int64(1)))).output(0);
        var clippedRows = DimensionExpressions.unknown(0, Optional.of(rows));
        var slice = new Operation.SliceAxis(0, 1, new Operation.SliceBound(1, Optional.empty()),
                new Operation.SliceBound(Long.MAX_VALUE, Optional.empty()));
        var clipped = new TensorProducer(new Operation.SliceByDescriptor(Shape.ofDimensions(clippedRows, columns), List.of(slice)),
                List.of(matrix)).output(0);
        var size = new TensorProducer(new IndexOperation.ShapeOf(0, 1), List.of(clipped)).output(0);
        var filled = new TensorProducer(new Operation.FullFromShape(
                Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())), ScalarValue.int64(7)),
                List.of(size)).output(0);
        var events = new ArrayList<TraceEvent>();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var function = Execution.on(runtime).function(filled, clipped.add(ScalarValue.int64(10)))
                     .inputs(x, request).compilePolymorphic(2)) {
            int invocation = 0;
            for (int rowCount : List.of(2, 2, 3, 2, 6)) {
                int columnCount = 6 / rowCount;
                var values = new long[]{0, 1, 2, 3, 4, 5 + invocation};
                var input = HostValue.longs(Shape.of(6), values);
                var target = HostValue.longs(Shape.of(2), rowCount - 1, columnCount - 1);
                events.clear();
                try (var data = runtime.upload(input.descriptor(), input.data());
                     var control = runtime.upload(target.descriptor(), target.data());
                     var result = function.execute(List.of(data, control))) {
                    assertStageInvocations(events, List.of(2, 3, 3), List.of(1, 3, 2), List.of(16L, 8L));
                    if (invocation == 1 || invocation == 3)
                        assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.COMPILE));
                    var outputs = result.forwardOutputs();
                    var expectedFill = new long[rowCount - 1];
                    java.util.Arrays.fill(expectedFill, 7);
                    assertArrayEquals(expectedFill,
                            HostValue.adopt(outputs.getFirst().descriptor(), outputs.getFirst().toHost()).toLongArray());
                    var trimmed = outputs.getLast();
                    assertEquals(Shape.of(rowCount - 1, columnCount), trimmed.descriptor().shape());
                    var expectedData = java.util.Arrays.stream(values, columnCount, values.length).map(i -> i + 10).toArray();
                    assertArrayEquals(expectedData, HostValue.adopt(trimmed.descriptor(), trimmed.toHost()).toLongArray());
                }
                invocation++;
                assertTrue(function.specializationCount() <= 2);
            }
            assertEquals(2, function.specializationCount());
        }
    }

    @Test void chainedShapePreludesBorrowOldStateAndCommitOnceAfterAllDecisions() {
        var offset = Tensor.input(DataType.INT64, Shape.of(1));
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var update = rng.add(ScalarValue.int64(1));
        var size = update.slice(new long[]{0}, new long[]{1}, new int[]{0}, new long[]{1}).add(offset);
        var variable = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()));
        var iota = new TensorProducer(new Operation.IotaFromSize(variable), List.of(size)).output(0);
        var extent = new TensorProducer(new IndexOperation.ShapeOf(0, 1), List.of(iota)).output(0);
        var output = new TensorProducer(new Operation.FullFromShape(
                Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())), ScalarValue.int64(7)),
                List.of(extent)).output(0);
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(output, update)).withInputs(List.of(offset, rng)));
        var schema = new StateSchema(List.of(new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        var inference = new StatefulGraph(captured, schema, List.of(new StateBinding(1, OptionalInt.of(1))), 1);
        var program = new ModelProgram(inference, Optional.empty(), Map.of());
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        var initial = HostValue.longs(Shape.of(2), 0, 40);
        var zero = HostValue.longs(Shape.of(1), 0);
        try (var runtime = XlaBackend.open(trace);
             var argument = runtime.upload(zero.descriptor(), zero.data());
             var session = new InferenceSession(runtime, runtime.uploadState(StateSnapshot.of(schema,
                     Map.of("rng", initial.toByteArray()))), program, null, null, ShapeBindings.empty(), trace, 2)) {
            for (int expectedSize : List.of(1, 2)) {
                events.clear();
                try (var result = session.infer(List.of(argument))) {
                    assertStageInvocations(events, List.of(2, 4, 3), List.of(2, 3, 2), List.of(8L, 8L));
                    var value = result.outputs().getFirst();
                    var expected = new long[expectedSize];
                    java.util.Arrays.fill(expected, 7);
                    assertArrayEquals(expected, HostValue.adopt(value.descriptor(), value.toHost()).toLongArray());
                }
                assertArrayEquals(new long[]{expectedSize, 40 + expectedSize},
                        HostValue.copyOf(initial.descriptor(), session.snapshot().data("rng")).toLongArray());
            }
            var committed = session.snapshot();
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(HostValue.longs(Shape.of(1), -5))));
            assertState(committed, session.snapshot());
        }
    }

    private static void assertStageInvocations(List<TraceEvent> events, List<Integer> inputs, List<Integer> outputs) {
        assertStageInvocations(events, inputs, outputs, List.of(8L));
    }

    private static void assertStageInvocations(List<TraceEvent> events, List<Integer> inputs, List<Integer> outputs,
                                               List<Long> downloaded) {
        var executions = events.stream().filter(event -> event.phase() == TracePhase.EXECUTE)
                .map(event -> (TracePayload.Execution) event.payload().orElseThrow()).toList();
        assertEquals(inputs, executions.stream().map(TracePayload.Execution::inputCount).toList());
        assertEquals(outputs, executions.stream().map(TracePayload.Execution::outputCount).toList());
        assertEquals(downloaded, events.stream().filter(event -> event.phase() == TracePhase.DEVICE_TO_HOST)
                .map(event -> ((TracePayload.Transfer) event.payload().orElseThrow()).byteCount()).toList());
        assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.DEVICE_TO_DEVICE));
    }

    @Test void trainingSpecializesUnrankedInputsBeforeInspectingDimensions() {
        var input = Tensor.input(DataType.INT64, Shape.unranked());
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(input)).withInputs(List.of(input)));
        var graph = new StatefulGraph(captured, new StateSchema(List.of()), List.of(), 1);
        assertTrue(StatefulSpecializations.needsSpecialization(graph, ShapeBindings.empty()));
    }

    @Test void trainingSpecializationWalksClampedShiftInputs() {
        var n = new DynamicDimension("N");
        var shift = DimensionExpressions.clampedShift(n, -3);
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(shift));
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(input)).withInputs(List.of(input)));
        var graph = new StatefulGraph(captured, new StateSchema(List.of()), List.of(), 1);

        assertTrue(StatefulSpecializations.needsSpecialization(graph, ShapeBindings.empty()));
        assertFalse(StatefulSpecializations.needsSpecialization(graph, new ShapeBindings(Map.of(n, 2L))));
        assertFalse(StatefulSpecializations.needsSpecialization(graph, new ShapeBindings(Map.of(shift, 0L))));
    }

    @Test void trainingSpecializationWalksExactQuotientEqualityAndRangeInputs() {
        var n = new DynamicDimension("N");
        var m = new DynamicDimension("M");
        var fixed = new ShapeBindings(Map.of(n, 4L, m, 4L));
        for (Dimension dimension : List.of(DimensionExpressions.exactDivide(n, m),
                DimensionExpressions.equalityCheck(n, m), DimensionExpressions.rangeLength(n, 0, m, 1, 1))) {
            var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(dimension));
            var captured = GraphCapture.capture(CaptureRequest.forward(List.of(input)).withInputs(List.of(input)));
            var graph = new StatefulGraph(captured, new StateSchema(List.of()), List.of(), 1);
            assertTrue(StatefulSpecializations.needsSpecialization(graph, new ShapeBindings(Map.of(n, 4L))));
            assertTrue(StatefulSpecializations.needsSpecialization(graph, new ShapeBindings(Map.of(m, 4L))));
            assertFalse(StatefulSpecializations.needsSpecialization(graph, fixed));
        }
    }

    @Test void templateTrainingAndInferenceReloadWithoutRecaptureOrFreezingLastShape() throws Exception {
        var batch = new DynamicDimension("batch");
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.ofDimensions(batch, new StaticDimension(1)));
        Model model = Model.builder().input(descriptor).precision(PrecisionPolicy.FLOAT64)
                .linear(Tensor.input(DataType.FLOAT64, Shape.of(1, 1))).build();
        var initial = model.initialState(Map.of("layers/0/weight", HostValue.doubles(Shape.of(1, 1), 1).toByteArray()));
        var captures = new AtomicInteger();
        Path path = directory.resolve("template.synmodel");
        io.github.pho001.synaptik.state.StateSnapshot saved;
        io.github.pho001.synaptik.state.StateSnapshot expected;
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        try (var runtime = XlaBackend.open(trace); var session = Execution.on(runtime, trace).training(model)
                .initialState(initial).objective(descriptor, (p, target) -> {
                    captures.incrementAndGet(); var error = p.sub(target); return error.mul(error).sum();
                }).optimizer(new Sgd(.01, .5, 0)).compile()) {
            assertTrue(session.isPolymorphic());
            session.run(batch(1));
            events.clear();
            session.run(batch(1));
            assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.LOWER));
            session.run(batch(3));
            saved = session.snapshot();
            session.save(path);
            assertTrue(session.program().dimensions().isEmpty());
            int count = captures.get();
            session.run(batch(2)); expected = session.snapshot();
            assertEquals(count, captures.get());
        }
        int count = captures.get();
        try (var runtime = XlaBackend.open();
             var session = Execution.on(runtime).load(path).compileTraining();
             var inference = Execution.on(runtime).load(path).compileInference()) {
            assertState(saved, session.snapshot());
            session.run(batch(2)); assertState(expected, session.snapshot());
            for (int size : new int[]{1, 4, 2}) assertEquals(size,
                    inference.run(List.of(batch(size).getFirst())).getFirst().toDoubleArray().length);
            assertTrue(inference.artifact().program().dimensions().isEmpty());
            assertEquals(count, captures.get());
        }
        try (var runtime = XlaBackend.open(); var fixed = Execution.on(runtime).load(path)
                .shapes(new ShapeBindings(Map.of(batch, 2L))).compileTraining()) {
            fixed.run(batch(2));
            var before = fixed.snapshot();
            assertThrows(IllegalArgumentException.class, () -> fixed.run(batch(3)));
            assertState(before, fixed.snapshot());
            assertEquals(Map.of(batch, 2L), fixed.artifact().program().dimensions());
        }
    }

    @Test void hostInferenceLowersOncePerRetainedSignatureAndRejectsBadShapesBeforeUpload() {
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("N")));
        var y = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("M")));
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(x.reshape(y.descriptor().shape()).add(y)))
                .withInputs(List.of(x, y)));
        var schema = new StateSchema(List.of());
        var program = new ModelProgram(new StatefulGraph(graph, schema, List.of(), 1), Optional.empty(), Map.of());
        var artifact = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
        var two = List.of(HostValue.floats(Shape.of(2), 1, 2), HostValue.floats(Shape.of(2), 3, 5));
        var three = List.of(HostValue.floats(Shape.of(3), 2, 4, 6), HostValue.floats(Shape.of(3), 1, 3, 5));
        for (String provider : List.of("xla", "iree")) {
            var events = new ArrayList<TraceEvent>();
            var trace = TraceContext.of(events::add);
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider), trace);
                 var session = Execution.on(runtime, trace).load(artifact).specializationLimit(2).compileInference()) {
                events.clear();
                assertArrayEquals(new float[]{4, 7}, session.run(two).getFirst().toFloatArray(), provider);
                assertArrayEquals(new float[]{3, 7, 11}, session.run(three).getFirst().toFloatArray(), provider);
                assertArrayEquals(new float[]{4, 7}, session.run(two).getFirst().toFloatArray(), provider);
                assertArrayEquals(new float[]{4, 7}, session.run(two).getFirst().toFloatArray(), provider);
                assertEquals(2L, events.stream().filter(event -> event.phase() == TracePhase.LOWER).count(), provider);

                events.clear();
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(two.getFirst(), three.getLast())));
                assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.HOST_TO_DEVICE));
                events.clear();
                assertArrayEquals(new float[]{3, 7, 11}, session.run(three).getFirst().toFloatArray(), provider);
                assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.LOWER));
            }
        }
    }

    @Test void fixedInferenceUsesMultipleOverridesAndRestoresDefaultsOnBothProviders() {
        var scale = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var data = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var bias = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(data.mul(scale).add(bias)))
                .withInputs(List.of(scale, data, bias)));
        var schema = new StateSchema(List.of(new StateEntry("buffer/bias", StateRole.BUFFER, bias.descriptor()),
                new StateEntry("buffer/scale", StateRole.BUFFER, scale.descriptor())));
        var graph = new StatefulGraph(captured, schema, List.of(new StateBinding(2, OptionalInt.empty()),
                new StateBinding(0, OptionalInt.empty())), 1);
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(List.of("data"), List.of("out"))
                .withInputDefaults(List.of(new ModelProgram.InputDefault(0, "scale", "buffer/scale"),
                        new ModelProgram.InputDefault(2, "bias", "buffer/bias")));
        var state = StateSnapshot.of(schema, Map.of(
                "buffer/bias", HostValue.floats(Shape.scalar(), 1).toByteArray(),
                "buffer/scale", HostValue.floats(Shape.scalar(), 2).toByteArray()));
        var artifact = new ModelArtifact(program, state);
        var values = List.of(HostValue.floats(Shape.of(2), 3, 4));
        var overrides = Map.of("scale", HostValue.floats(Shape.scalar(), 5),
                "bias", HostValue.floats(Shape.scalar(), -2));
        for (String provider : List.of("xla", "iree")) {
            var events = new ArrayList<TraceEvent>();
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider), TraceContext.of(events::add));
                 var session = Execution.on(runtime).load(artifact).shapes(ShapeBindings.empty()).compileInference()) {
                assertFalse(session.isPolymorphic());
                assertEquals(program.inputDefaults(), session.program().inputDefaults());
                assertEquals(List.of(data.descriptor()), session.inputDescriptors());
                events.clear();
                assertThrows(IllegalArgumentException.class, () -> session.run(values, Map.of("data", values.getFirst())));
                assertThrows(IllegalArgumentException.class, () -> session.run(values, Map.of("scale", overrides.get("scale"),
                        "bias", HostValue.ints(Shape.scalar(), 1))));
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(HostValue.floats(Shape.of(1, 2), 3, 4)), overrides));
                assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.HOST_TO_DEVICE));
                assertArrayEquals(new float[]{13, 18}, session.run(values, overrides).getFirst().toFloatArray(), provider);
                assertEquals(3, events.stream().filter(event -> event.phase() == TracePhase.HOST_TO_DEVICE).count());
                assertEquals(1, events.stream().filter(event -> event.phase() == TracePhase.DEVICE_TO_HOST).count());
                assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.DEVICE_TO_DEVICE));
                assertArrayEquals(new float[]{7, 9}, session.run(values, Map.of()).getFirst().toFloatArray(), provider);
                assertState(state, session.snapshot());
            }
        }
    }

    @Test void shapeDiscoverySeesOverridesButOnlyRngCommitsOnBothProviders() {
        var axis = Tensor.input(DataType.INT64, Shape.of(1));
        var scale = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var x = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var shape = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()),
                DimensionExpressions.unknown(0, Optional.empty()));
        var sums = new TensorProducer(new Operation.SumWithAxes(shape, true, false), List.of(x, axis)).output(0);
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(sums.mul(scale), rng.add(ScalarValue.int64(1))))
                .withInputs(List.of(axis, x, scale, rng)));
        var schema = new StateSchema(List.of(new StateEntry("buffer/axis", StateRole.BUFFER, axis.descriptor()),
                new StateEntry("buffer/scale", StateRole.BUFFER, scale.descriptor()),
                new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        var graph = new StatefulGraph(captured, schema, List.of(new StateBinding(0, OptionalInt.empty()),
                new StateBinding(2, OptionalInt.empty()), new StateBinding(3, OptionalInt.of(1))), 1);
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(List.of("x"), List.of("out"))
                .withInputDefaults(List.of(new ModelProgram.InputDefault(0, "axis", "buffer/axis"),
                        new ModelProgram.InputDefault(2, "scale", "buffer/scale")));
        var state = StateSnapshot.of(schema, Map.of(
                "buffer/axis", HostValue.longs(Shape.of(1), 0).toByteArray(),
                "buffer/scale", HostValue.floats(Shape.scalar(), 2).toByteArray(),
                "rng", HostValue.longs(Shape.of(2), 0, 40).toByteArray()));
        var artifact = new ModelArtifact(program, state);
        var values = List.of(HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6));
        for (String provider : List.of("xla", "iree")) {
            var events = new ArrayList<TraceEvent>();
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider), TraceContext.of(events::add));
                 var session = Execution.on(runtime).load(artifact).specializationLimit(2).compileInference()) {
                assertTrue(session.isPolymorphic());
                events.clear();
                assertThrows(IllegalArgumentException.class, () -> session.run(values,
                        Map.of("axis", HostValue.longs(Shape.scalar(), 1))));
                assertThrows(IllegalArgumentException.class, () -> session.run(
                        List.of(HostValue.floats(Shape.of(3, 2), 1, 2, 3, 4, 5, 6)),
                        Map.of("axis", HostValue.longs(Shape.of(1), 1))));
                assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.HOST_TO_DEVICE));
                assertThrows(IllegalArgumentException.class, () -> session.run(values,
                        Map.of("axis", HostValue.longs(Shape.of(1), 5))));
                assertState(state, session.snapshot());
                var overridden = session.run(values, Map.of("axis", HostValue.longs(Shape.of(1), 1),
                        "scale", HostValue.floats(Shape.scalar(), 3))).getFirst();
                assertEquals(Shape.of(2, 1), overridden.descriptor().shape());
                assertArrayEquals(new float[]{18, 45}, overridden.toFloatArray(), provider);
                var committed = session.snapshot();
                assertArrayEquals(new long[]{1, 41}, HostValue.copyOf(rng.descriptor(), committed.data("rng")).toLongArray());
                assertEquals(-1L, state.data("buffer/axis").mismatch(committed.data("buffer/axis")));
                assertEquals(-1L, state.data("buffer/scale").mismatch(committed.data("buffer/scale")));
                assertArrayEquals(new float[]{10, 14, 18}, session.run(values).getFirst().toFloatArray(), provider);
                assertArrayEquals(new long[]{2, 42},
                        HostValue.copyOf(rng.descriptor(), session.snapshot().data("rng")).toLongArray());
            }
        }
    }

    private static List<HostValue> batch(int size) {
        double[] values = new double[size]; java.util.Arrays.fill(values, .25);
        return List.of(HostValue.doubles(Shape.of(size, 1), values), HostValue.doubles(Shape.of(size, 1), new double[size]));
    }
    private static void assertState(io.github.pho001.synaptik.state.StateSnapshot expected,
                                    io.github.pho001.synaptik.state.StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE),
                actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
    }
}
