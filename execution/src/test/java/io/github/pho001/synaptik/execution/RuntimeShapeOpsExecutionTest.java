package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.ops.IndexOps;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import io.github.pho001.synaptik.tensor.ops.RangeOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeSliceWindow;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class RuntimeShapeOpsExecutionTest {
    private static final List<String> PROVIDERS = List.of("xla", "iree");

    @Test void symbolicAxisReversalUsesTheSamePermutationForThePullback() {
        var shape = Shape.ofDimensions(new DynamicDimension("rows"), new StaticDimension(3));
        var data = Tensor.input(DataType.FLOAT32, shape);
        var seed = Tensor.input(data.descriptor());
        var output = data.flip(-1, 0);
        var gradient = Autograd.vjp(output, seed).get(data);
        for (String provider : PROVIDERS) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var session = Execution.on(runtime).function(output, gradient).inputs(data, seed).compilePolymorphic()) {
            var result = session.run(List.of(HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6),
                    HostValue.floats(Shape.of(2, 3), 10, 20, 30, 40, 50, 60)));
            assertArrayEquals(new float[]{6, 5, 4, 3, 2, 1}, result.getFirst().toFloatArray(), provider);
            assertArrayEquals(new float[]{60, 50, 40, 30, 20, 10}, result.getLast().toFloatArray(), provider);
            var empty = HostValue.floats(Shape.of(0, 3));
            for (var value : session.run(List.of(empty, empty)))
                assertEquals(empty.descriptor(), value.descriptor(), provider);
        }
    }

    @Test void descriptorSlicePullbackUsesItsSymbolicEndAndDoesNotWriteUnselectedLanes() {
        var width = new DynamicDimension("width");
        var data = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(width));
        var bound = new Operation.SliceAxis(0, 2, new Operation.SliceBound(1, Optional.empty()),
                new Operation.SliceBound(-1, Optional.of(width)));
        var one = ScalarValue.int64(1);
        var result = RuntimeShapeOps.descriptorSlice(data, List.of(bound), Tensor.full(Shape.of(1), one),
                RuntimeShapeOps.shape(data).sub(one));
        var derivative = Autograd.grad(result.mul(result).sum(), data);
        for (String provider : PROVIDERS) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var session = Execution.on(runtime).function(result, derivative).inputs(data).compilePolymorphic()) {
            var wide = session.run(List.of(HostValue.floats(Shape.of(6), 1, 2, 3, 4, 5, 6)));
            assertArrayEquals(new float[]{2, 4}, wide.getFirst().toFloatArray(), provider);
            assertArrayEquals(new float[]{0, 4, 0, 8, 0, 0}, wide.getLast().toFloatArray(), provider);
            var narrow = session.run(List.of(HostValue.floats(Shape.of(4), 1, 2, 3, 4)));
            assertArrayEquals(new float[]{2}, narrow.getFirst().toFloatArray(), provider);
            assertArrayEquals(new float[]{0, 4, 0, 0}, narrow.getLast().toFloatArray(), provider);
            var empty = session.run(List.of(HostValue.floats(Shape.of(1), Float.NaN)));
            assertEquals(Shape.of(0), empty.getFirst().descriptor().shape(), provider);
            assertArrayEquals(new float[]{0}, empty.getLast().toFloatArray(), provider);
        }
    }

    @Test void indexedPoolAdjointDiscardsOnlyTheAbsentWinner() {
        var shape = Shape.of(1, 1, 1);
        var data = Tensor.input(DataType.FLOAT32, shape);
        var indices = Tensor.input(DataType.INT64, shape);
        var seed = Tensor.input(data.descriptor());
        var gradient = PoolingOps.indexedMaxPoolAdjoint(data, indices, seed, false);
        for (var provider : PROVIDERS) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var session = Execution.on(runtime).function(gradient).inputs(data, indices, seed).compilePolymorphic()) {
            var input = HostValue.floats(shape, 11);
            var nonfinite = HostValue.floats(shape, Float.NaN);
            var result = session.run(List.of(input, HostValue.longs(shape, -1), nonfinite));
            assertArrayEquals(new float[]{0}, result.getFirst().toFloatArray(), provider);
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(input, HostValue.longs(shape, -2), nonfinite)), provider);
            result = session.run(List.of(input, HostValue.longs(shape, 0), HostValue.floats(shape, 3)));
            assertArrayEquals(new float[]{3}, result.getFirst().toFloatArray(), provider);
        }
    }

    @Test void twoRuntimeSlicesKeepTheirChecksWhenOnlyShapeIsPublished() {
        var data = Tensor.input(DataType.INT64, Shape.of(4, 5));
        var starts = Tensor.input(DataType.INT64, Shape.of(2));
        var ends = Tensor.input(DataType.INT64, Shape.of(2));
        var axes = Tensor.input(DataType.INT64, Shape.of(2));
        var steps = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("steps")));
        var nextStart = Tensor.input(DataType.INT64, Shape.of(1));
        var nextStep = Tensor.input(DataType.INT64, Shape.of(1));
        var first = RuntimeShapeOps.slice(data, starts, ends, axes, steps);
        var nextEnd = Tensor.where(nextStep.greaterThan(Tensor.scalar(ScalarValue.int64(0))), RuntimeShapeOps.shape(first, 0, 1),
                Tensor.full(Shape.of(1), ScalarValue.int64(Long.MIN_VALUE)));
        var second = RuntimeShapeOps.slice(first, nextStart, nextEnd, null, nextStep);
        var shapeOnly = RuntimeShapeOps.shape(second.add(ScalarValue.int64(1)));
        assertEquals(2, first.descriptor().shape().rank());
        assertEquals(2, second.descriptor().shape().rank());
        assertEquals(Shape.of(2), shapeOnly.descriptor().shape());
        var values = HostValue.longs(Shape.of(4, 5),
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20);
        var ascending = List.of(values, vector(0, 0), vector(4, 5), vector(0, 1), vector(1, 2), vector(1), vector(2));
        var descending = List.of(values, vector(-1, 4), vector(Long.MIN_VALUE, 0), vector(-2, -1), vector(-1, -2), vector(-1), vector(-2));
        var empty = List.of(values, vector(0, 3), vector(4, 2), vector(0, 1), vector(1, 1), vector(0), vector(1));
        for (String provider : PROVIDERS) {
            var events = new ArrayList<TraceEvent>();
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider), TraceContext.of(events::add));
                 var function = Execution.on(runtime).function(shapeOnly).inputs(data, starts, ends, axes, steps, nextStart, nextStep)
                         .compilePolymorphic(8)) {
                assertArrayEquals(new long[]{2, 3}, function.run(ascending).getFirst().toLongArray(), provider);
                assertArrayEquals(new long[]{2, 2}, function.run(descending).getFirst().toLongArray(), provider);
                assertArrayEquals(new long[]{4, 0}, function.run(empty).getFirst().toLongArray(), provider);
                assertThrows(IllegalArgumentException.class, () -> function.run(replace(ascending, 3, vector(0, -2))));
                assertThrows(IllegalArgumentException.class, () -> function.run(replace(ascending, 3, vector(0, Long.MAX_VALUE))));
                assertThrows(IllegalArgumentException.class, () -> function.run(replace(ascending, 4, vector(0, 2))));
                assertThrows(IllegalArgumentException.class, () -> function.run(replace(ascending, 4, vector(1))));
                assertThrows(IllegalArgumentException.class, () -> function.run(replace(ascending, 4, vector(1, 2, 3))));
                assertThrows(IllegalArgumentException.class, () -> function.run(replace(ascending, 6, vector(0))));
                events.clear();
                assertArrayEquals(new long[]{2, 3}, function.run(ascending).getFirst().toLongArray(), provider);
                assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.COMPILE), provider);
                assertTrue(events.stream().filter(event -> event.phase() == TracePhase.DEVICE_TO_HOST)
                        .map(event -> (TracePayload.Transfer) event.payload().orElseThrow())
                        .allMatch(transfer -> transfer.byteCount() <= 2 * Long.BYTES), provider);
            }
        }
    }

    @Test void unitSliceWindowKeepsClippedReverseGeometryAndExcludesMaskedNan() {
        var shape = Shape.ofDimensions(new StaticDimension(2), new DynamicDimension("columns"));
        var data = Tensor.input(DataType.FLOAT32, shape);
        var starts = Tensor.input(DataType.INT64, Shape.of(1));
        var ends = Tensor.input(DataType.INT64, Shape.of(1));
        var last = Tensor.full(Shape.of(1), ScalarValue.int64(-1));
        var window = new RuntimeSliceWindow(data, starts, ends, new long[]{-1}, new long[]{-1},
                () -> RuntimeShapeOps.slice(data, starts, ends, last, last));
        var masked = window.masked(ScalarValue.float32(0)).sum(-1, false);
        var means = window.reduce(Operation.ReduceKind.MEAN, new int[]{-1}, false, tensor -> tensor.mean(-1, false));
        var actual = window.materialize();
        var columns = HostValue.floats(Shape.of(2, 4), 1, 2, 3, Float.NaN, 5, 6, 7, Float.NaN);
        for (String provider : PROVIDERS) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var session = Execution.on(runtime).function(window.shape(0, 2), window.size(), window.count(new int[]{-1}),
                        masked, means, actual).inputs(data, starts, ends).compilePolymorphic()) {
            var result = session.run(List.of(columns, vector(2), vector(Long.MIN_VALUE)));
            assertArrayEquals(new long[]{2, 3}, result.get(0).toLongArray(), provider);
            assertArrayEquals(new long[]{6}, result.get(1).toLongArray(), provider);
            assertArrayEquals(new long[]{3}, result.get(2).toLongArray(), provider);
            assertArrayEquals(new float[]{6, 18}, result.get(3).toFloatArray(), provider);
            assertArrayEquals(new float[]{2, 6}, result.get(4).toFloatArray(), provider);
            assertArrayEquals(new float[]{3, 2, 1, 7, 6, 5}, result.getLast().toFloatArray(), provider);
            for (var inputs : List.of(List.of(columns, vector(0), vector(0)),
                    List.of(HostValue.floats(Shape.of(2, 0)), vector(0), vector(Long.MIN_VALUE)))) {
                var empty = session.run(inputs);
                assertArrayEquals(new long[]{2, 0}, empty.getFirst().toLongArray(), provider);
                assertArrayEquals(new float[]{0, 0}, empty.get(3).toFloatArray(), provider);
                assertArrayEquals(new float[]{Float.NaN, Float.NaN}, empty.get(4).toFloatArray(), provider);
                assertEquals(Shape.of(2, 0), empty.getLast().descriptor().shape(), provider);
            }
        }
    }

    @Test void reshapeRankComesFromTheRequestVectorAndRankZeroIsNotUnranked() {
        var data = Tensor.input(DataType.INT64, Shape.unranked());
        var sizes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("targetRank")));
        var reshaped = RuntimeShapeOps.reshape(data, sizes, false);
        var shape = RuntimeShapeOps.shape(reshaped);
        assertFalse(reshaped.descriptor().shape().isRanked());
        assertEquals(1, shape.descriptor().shape().rank());
        var matrix = HostValue.longs(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var function = Execution.on(runtime).function(reshaped, shape).inputs(data, sizes).compilePolymorphic(8)) {
                assertReshape(Shape.of(3, 2), matrix, function.run(List.of(matrix, vector(3, 2))));
                assertReshape(Shape.of(6), matrix, function.run(List.of(matrix, vector(6))));
                assertReshape(Shape.of(2, 3), matrix, function.run(List.of(matrix, vector(0, -1))));
                assertThrows(IllegalArgumentException.class, () -> function.run(List.of(matrix, vector(2, 3, 0))));
                assertThrows(IllegalArgumentException.class, () -> function.run(List.of(matrix, vector(4, -1))));
                assertThrows(IllegalArgumentException.class, () -> function.run(List.of(matrix, vector(-1, -1))));
                assertThrows(IllegalArgumentException.class, () -> function.run(List.of(matrix, vector(Long.MAX_VALUE, 2))));
                var scalarInput = vector(7);
                assertReshape(Shape.scalar(), scalarInput, function.run(List.of(scalarInput, vector())));
                assertReshape(Shape.of(6), matrix, function.run(List.of(matrix, vector(6))));
            }
        }
    }

    @Test void literalZeroReshapeKeepsEmptyExtentsAndRejectsAmbiguousInference() {
        var data = Tensor.input(DataType.INT64, Shape.of(0, 3));
        var sizes = Tensor.input(DataType.INT64, Shape.of(2));
        var reshaped = RuntimeShapeOps.reshape(data, sizes, true);
        var empty = HostValue.longs(Shape.of(0, 3));
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var function = Execution.on(runtime).function(reshaped, RuntimeShapeOps.shape(reshaped))
                         .inputs(data, sizes).compilePolymorphic(2)) {
                assertReshape(Shape.of(2, 0), empty, function.run(List.of(empty, vector(2, 0))));
                assertThrows(IllegalArgumentException.class, () -> function.run(List.of(empty, vector(0, -1))));
                assertReshape(Shape.of(0, 3), empty, function.run(List.of(empty, vector(0, 3))));
            }
        }
    }

    @Test void integerAndFloatingRangesValidateRuntimeLengths() {
        var first = Tensor.input(DataType.INT64, Shape.scalar());
        var last = Tensor.input(DataType.INT64, Shape.scalar());
        var delta = Tensor.input(DataType.INT64, Shape.scalar());
        var integerRange = RangeOps.range(first, last, delta);
        var start = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var limit = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var step = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var floatingRange = RangeOps.range(start, limit, step);
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var integers = Execution.on(runtime).function(integerRange).inputs(first, last, delta).compilePolymorphic(4);
                 var floats = Execution.on(runtime).function(floatingRange).inputs(start, limit, step).compilePolymorphic(4)) {
                assertArrayEquals(new long[]{Long.MAX_VALUE, -1}, integers.run(integerBounds(Long.MAX_VALUE, Long.MIN_VALUE, Long.MIN_VALUE))
                        .getFirst().toLongArray(), provider);
                assertArrayEquals(new long[]{Long.MIN_VALUE, -1, Long.MAX_VALUE - 1},
                        integers.run(integerBounds(Long.MIN_VALUE, Long.MAX_VALUE, Long.MAX_VALUE)).getFirst().toLongArray(), provider);
                assertArrayEquals(new long[0], integers.run(integerBounds(0, 5, -1)).getFirst().toLongArray(), provider);
                assertThrows(IllegalArgumentException.class, () -> integers.run(integerBounds(0, 5, 0)));
                assertThrows(IllegalArgumentException.class, () -> integers.run(integerBounds(Long.MIN_VALUE, Long.MAX_VALUE, 1)));
                assertArrayEquals(new long[]{0, 2, 4}, integers.run(integerBounds(0, 5, 2)).getFirst().toLongArray(), provider);
                assertArrayEquals(new double[]{1.5, 1, 0.5}, floats.run(floatingBounds(1.5, 0, -0.5)).getFirst().toDoubleArray(), provider);
                assertArrayEquals(new double[0], floats.run(floatingBounds(1, 5, -0.5)).getFirst().toDoubleArray(), provider);
                assertThrows(IllegalArgumentException.class, () -> floats.run(floatingBounds(0, 5, -0.0)));
                assertThrows(IllegalArgumentException.class, () -> floats.run(floatingBounds(Double.NaN, 5, 1)));
                assertThrows(IllegalArgumentException.class, () -> floats.run(floatingBounds(0, 0x1p63, 1)));
                assertArrayEquals(new double[]{0, 0.5}, floats.run(floatingBounds(0, 1, 0.5)).getFirst().toDoubleArray(), provider);
            }
        }
    }

    @Test void topKUsesExistingStoredBitOrderingAndReturnsExactlyTheChosenPayloads() {
        var input = Tensor.input(DataType.FLOAT32, Shape.of(7));
        var k = Tensor.input(DataType.INT64, Shape.of(1));
        var result = RuntimeShapeOps.topK(input, k, -1, true, true);
        int[] bits = {0x80000001, 0x80000000, 0x7fc11111, 0, 0xffc22222, 0x80000001, 1};
        var floats = new float[bits.length];
        for (int i = 0; i < bits.length; i++) floats[i] = Float.intBitsToFloat(bits[i]);
        var data = HostValue.floats(Shape.of(bits.length), floats);
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var function = Execution.on(runtime).function(result.values(), result.indices()).inputs(input, k)
                         .compilePolymorphic(2)) {
                assertTopK(bits, function.run(List.of(data, vector(2))), 2, 4);
                assertTopK(bits, function.run(List.of(data, vector(6))), 2, 4, 6, 3, 1, 0);
                assertThrows(IllegalArgumentException.class, () -> function.run(List.of(data, vector(0))));
                assertThrows(IllegalArgumentException.class, () -> function.run(List.of(data, vector(8))));
                assertTopK(bits, function.run(List.of(data, vector(2))), 2, 4);
            }
        }
    }

    @Test void dynamicReductionAndFillDistinguishEmptyAxesFromAnEmptyResultShape() {
        var data = Tensor.input(DataType.INT64, Shape.of(2, 2));
        var axes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("axisCount")));
        var reduced = RuntimeShapeOps.reduce(data, axes, Operation.ReduceKind.SUM, false, true);
        var filled = RuntimeShapeOps.full(RuntimeShapeOps.shape(reduced), ScalarValue.int64(9));
        var axis = Tensor.input(DataType.INT64, Shape.scalar());
        var cumulative = RuntimeShapeOps.cumulative(data, axis, false, true, true);
        var values = HostValue.longs(Shape.of(2, 2), 1, 2, 3, 4);
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var function = Execution.on(runtime).function(reduced, filled, cumulative).inputs(data, axes, axis).compilePolymorphic(4)) {
                var outputs = function.run(List.of(values, vector(), HostValue.longs(Shape.scalar(), -1)));
                assertArrayEquals(new long[]{1, 2, 3, 4}, outputs.get(0).toLongArray());
                assertEquals(Shape.of(2, 2), outputs.get(1).descriptor().shape());
                assertArrayEquals(new long[]{9, 9, 9, 9}, outputs.get(1).toLongArray());
                assertArrayEquals(new long[]{2, 0, 4, 0}, outputs.get(2).toLongArray());
                outputs = function.run(List.of(values, vector(0, 1), HostValue.longs(Shape.scalar(), 0)));
                assertEquals(Shape.scalar(), outputs.get(0).descriptor().shape());
                assertArrayEquals(new long[]{10}, outputs.get(0).toLongArray());
                assertEquals(Shape.scalar(), outputs.get(1).descriptor().shape());
                assertArrayEquals(new long[]{9}, outputs.get(1).toLongArray());
                assertArrayEquals(new long[]{3, 4, 0, 0}, outputs.get(2).toLongArray());
            }
        }
    }

    @Test void runtimeSumPullbackRestoresRankAndValidatesAxesWithoutEvaluatingThePrimal() {
        var data = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        var axes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("axis_count")));
        var identityOnEmpty = RuntimeShapeOps.reduce(data, axes, Operation.ReduceKind.SUM, false, true);
        var reduceAllOnEmpty = RuntimeShapeOps.reduce(data, axes, Operation.ReduceKind.SUM, false, false);
        var seed = Tensor.input(identityOnEmpty.descriptor());
        var identityGradient = Autograd.vjp(identityOnEmpty, seed).get(data);
        var allGradient = Autograd.vjp(reduceAllOnEmpty, seed).get(data);
        var values = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        var columnSeed = HostValue.floats(Shape.of(2), 7, 8);
        var rowSeed = HostValue.floats(Shape.of(3), 7, 8, 9);
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var identity = Execution.on(runtime).function(identityGradient).inputs(data, axes, seed).compilePolymorphic();
                 var all = Execution.on(runtime).function(allGradient).inputs(data, axes, seed).compilePolymorphic()) {
                assertArrayEquals(new float[]{7, 7, 7, 8, 8, 8},
                        identity.run(List.of(values, vector(-1), columnSeed)).getFirst().toFloatArray(), provider);
                assertArrayEquals(new float[]{7, 8, 9, 7, 8, 9},
                        identity.run(List.of(values, vector(0), rowSeed)).getFirst().toFloatArray(), provider);
                assertArrayEquals(values.toByteArray(),
                        identity.run(List.of(values, vector(), values)).getFirst().toByteArray(), provider);
                var scalar = HostValue.floats(Shape.scalar(), 3);
                assertArrayEquals(new float[]{3, 3, 3, 3, 3, 3},
                        all.run(List.of(values, vector(), scalar)).getFirst().toFloatArray(), provider);
                assertThrows(IllegalArgumentException.class, () -> all.run(List.of(values, vector(0, -2), rowSeed)), provider);
                assertThrows(IllegalArgumentException.class, () -> all.run(List.of(values, vector(-3), columnSeed)), provider);
            }
        }
    }

    @Test void runtimeMeanPullbackCountsAFloat16DomainInWorkingPrecision() {
        var data = Tensor.full(Shape.of(65_536), ScalarValue.float16(0));
        var axes = Tensor.input(DataType.INT64, Shape.of(1));
        var mean = RuntimeShapeOps.reduce(data, axes, Operation.ReduceKind.MEAN, false, true);
        var seed = Tensor.scalar(ScalarValue.float16(512));
        var gradient = Autograd.vjp(mean, seed).get(data).cast(DataType.FLOAT32);
        var expected = new float[65_536];
        java.util.Arrays.fill(expected, 1f / 128);
        for (String provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).function(gradient).inputs(axes).compilePolymorphic()) {
                assertArrayEquals(expected, session.run(List.of(vector(-1))).getFirst().toFloatArray(), provider);
            }
        }
    }

    @Test void signedRuntimeTuplesNormalizeOnceAndKeepRepeatedDestinations() {
        var shape = Shape.of(2, 3);
        var coordinates = Shape.of(2, 2);
        var base = Tensor.input(DataType.INT64, Shape.unranked());
        var indices = Tensor.input(DataType.INT64, coordinates);
        var update = Tensor.input(DataType.INT64, Shape.of(2));
        var normalized = IndexOps.normalizeNegativeTuples(base, indices, 0);
        var gather = base.gatherNd(normalized);
        var scatter = base.scatterNd(normalized, update, ScatterReduction.ADD);
        var extent = RuntimeShapeOps.extent(base, -1);
        var input = HostValue.longs(shape, 1, 2, 3, 4, 5, 6);
        for (var backend : PROVIDERS) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                var fn = Execution.on(runtime).function(gather, scatter, extent).inputs(base, indices, update).compilePolymorphic()) {
            var valid = List.of(input, HostValue.longs(coordinates, -2, -1, 0, 2), vector(10, 20));
            var values = fn.run(valid);
            assertArrayEquals(new long[]{3, 3}, values.getFirst().toLongArray(), backend);
            assertArrayEquals(new long[]{1, 2, 33, 4, 5, 6}, values.get(1).toLongArray(), backend);
            assertArrayEquals(new long[]{3}, values.getLast().toLongArray(), backend);
            assertThrows(IllegalArgumentException.class,
                    () -> fn.run(replace(valid, 1, HostValue.longs(coordinates, Long.MIN_VALUE, 0, 0, 2))), backend);
            var wrongRank = HostValue.longs(Shape.of(2, 3, 1), 1, 2, 3, 4, 5, 6);
            assertThrows(IllegalArgumentException.class, () -> fn.run(replace(valid, 0, wrongRank)), backend);
            var revisited = fn.run(replace(valid, 1, HostValue.longs(coordinates, -1, -3, 0, -2)));
            assertArrayEquals(new long[]{4, 2}, revisited.getFirst().toLongArray(), backend);
            assertArrayEquals(new long[]{1, 22, 3, 14, 5, 6}, revisited.get(1).toLongArray(), backend);
        }
    }

    private static HostValue vector(long... data) { return HostValue.longs(Shape.of(data.length), data); }

    private static List<HostValue> replace(List<HostValue> inputs, int index, HostValue value) {
        var copy = new ArrayList<>(inputs);
        copy.set(index, value);
        return copy;
    }

    private static List<HostValue> integerBounds(long start, long limit, long step) {
        return List.of(HostValue.longs(Shape.scalar(), start), HostValue.longs(Shape.scalar(), limit), HostValue.longs(Shape.scalar(), step));
    }

    private static List<HostValue> floatingBounds(double start, double limit, double step) {
        return List.of(HostValue.doubles(Shape.scalar(), start), HostValue.doubles(Shape.scalar(), limit), HostValue.doubles(Shape.scalar(), step));
    }

    private static void assertReshape(Shape expected, HostValue data, List<HostValue> outputs) {
        assertEquals(expected, outputs.getFirst().descriptor().shape());
        assertArrayEquals(data.toLongArray(), outputs.getFirst().toLongArray());
        assertArrayEquals(expected.toLongArray(), outputs.getLast().toLongArray());
    }

    private static void assertTopK(int[] sourceBits, List<HostValue> outputs, long... indices) {
        assertArrayEquals(indices, outputs.getLast().toLongArray());
        var values = outputs.getFirst().toFloatArray();
        for (int i = 0; i < indices.length; i++) assertEquals(sourceBits[(int) indices[i]], Float.floatToRawIntBits(values[i]));
    }
}
