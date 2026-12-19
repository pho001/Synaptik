package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class ExecutionTest {
    @Test
    void hostBindingsAreByTensorIdentityAndOutputsFollowRequestedOrder() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor y = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor unused = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var bindings = new LinkedHashMap<Tensor, HostValue>();
        bindings.put(y, HostValue.floats(Shape.of(2), 5, 7));
        bindings.put(unused, HostValue.doubles(Shape.scalar(), 99));
        bindings.put(x, HostValue.floats(Shape.of(2), 2, 3));
        List<HostValue> results;
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            results = execution.compute(List.of(x.sub(y), y.mul(x)), bindings);
            assertFalse(runtime.isClosed());
        }
        assertArrayEquals(new float[]{-3, -4}, results.get(0).toFloatArray());
        assertArrayEquals(new float[]{10, 21}, results.get(1).toFloatArray());
        assertThrows(UnsupportedOperationException.class, results::clear);
    }

    @Test
    void backwardUsesRequestedTargetOrderIncludingDisconnectedDeclaredLeaves() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor y = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor unused = Tensor.input(DataType.FLOAT32, Shape.of(2));
        try (var runtime = XlaBackend.open()) {
            var result = Execution.on(runtime).backward(x.mul(y).sum(), List.of(y, unused, x), Map.of(
                    x, HostValue.floats(Shape.of(2), 2, 3),
                    y, HostValue.floats(Shape.of(2), 5, 7),
                    unused, HostValue.floats(Shape.of(2), 100, 200)));
            assertArrayEquals(new float[]{31}, result.objective().toFloatArray());
            assertArrayEquals(new float[]{2, 3}, result.gradients().get(0).toFloatArray());
            assertArrayEquals(new float[]{0, 0}, result.gradients().get(1).toFloatArray());
            assertArrayEquals(new float[]{5, 7}, result.gradients().get(2).toFloatArray());
        }
    }

    @ParameterizedTest
    @CsvSource({"xla,direct", "iree,direct", "xla,computed", "iree,computed", "xla,unranked", "iree,unranked"})
    void oneShotCallsSpecializeShapeValuesAndPreservePublicationOrder(String backend, String operand) {
        var x = Tensor.input(DataType.FLOAT32, operand.equals("unranked") ? Shape.unranked() : Shape.of(4));
        var sizes = Tensor.input(DataType.INT64, Shape.of(2));
        var gain = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var reshape = RuntimeShapeOps.reshape(x, operand.equals("computed") ? sizes.add(ScalarValue.int64(1)) : sizes, false);
        var firstRow = reshape.select(0, 0).sum();
        var loss = firstRow.mul(gain);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            for (int width : new int[]{2, 4}) {
                int rows = 4 / width;
                int offset = operand.equals("computed") ? 1 : 0;
                var shape = operand.equals("unranked") && width == 4 ? Shape.of(2, 2) : Shape.of(4);
                var bindings = Map.of(x, HostValue.floats(shape, 1, 2, 3, 4),
                        sizes, HostValue.longs(Shape.of(2), rows - offset, width - offset),
                        gain, HostValue.floats(Shape.scalar(), 1));
                var outputs = execution.compute(List.of(firstRow, reshape, firstRow), bindings);
                float sum = width == 2 ? 3 : 10;
                assertArrayEquals(new float[]{sum}, outputs.getFirst().toFloatArray());
                assertEquals(Shape.of(rows, width), outputs.get(1).descriptor().shape());
                assertArrayEquals(new float[]{1, 2, 3, 4}, outputs.get(1).toFloatArray());
                assertArrayEquals(new float[]{sum}, outputs.getLast().toFloatArray());

                var gradients = execution.backward(loss, List.of(gain, x), bindings);
                assertArrayEquals(new float[]{sum}, gradients.objective().toFloatArray());
                assertArrayEquals(new float[]{sum}, gradients.gradients().getFirst().toFloatArray());
                assertEquals(shape, gradients.gradients().getLast().descriptor().shape());
                assertArrayEquals(width == 2 ? new float[]{1, 1, 0, 0} : new float[]{1, 1, 1, 1},
                        gradients.gradients().getLast().toFloatArray());
            }
        }
    }

    @Test
    void rankBindingMatchesRankedReductionAndPermutation() {
        var shape = Shape.of(2, 3);
        var ranked = Tensor.input(DataType.FLOAT32, shape);
        var unranked = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var values = HostValue.floats(shape, 1, 2, 3, 4, 5, 6);
        // Two permutation axes are valid at capture time for an unranked operand,
        // but the same operation must be rejected when it sees a rank-three input.
        var permutation = unranked.permute(-1, 0);
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            var expected = execution.compute(List.of(ranked.mean(-1), ranked.permute(-1, 0)), Map.of(ranked, values));
            var actual = execution.compute(List.of(unranked.mean(-1), permutation), Map.of(unranked, values));
            for (int i = 0; i < expected.size(); i++) {
                assertEquals(expected.get(i).descriptor(), actual.get(i).descriptor());
                assertArrayEquals(expected.get(i).toFloatArray(), actual.get(i).toFloatArray());
            }
            var rankThree = HostValue.floats(Shape.of(1, 2, 3), 1, 2, 3, 4, 5, 6);
            var failure = assertThrows(IllegalArgumentException.class,
                    () -> execution.compute(List.of(permutation), Map.of(unranked, rankThree)));
            assertTrue(failure.getMessage().contains("permutation axis count"));
        }
    }

    @Test
    void aliasedGradientPublicationsDownloadTheirPhysicalValueOnlyOnce() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor y = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var events = new ArrayList<TraceEvent>();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add))) {
            var result = Execution.on(runtime).backward(x.add(y), List.of(y, x), Map.of(
                    x, HostValue.floats(Shape.scalar(), 3), y, HostValue.floats(Shape.scalar(), 4)));
            assertArrayEquals(new float[]{7}, result.objective().toFloatArray());
            assertArrayEquals(new float[]{1}, result.gradients().getFirst().toFloatArray());
            assertArrayEquals(new float[]{1}, result.gradients().get(1).toFloatArray());
            assertEquals(2, events.stream().filter(e -> e.phase() == TracePhase.DEVICE_TO_HOST).count());
        }
    }

    @Test
    void rejectedHostBindingsLeaveRuntimeUsableAndCompileNoCode() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor y = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor output = x.add(y);
        var events = new ArrayList<TraceEvent>();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add))) {
            var execution = Execution.on(runtime);
            var good = HostValue.floats(Shape.of(2), 1, 2);
            assertThrows(IllegalArgumentException.class, () -> execution.compute(output, Map.of(x, good)));
            assertThrows(IllegalArgumentException.class, () -> execution.compute(output, Map.of(output, good)));
            assertThrows(IllegalArgumentException.class, () -> execution.compute(output,
                    Map.of(x, good, y, HostValue.doubles(Shape.of(2), 1, 2))));
            assertThrows(IllegalArgumentException.class, () -> execution.compute(output,
                    Map.of(x, good, y, HostValue.floats(Shape.scalar(), 1))));
            assertEquals(0, events.stream().filter(e -> e.phase() == TracePhase.COMPILE).count());
            assertArrayEquals(new float[]{2, 4}, execution.compute(output, Map.of(x, good, y, good)).toFloatArray());
        }
    }

    @Test
    void explicitShapeAndInputOrderProduceReusableOrdinaryDeviceFunction() {
        var n = new DynamicDimension("N");
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n));
        Tensor y = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n));
        Tensor unused = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        try (var runtime = XlaBackend.open(trace)) {
            var execution = Execution.on(runtime, trace);
            assertThrows(IllegalArgumentException.class, () -> execution.function(x.sub(y)).compile());
            try (var function = execution.function(x.sub(y)).inputs(y, unused, x)
                    .shapes(new ShapeBindings(Map.of(n, 2L))).compile();
                 var a = runtime.upload(function.module().inputs().get(0), HostValue.floats(Shape.of(2), 5, 7).data());
                 var b = runtime.upload(function.module().inputs().get(1), HostValue.doubles(Shape.scalar(), 9).data());
                 var c = runtime.upload(function.module().inputs().get(2), HostValue.floats(Shape.of(2), 2, 3).data())) {
                assertEquals(List.of(a.descriptor(), b.descriptor(), c.descriptor()), function.module().inputs());
                try (var first = function.execute(List.of(a, b, c));
                     var second = function.execute(List.of(first.forwardOutputs().getFirst(), b, c))) {
                    function.close();
                    assertArrayEquals(HostValue.floats(Shape.of(2), -3, -4).toByteArray(), first.outputs().getFirst().toHost());
                    assertArrayEquals(HostValue.floats(Shape.of(2), 5, 7).toByteArray(), second.outputs().getFirst().toHost());
                    assertArrayEquals(HostValue.floats(Shape.of(2), 2, 3).toByteArray(), c.toHost());
                    assertThrows(IllegalStateException.class, () -> function.execute(List.of(a, b, c)));
                }
            }
            assertFalse(runtime.isClosed());
            assertEquals(1, events.stream().filter(e -> e.phase() == TracePhase.COMPILE).count());
            assertEquals(2, events.stream().filter(e -> e.phase() == TracePhase.EXECUTE).count());
        }
    }

    @Test
    void explicitObjectiveSupportsMultipleForwardOutputsWithoutReorderingTargets() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor y = Tensor.input(DataType.FLOAT32, Shape.scalar());
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            assertThrows(IllegalArgumentException.class, () -> execution.function(x, y).gradients(x));
            try (var function = execution.function(y.neg(), x).inputs(y, x).gradients(x.mul(y), List.of(y, x)).compile();
                 var a = runtime.upload(y.descriptor(), HostValue.floats(Shape.scalar(), 7).data());
                 var b = runtime.upload(x.descriptor(), HostValue.floats(Shape.scalar(), 3).data());
                 var result = function.execute(List.of(a, b))) {
                assertArrayEquals(HostValue.floats(Shape.scalar(), -7).toByteArray(), result.forwardOutputs().get(0).toHost());
                assertArrayEquals(HostValue.floats(Shape.scalar(), 3).toByteArray(), result.forwardOutputs().get(1).toHost());
                assertArrayEquals(HostValue.floats(Shape.scalar(), 3).toByteArray(), result.gradient(0, 0).toHost());
                assertArrayEquals(HostValue.floats(Shape.scalar(), 7).toByteArray(), result.gradient(0, 1).toHost());
            }
        }
    }

    @Test
    void checkedFailuresAndForeignOrClosedDeviceInputsDoNotPoisonCodeOrBorrowedRuntime() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor indices = Tensor.input(DataType.INT32, Shape.of(1));
        Tensor output = x.gather(indices, 0);
        var good = HostValue.copyOf(indices.descriptor(), MemorySegment.ofArray(new int[]{1}));
        var bad = HostValue.copyOf(indices.descriptor(), MemorySegment.ofArray(new int[]{-1}));
        try (var runtime = XlaBackend.open(); var other = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            assertThrows(IllegalArgumentException.class, () -> execution.compute(output,
                    Map.of(x, HostValue.floats(Shape.of(2), 4, 9), indices, bad)));
            assertArrayEquals(new float[]{9}, execution.compute(output,
                    Map.of(x, HostValue.floats(Shape.of(2), 4, 9), indices, good)).toFloatArray());
            try (var function = execution.function(x.neg()).inputs(x).compile();
                 var own = runtime.upload(x.descriptor(), HostValue.floats(Shape.of(2), 4, 9).data());
                 var foreign = other.upload(x.descriptor(), HostValue.floats(Shape.of(2), 1, 2).data())) {
                assertThrows(IllegalArgumentException.class, () -> function.execute(List.of(foreign)));
                own.close();
                assertThrows(IllegalStateException.class, () -> function.execute(List.of(own)));
                assertArrayEquals(HostValue.floats(Shape.of(2), -4, -9).toByteArray(),
                        function.run(List.of(HostValue.floats(Shape.of(2), 4, 9).toByteArray())).getFirst());
            }
            runtime.close();
            assertThrows(IllegalStateException.class, () -> execution.compute(x, Map.of(x, HostValue.floats(Shape.of(2), 1, 2))));
            assertThrows(IllegalStateException.class, () -> execution.function(x));
            assertThrows(IllegalStateException.class, () -> Execution.on(runtime));
        }
    }
}
