package io.github.pho001.synaptik.iree;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.runtime.spi.RuntimeProvider;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class IreeBackendTest {
    @Test
    void explicitCpuWorkersCreateAnExecutorThatRunsTheProgram() {
        var target = RuntimeConfiguration.cpu("iree");
        try (var runtime = Runtimes.open(target.option("workers", "2"))) {
            var input = Tensor.input(DataType.FLOAT32, Shape.of(2));
            var graph = GraphCapture.capture(CaptureRequest.forward(List.of(input.mul(input))).withInputs(List.of(input)));
            try (var function = runtime.compile(lowerFor(runtime, graph));
                 var values = runtime.upload(input.descriptor(), floats(2, -3));
                 var result = function.execute(List.of(values))) {
                assertArrayEquals(floats(4, 9), result.outputs().getFirst().toHost());
            }
        }
        assertThrows(IllegalArgumentException.class, () -> Runtimes.open(target.option("workers", "257")));
        assertThrows(IllegalArgumentException.class,
                () -> Runtimes.open(RuntimeConfiguration.metal("iree").option("workers", "1")));
    }

    @Test
    void serviceSelectionExecutesForwardAndGradientWithoutDonatingInputs() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(3));
        Tensor y = x.mul(x);
        var graph = GraphCapture.capture(CaptureRequest.withGradients(List.of(y), y.sum(), List.of(x))
                .withInputs(List.of(x)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("iree"));
             var function = runtime.compile(lowerFor(runtime, graph));
             var input = runtime.upload(x.descriptor(), floats(2, -3, 4));
             var result = function.execute(List.of(input))) {
            assertArrayEquals(floats(4, 9, 16), result.forwardOutputs().getFirst().toHost());
            assertArrayEquals(floats(4, -6, 8), result.gradient(0, 0).toHost());
            assertArrayEquals(floats(2, -3, 4), input.toHost());
            assertThrows(UnsupportedOperationException.class, function::inspect);
        }
    }

    @Test
    void checkedRejectionRecoversAndOnlyReadsBackPrivateScalarStatus() {
        var events = new ArrayList<TraceEvent>();
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(3));
        Tensor indices = Tensor.input(DataType.INT32, Shape.of(2));
        Tensor selected = x.gather(indices, 0);
        var graph = GraphCapture.capture(CaptureRequest.withGradients(List.of(selected), selected.sum(), List.of(x))
                .withInputs(List.of(x, indices)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("iree"), TraceContext.of(events::add));
             var function = runtime.compile(lowerFor(runtime, graph));
             var input = runtime.upload(x.descriptor(), floats(2, 5, 7));
             var bad = runtime.upload(indices.descriptor(), ints(-1, 2));
             var good = runtime.upload(indices.descriptor(), ints(0, 2))) {
            assertThrows(IllegalArgumentException.class, () -> function.execute(List.of(input, bad)));
            try (var result = function.execute(List.of(input, good));
                 var next = function.execute(List.of(result.gradient(0, 0), good))) {
                var transfers = events.stream().filter(e -> e.phase() == TracePhase.DEVICE_TO_HOST).toList();
                assertEquals(3, transfers.size());
                for (var transfer : transfers)
                    assertEquals(4, ((TracePayload.Transfer) transfer.payload().orElseThrow()).byteCount());
                assertArrayEquals(floats(2, 7), result.forwardOutputs().getFirst().toHost());
                assertArrayEquals(floats(1, 0, 1), result.gradient(0, 0).toHost());
                assertArrayEquals(floats(1, 1), next.forwardOutputs().getFirst().toHost());
            }
        }
    }

    @Test
    void residentOutputSurvivesProducerCloseAndFeedsDifferentExecutable() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
        try (var runtime = IreeBackend.open();
             var first = runtime.compile(lowerFor(runtime, GraphCapture.capture(CaptureRequest.forward(List.of(x.neg()))
                     .withInputs(List.of(x)))));
             var second = runtime.compile(lowerFor(runtime, GraphCapture.capture(CaptureRequest.forward(List.of(x.mul(x)))
                     .withInputs(List.of(x)))));
             var input = runtime.upload(x.descriptor(), floats(2, -3));
             var result = first.execute(List.of(input))) {
            first.close();
            try (var next = second.execute(result.outputs())) {
                assertArrayEquals(floats(4, 9), next.forwardOutputs().getFirst().toHost());
            }
            second.close();
            assertArrayEquals(floats(-2, 3), result.outputs().getFirst().toHost());
            assertArrayEquals(floats(2, -3), input.toHost());
        }
    }

    @Test
    void stateAndGradientContinueAcrossStepsAndSnapshotResume() {
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor y = x.mul(weight);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        // Gradient of sum(x * weight) is 3, so this is an SGD step at learning rate 0.1.
        var graph = StateCapture.capture(CaptureRequest.withGradients(List.of(y), y.sum(), List.of(weight))
                        .withInputs(List.of(weight, x)), schema, Map.of("weight", weight),
                Map.of("weight", weight.sub(x.sum().mul(ScalarValue.float32(.1f)))));
        StateSnapshot resumed;
        try (var runtime = IreeBackend.open();
             var function = runtime.compile(StableHloLowering.lower(graph, ShapeBindings.empty(),
                     runtime.device().target(), TraceContext.disabled()));
             var state = runtime.uploadState(StateSnapshot.of(schema, Map.of("weight", floats(2))));
             var input = runtime.upload(x.descriptor(), floats(1, 2));
             var first = function.execute(state, List.of(input));
             var next = first.takeState()) {
            assertArrayEquals(floats(2, 4), first.outputs().getFirst().toHost());
            assertArrayEquals(floats(3), first.gradient(0, 0).toHost());
            state.close();
            try (var second = function.execute(next, List.of(input))) {
                assertFloats(new float[]{1.7f, 3.4f}, second.outputs().getFirst().toHost());
                resumed = second.nextState().snapshot();
            }
        }
        try (var runtime = IreeBackend.open();
             var function = runtime.compile(StableHloLowering.lower(graph, ShapeBindings.empty(),
                     runtime.device().target(), TraceContext.disabled()));
             var state = runtime.uploadState(resumed);
             var input = runtime.upload(x.descriptor(), floats(1, 2));
             var result = function.execute(state, List.of(input))) {
            assertFloats(new float[]{1.4f, 2.8f}, result.outputs().getFirst().toHost());
            assertArrayEquals(floats(3), result.gradient(0, 0).toHost());
        }
    }

    @Test
    void compiledScalarArithmeticPreservesDeclaredDtypesAndPrecision() {
        var cases = Map.of(
                DataType.FLOAT64, new byte[][] {
                        ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(1 + Math.scalb(1.0, -40)).array(),
                        ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(2 + Math.scalb(1.0, -39)).array()},
                DataType.INT64, new byte[][] {
                        ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putLong((1L << 40) + 3).array(),
                        ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putLong((1L << 41) + 6).array()},
                DataType.FLOAT16, new byte[][] {
                        ByteBuffer.allocate(2).order(ByteOrder.nativeOrder()).putShort((short) 0x3c00).array(),
                        ByteBuffer.allocate(2).order(ByteOrder.nativeOrder()).putShort((short) 0x4000).array()},
                DataType.BFLOAT16, new byte[][] {
                        ByteBuffer.allocate(2).order(ByteOrder.nativeOrder()).putShort((short) 0x3f80).array(),
                        ByteBuffer.allocate(2).order(ByteOrder.nativeOrder()).putShort((short) 0x4000).array()},
                DataType.FLOAT32, new byte[][] {floats(1.25f), floats(2.5f)},
                DataType.INT32, new byte[][] {ints(2), ints(4)});
        try (var runtime = IreeBackend.open()) {
            for (var entry : cases.entrySet()) {
                Tensor input = Tensor.input(entry.getKey(), Shape.scalar());
                var graph = GraphCapture.capture(CaptureRequest.forward(List.of(input.add(input))).withInputs(List.of(input)));
                try (var function = runtime.compile(lowerFor(runtime, graph))) {
                    assertArrayEquals(entry.getValue()[1], function.run(List.of(entry.getValue()[0])).getFirst(),
                            entry.getKey().toString());
                }
            }
        }
    }

    @Test
    void scalarTransfersPreserveEverySupportedDtypeAndRejectFloat8() {
        try (var runtime = IreeBackend.open()) {
            for (var type : List.of(DataType.BOOL, DataType.INT32, DataType.INT64, DataType.FLOAT16,
                    DataType.BFLOAT16, DataType.FLOAT32, DataType.FLOAT64)) {
                var descriptor = Tensor.input(type, Shape.scalar()).descriptor();
                byte[] bits = new byte[type.bitWidth() / Byte.SIZE];
                java.util.Arrays.fill(bits, (byte) 1);
                try (var value = runtime.upload(descriptor, bits)) {
                    assertEquals(0, value.descriptor().shape().rank());
                    assertArrayEquals(bits, value.toHost(), type.toString());
                }
            }
            for (var type : List.of(DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2))
                assertThrows(UnsupportedOperationException.class,
                        () -> runtime.upload(Tensor.input(type, Shape.scalar()).descriptor(), new byte[1]));
            try (var value = runtime.upload(Tensor.input(DataType.FLOAT32, Shape.scalar()).descriptor(), floats(7))) {
                assertArrayEquals(floats(7), value.toHost());
            }
        }
    }

    @Test
    void coldCpuProfileProducesAModuleForTheLiveDevice() {
        var provider = new IreeBackend();
        for (var device : provider.descriptor().targets()) {
            assertTrue(device.bindingOptions().isEmpty());
            assertTrue(device.tuningReference().isEmpty());
        }
        var profile = provider.descriptor().targets().stream()
                .filter(target -> target.deviceType().equals("cpu")).findFirst().orElseThrow().profiles().stream()
                .filter(candidate -> "3".equals(candidate.parameters().get("optimization-level"))).findFirst().orElseThrow();
        assertEquals(new StableHloTarget("iree", "cpu", "o3", false), profile.target());
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(x.neg())).withInputs(List.of(x)));
        var cold = StableHloLowering.lower(graph, ShapeBindings.empty(), profile.target(), TraceContext.disabled());

        var configuration = new RuntimeConfiguration("iree", "cpu", 0, profile.parameters());
        try (var runtime = Runtimes.open(configuration)) {
            assertEquals(cold.target(), runtime.device().target());
            try (var function = runtime.compile(cold)) {
                assertArrayEquals(floats(-2, 3), function.run(List.of(floats(2, -3))).getFirst());
            }
        }
    }

    @Test
    void aProviderUsingTheDefaultCatalogueCanDelegateToAnActualCpuProfile() {
        var wrapper = new RuntimeProvider() {
            @Override public String id() { return "fft-demo-iree"; }

            @Override public DeviceRuntime open(RuntimeConfiguration configuration, TraceContext trace) {
                return new IreeBackend().open(new RuntimeConfiguration("iree", configuration.deviceType(),
                        configuration.deviceOrdinal(), configuration.options()), trace);
            }
        };
        var requested = RuntimeConfiguration.cpu(wrapper.id());
        var profile = wrapper.descriptor().targets().getFirst().profiles().getFirst();
        var input = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(input.neg())).withInputs(List.of(input)));
        var cold = StableHloLowering.lower(graph, ShapeBindings.empty(), profile.target(), TraceContext.disabled());
        try (var runtime = wrapper.open(requested, TraceContext.disabled()); var function = runtime.compile(cold)) {
            assertEquals(new StableHloTarget("iree", "cpu", "o2", false), runtime.device().target());
            assertArrayEquals(floats(-2, 3), function.run(List.of(floats(2, -3))).getFirst());
        }
    }

    @Test
    void badCompilerInputAndForeignBuffersDoNotPoisonLaterExecution() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(x.neg())).withInputs(List.of(x)));
        try (var runtime = IreeBackend.open(); var other = IreeBackend.open()) {
            var valid = lowerFor(runtime, graph);
            var invalid = new StableHloModule("not valid MLIR",
                    valid.inputs(), valid.outputs(), valid.forwardResults(), valid.gradients(),
                    valid.errorResult(), valid.runtimeChecks(), valid.target());
            var failure = assertThrows(IllegalArgumentException.class, () -> runtime.compile(invalid));
            assertTrue(failure.getMessage().contains("IREE compiler exited"));
            assertTrue(failure.getMessage().contains("error"));
            try (var function = runtime.compile(valid);
                 var foreign = other.upload(x.descriptor(), floats(1, 2));
                 var wrong = runtime.upload(Tensor.input(DataType.INT32, Shape.of(2)).descriptor(), ints(1, 2))) {
                assertThrows(IllegalArgumentException.class, () -> function.execute(List.of(foreign)));
                assertThrows(IllegalArgumentException.class, () -> function.execute(List.of(wrong)));
                assertThrows(IllegalArgumentException.class, () -> function.execute(List.of()));
                assertArrayEquals(floats(-2, 3), function.run(List.of(floats(2, -3))).getFirst());
            }
        }
    }

    @Test
    void rejectsUnsupportedSelectionBeforeOpeningNativeResources() {
        var provider = new IreeBackend();
        assertEquals("iree", provider.id());
        assertThrows(IllegalArgumentException.class, () -> provider.open(RuntimeConfiguration.cpu("xla"), TraceContext.disabled()));
        assertThrows(IllegalArgumentException.class, () -> provider.open(RuntimeConfiguration.cpu("iree").device(1), TraceContext.disabled()));
        assertThrows(IllegalArgumentException.class, () -> provider.open(RuntimeConfiguration.cpu("iree").option("flags", "anything"), TraceContext.disabled()));
        assertThrows(IllegalArgumentException.class, () -> Runtimes.open(RuntimeConfiguration.cpu("iree").option("aggressive-fusion", "true")));
        assertThrows(IllegalArgumentException.class, () -> Runtimes.open(RuntimeConfiguration.metal("iree").option("aggressive-fusion", "on")));
        assertThrows(IllegalArgumentException.class, () -> provider.open(new RuntimeConfiguration("iree", "cuda", 0, Map.of()), TraceContext.disabled()));
    }

    private static byte[] floats(float... values) {
        var bytes = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putFloat(value);
        return bytes.array();
    }

    private static byte[] ints(int... values) {
        var bytes = ByteBuffer.allocate(values.length * Integer.BYTES).order(ByteOrder.nativeOrder());
        for (int value : values) bytes.putInt(value);
        return bytes.array();
    }

    private static StableHloModule lowerFor(DeviceRuntime runtime, CapturedGraph graph) {
        return StableHloLowering.lower(graph, ShapeBindings.empty(), runtime.device().target(), TraceContext.disabled());
    }

    private static void assertFloats(float[] expected, byte[] actual) {
        var buffer = ByteBuffer.wrap(actual).order(ByteOrder.nativeOrder()).asFloatBuffer();
        var values = new float[buffer.remaining()];
        buffer.get(values);
        assertArrayEquals(expected, values, 1e-6f);
    }
}
