package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.ExecutableInspection;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.runtime.spi.BackendClient;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;

import static io.github.pho001.synaptik.trace.TracePhase.DEVICE_TO_HOST;
import static io.github.pho001.synaptik.trace.TracePhase.EXECUTE;
import static io.github.pho001.synaptik.trace.TracePhase.HOST_TO_DEVICE;
import static org.junit.jupiter.api.Assertions.*;

class StructuredKernelLeaseTest {
    private static final Shape SCALAR = Shape.scalar();
    private static final Port INPUT = port("x", DataType.FLOAT32, SCALAR);
    private static final HostValue TWO = HostValue.floats(SCALAR, 2);
    private static final StateSchema EMPTY = new StateSchema(List.of());

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void chainedKernelsNeedOnlyTheInputUploadAndPublicationDownload(String backend) {
        var events = new ArrayList<TraceEvent>();
        HostValue output;
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), trace(events));
             var session = open(runtime, chain())) {
            output = session.run(List.of(TWO)).getFirst();
        }
        assertArrayEquals(new float[]{16}, output.toFloatArray());
        assertEquals(List.of(HOST_TO_DEVICE, EXECUTE, EXECUTE, DEVICE_TO_HOST), phases(events));
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void aliasedPublicationsFeedTwoKernelsAndShareTheirFirstHostRead(String backend) {
        var producer = StructuredOps.kernel(List.of(INPUT), List.of("left", "right", "unused"), in -> {
            var x = in.getFirst();
            var twice = x.add(x);
            return List.of(twice, twice, x.neg());
        });
        var left = producer.outputs().get(0);
        var right = producer.outputs().get(1);
        var alias = new Port("alias", left.type());
        var identity = new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of(left.name()), List.of(alias), 0, false);
        var present = port("present", DataType.BOOL, SCALAR);
        var hasElement = new StructuredGraph.Builtin(StructuredGraph.Kind.OPTIONAL_HAS_ELEMENT,
                List.of(alias.name()), List.of(present), 0, false);
        var pack = StructuredOps.sequence("copies", List.of(alias, right));
        var square = square(alias);
        var negate = StructuredOps.kernel(List.of(right), List.of("negative"), in -> List.of(in.getFirst().neg()));
        var body = new Block(List.of(INPUT), List.of(producer, identity, hasElement, square, pack, negate),
                List.of(square.outputs().getFirst(), negate.outputs().getFirst(), pack.outputs().getFirst(), present));
        var events = new ArrayList<TraceEvent>();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), trace(events));
             var session = open(runtime, body)) {
            var outputs = session.runValues(List.of(TWO));
            assertArrayEquals(new float[]{16}, ((HostValue) outputs.get(0)).toFloatArray());
            assertArrayEquals(new float[]{-4}, ((HostValue) outputs.get(1)).toFloatArray());
            var copies = (SequenceValue) outputs.get(2);
            assertArrayEquals(new float[]{4}, ((HostValue) copies.get(0)).toFloatArray());
            assertArrayEquals(new float[]{4}, ((HostValue) copies.get(1)).toFloatArray());
            assertArrayEquals(new byte[]{1}, ((HostValue) outputs.get(3)).toByteArray());
        }
        assertEquals(List.of(HOST_TO_DEVICE, EXECUTE, EXECUTE, DEVICE_TO_HOST, EXECUTE, DEVICE_TO_HOST, DEVICE_TO_HOST),
                phases(events));
    }

    @ParameterizedTest
    @CsvSource({"xla, true", "iree, true", "xla, false", "iree, false"})
    void runtimeShapeConsumerReadsOnlyAnOperandThatIsNotAlreadyOnHost(String backend, boolean deviceShape) {
        var data = port("data", DataType.FLOAT32, Shape.of(6));
        var shape = port("shape", DataType.INT64, Shape.of(2));
        var producer = deviceShape ? StructuredOps.kernel(List.of(data, shape), List.of("values", "sizes"),
                in -> List.of(in.getFirst().add(in.getFirst()), in.getLast())) : doubleValue(data, "values");
        var sizes = deviceShape ? producer.outputs().getLast() : shape;
        var reshape = StructuredOps.kernel(List.of(producer.outputs().getFirst(), sizes), List.of("matrix"),
                in -> List.of(RuntimeShapeOps.reshape(in.getFirst(), in.getLast(), false)));
        // If specialization already read the device size vector, publishing it must reuse that copy.
        var body = new Block(List.of(data, shape), List.of(producer, reshape), List.of(reshape.outputs().getFirst(), sizes));
        var events = new ArrayList<TraceEvent>();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), trace(events));
             var session = open(runtime, body)) {
            var results = session.run(List.of(HostValue.floats(Shape.of(6), 1, 2, 3, 4, 5, 6),
                    HostValue.longs(Shape.of(2), 2, 3)));
            assertEquals(Shape.of(2, 3), results.getFirst().descriptor().shape());
            assertArrayEquals(new float[]{2, 4, 6, 8, 10, 12}, results.getFirst().toFloatArray());
            assertArrayEquals(new long[]{2, 3}, results.getLast().toLongArray());
        }
        assertEquals(deviceShape
                ? List.of(HOST_TO_DEVICE, HOST_TO_DEVICE, EXECUTE, DEVICE_TO_HOST, EXECUTE, DEVICE_TO_HOST)
                : List.of(HOST_TO_DEVICE, EXECUTE, HOST_TO_DEVICE, EXECUTE, DEVICE_TO_HOST), phases(events));
        assertEquals(deviceShape ? List.of(2L * Long.BYTES, 6L * Float.BYTES) : List.of(6L * Float.BYTES),
                events.stream().filter(e -> e.phase() == DEVICE_TO_HOST)
                        .map(e -> ((TracePayload.Transfer) e.payload().orElseThrow()).byteCount()).toList());
    }

    @Test void deviceCarrySurvivesItsIterationAndAnIfPublication() {
        var limit = port("limit", DataType.INT64, SCALAR);
        var index = port("index", DataType.INT64, SCALAR);
        var condition = port("condition", DataType.BOOL, SCALAR);
        var carry = port("carry", DataType.FLOAT32, SCALAR);
        var increment = doubleValue(carry, "next");
        var branch = new Block(List.of(), List.of(increment), increment.outputs());
        var choose = StructuredOps.conditional(condition, branch, branch, List.of("selected"));
        var loop = StructuredOps.loop(Optional.of(limit), Optional.empty(), List.of(INPUT),
                new Block(List.of(index, condition, carry), List.of(choose), List.of(condition, choose.outputs().getFirst())),
                List.of("last"));
        var square = square(loop.outputs().getFirst());
        var body = new Block(List.of(INPUT, limit), List.of(loop, square), square.outputs());
        var events = new ArrayList<TraceEvent>();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"), trace(events));
             var session = open(runtime, body)) {
            assertArrayEquals(new float[]{64}, session.run(List.of(TWO, HostValue.longs(SCALAR, 2))).getFirst().toFloatArray());
        }
        assertEquals(List.of(HOST_TO_DEVICE, EXECUTE, EXECUTE, EXECUTE, DEVICE_TO_HOST), phases(events));
    }

    @Test void countedLoopRejectsANonScalarConditionWithoutReadingItsBytes() {
        var limit = port("limit", DataType.INT64, SCALAR);
        var index = port("index", DataType.INT64, SCALAR);
        var condition = port("condition", DataType.BOOL, SCALAR);
        var carry = port("carry", DataType.FLOAT32, SCALAR);
        var produce = StructuredOps.kernel(List.of(condition), List.of("next_condition"),
                in -> List.of(Tensor.stack(0, in.getFirst(), in.getFirst())));
        var resultCondition = port("next_condition", DataType.BOOL, Shape.unranked());
        var relaxed = new Kernel(produce.inputs(), List.of(resultCondition), produce.graph(), produce.dimensions(), produce.stateNames());
        var loop = StructuredOps.loop(Optional.of(limit), Optional.empty(), List.of(INPUT),
                new Block(List.of(index, condition, carry), List.of(relaxed), List.of(resultCondition, carry)),
                List.of("last"));
        var body = new Block(List.of(INPUT, limit), List.of(loop), loop.outputs());
        var events = new ArrayList<TraceEvent>();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"), trace(events));
             var session = open(runtime, body)) {
            var failure = assertThrows(IllegalArgumentException.class,
                    () -> session.run(List.of(TWO, HostValue.longs(SCALAR, 1))));
            assertEquals("Loop body condition requires scalar BOOL", failure.getMessage());
        }
        assertEquals(List.of(HOST_TO_DEVICE, EXECUTE), phases(events));
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void sequenceMapBorrowsSharedBiasOnlyForRowsThatRun(String backend) {
        var rows = new Port("rows", new ValueType.Sequence(INPUT.type()));
        var item = port("item", DataType.FLOAT32, SCALAR);
        var bias = port("bias", DataType.FLOAT32, SCALAR);
        var producer = doubleValue(INPUT, "shared");
        var add = StructuredOps.kernel(List.of(item, bias), List.of("sum"), in -> List.of(in.getFirst().add(in.getLast())));
        var map = StructuredOps.sequenceMap(List.of(rows, producer.outputs().getFirst()),
                new Block(List.of(item, bias), List.of(add), add.outputs()), List.of("mapped"));
        var model = new Block(List.of(INPUT, rows), List.of(producer, map), map.outputs());
        var events = new ArrayList<TraceEvent>();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), trace(events));
             var session = open(runtime, model)) {
            var empty = (SequenceValue) session.runValues(List.of(TWO, SequenceValue.of(INPUT.type(), List.of()))).getFirst();
            assertEquals(List.of(), empty.elements());
            assertEquals(List.of(HOST_TO_DEVICE, EXECUTE), phases(events));

            events.clear();
            var items = SequenceValue.of(INPUT.type(), List.of(HostValue.floats(SCALAR, 1), HostValue.floats(SCALAR, 3)));
            var mapped = (SequenceValue) session.runValues(List.of(TWO, items)).getFirst();
            assertArrayEquals(new float[]{5}, ((HostValue) mapped.get(0)).toFloatArray());
            assertArrayEquals(new float[]{7}, ((HostValue) mapped.get(1)).toFloatArray());
            assertEquals(List.of(HOST_TO_DEVICE, EXECUTE, HOST_TO_DEVICE, EXECUTE, DEVICE_TO_HOST,
                    HOST_TO_DEVICE, EXECUTE, DEVICE_TO_HOST), phases(events));
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void twoStateOnlyScanStepsAndTheirConsumerStayOnDevice(String backend) {
        var items = port("items", DataType.FLOAT32, Shape.of(2));
        var state = port("state", DataType.FLOAT32, SCALAR);
        var item = port("item", DataType.FLOAT32, SCALAR);
        var initial = doubleValue(INPUT, "initial");
        var update = doubleValue(state, "next");
        var scan = StructuredOps.scan(Optional.empty(), false, List.of(initial.outputs().getFirst(), items),
                List.of(0), List.of(false), List.of(), List.of(),
                new Block(List.of(state, item), List.of(update), update.outputs()), List.of("last"));
        var square = square(scan.outputs().getFirst());
        var model = new Block(List.of(INPUT, items), List.of(initial, scan, square), square.outputs());
        var events = new ArrayList<TraceEvent>();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), trace(events));
             var session = open(runtime, model)) {
            var result = session.run(List.of(TWO, HostValue.floats(Shape.of(2), 5, 6))).getFirst();
            assertArrayEquals(new float[]{256}, result.toFloatArray());
            assertEquals(List.of(HOST_TO_DEVICE, EXECUTE, EXECUTE, EXECUTE, EXECUTE, DEVICE_TO_HOST), phases(events));
        }
    }

    @Test void firstIntermediateClosesAfterItsOnlyUseBeforeTheThirdKernel() {
        var first = doubleValue(INPUT, "first");
        var second = doubleValue(first.outputs().getFirst(), "second");
        var third = doubleValue(second.outputs().getFirst(), "third");
        var model = new Block(List.of(INPUT), List.of(first, second, third), third.outputs());
        var backend = new TrackingKernels(false);
        try (var runtime = new DeviceRuntime(backend, 1, TraceContext.disabled());
             var session = open(runtime, model)) {
            assertArrayEquals(new float[]{16}, session.run(List.of(TWO)).getFirst().toFloatArray());
            assertEquals(List.of(1, 1, 1), backend.outputs.stream().map(buffer -> buffer.closes).toList());
        }
    }

    @Test void openingFailureReleasesCompiledCodeOrUploadedStateAndLeavesRuntimeUsable() {
        var backend = new TrackingKernels(false);
        var fixed = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, SCALAR)).relu().build();
        var dynamic = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(new DynamicDimension("items")))).relu().build();
        var model = ModelPreparation.inference(fixed, fixed.initialState());
        var variable = ModelPreparation.inference(dynamic, dynamic.initialState());
        try (var runtime = new DeviceRuntime(backend, 1, TraceContext.disabled())) {
            var execution = Execution.on(runtime);
            var failure = new IllegalStateException("initialization failed");
            assertSame(failure, assertThrows(IllegalStateException.class, () -> runtime.withOperation(() ->
                    InferenceSession.open(execution, model.program(), () -> { throw failure; },
                            null, Map.of(), ShapeBindings.empty(), 1))));
            assertTrue(backend.compiled.isClosed());

            var state = runtime.uploadState(variable.state());
            var invalid = assertThrows(IllegalArgumentException.class, () -> runtime.withOperation(() ->
                    InferenceSession.open(execution, variable.program(), () -> state,
                            null, Map.of(), ShapeBindings.empty(), 0)));
            assertEquals("Specialization bound must be positive", invalid.getMessage());
            assertTrue(state.isClosed());
            try (var session = execution.load(model).compileInference()) {
                assertFalse(backend.compiled.isClosed());
            }
            assertTrue(backend.compiled.isClosed());
        }
    }

    @Test void secondKernelFailureClosesTheBorrowedIntermediateOnItsActualDevice() {
        var backend = new TrackingKernels(true);
        try (var runtime = new DeviceRuntime(backend, 1, TraceContext.disabled());
             var session = open(runtime, chain())) {
            assertSame(backend.failure, assertThrows(IllegalStateException.class, () -> session.run(List.of(TWO))));
            var intermediate = backend.outputs.getFirst();
            assertSame(intermediate, backend.secondInput);
            assertEquals(1, intermediate.deviceOrdinal());
            assertEquals(1, backend.upload.closes);
            assertEquals(1, intermediate.closes);
        }
    }

    private static Block chain() {
        var add = doubleValue(INPUT, "middle");
        var square = square(add.outputs().getFirst());
        return new Block(List.of(INPUT), List.of(add, square), square.outputs());
    }

    private static Kernel doubleValue(Port input, String name) {
        return StructuredOps.kernel(List.of(input), List.of(name), in -> List.of(in.getFirst().add(in.getFirst())));
    }

    private static Kernel square(Port input) {
        return StructuredOps.kernel(List.of(input), List.of("square"), in -> List.of(in.getFirst().mul(in.getFirst())));
    }

    private static InferenceSession open(DeviceRuntime runtime, Block block) {
        var program = ModelProgram.structured(new StructuredGraph(block, EMPTY));
        return Execution.on(runtime).load(new ModelArtifact(program, StateSnapshot.of(EMPTY, Map.of()))).compileInference();
    }

    private static Port port(String name, DataType type, Shape shape) {
        return new Port(name, new ValueType.Tensor(new TensorDescriptor(type, shape)));
    }

    private static TraceContext trace(List<TraceEvent> events) {
        return TraceContext.of(events::add, Set.of(HOST_TO_DEVICE, EXECUTE, DEVICE_TO_HOST));
    }

    private static List<TracePhase> phases(List<TraceEvent> events) { return events.stream().map(TraceEvent::phase).toList(); }

    private static final class TrackingKernels implements BackendClient {
        private final IllegalStateException failure = new IllegalStateException("second execution failed");
        private final List<TrackedBuffer> outputs = new ArrayList<>();
        private final boolean failSecond;
        private TestExecutable compiled;
        private TrackedBuffer upload;
        private Buffer secondInput;

        TrackingKernels(boolean failSecond) { this.failSecond = failSecond; }

        @Override public List<TestDevice> devices() { return List.of(new TestDevice(4), new TestDevice(7)); }
        @Override public String platform() { return "test"; }
        @Override public Executable compile(StableHloModule module, int ordinal) { return compiled = new TestExecutable(module, ordinal); }

        @Override public Buffer upload(TensorDescriptor descriptor, MemorySegment source, int ordinal) {
            assertNull(upload, "the second kernel must not upload its input again");
            return upload = new TrackedBuffer(descriptor, ordinal, source.get(JAVA_FLOAT_UNALIGNED, 0));
        }

        @Override public List<TrackedBuffer> execute(Executable executable, List<? extends Buffer> inputs) {
            var input = (TrackedBuffer) inputs.getFirst();
            assertEquals(executable.deviceOrdinal(), input.deviceOrdinal());
            assertFalse(input.isClosed());
            if (!outputs.isEmpty()) {
                assertEquals(1, upload.closes, "the first kernel's temporary upload is no longer needed");
                assertSame(outputs.getLast(), input);
            }
            if (outputs.size() == 1) {
                secondInput = input;
                if (failSecond) throw failure;
            }
            if (outputs.size() == 2) {
                assertEquals(1, outputs.getFirst().closes, "the first intermediate is dead before the third execution");
                assertEquals(0, outputs.getLast().closes, "the second intermediate is still borrowed by the third kernel");
            }
            var output = new TrackedBuffer(executable.outputs().getFirst(), executable.deviceOrdinal(), input.value * 2);
            outputs.add(output);
            return List.of(output);
        }

        @Override public void download(Buffer source, MemorySegment destination) {
            assertEquals(3, outputs.size(), "no host consumer should run before the third kernel finishes");
            assertSame(outputs.getLast(), source);
            destination.set(JAVA_FLOAT_UNALIGNED, 0, outputs.getLast().value);
        }

        @Override public ExecutableInspection inspect(Executable executable) { throw new UnsupportedOperationException(); }
        @Override public void close() { }
    }

    private record TestDevice(int id) implements BackendClient.Device {
        @Override public String kind() { return "CPU"; }
        @Override public StableHloTarget target() { return new StableHloTarget("test", "cpu", "lease-test", false); }
    }

    private static final class TestExecutable implements BackendClient.Executable {
        private final StableHloModule module;
        private final int ordinal;
        private boolean closed;

        TestExecutable(StableHloModule module, int ordinal) { this.module = module; this.ordinal = ordinal; }
        @Override public List<TensorDescriptor> inputs() { return module.inputs(); }
        @Override public List<TensorDescriptor> outputs() { return module.outputs(); }
        @Override public int deviceOrdinal() { return ordinal; }
        @Override public boolean isClosed() { return closed; }
        @Override public void close() { closed = true; }
    }

    private static final class TrackedBuffer implements BackendClient.Buffer {
        private final TensorDescriptor descriptor;
        private final int ordinal;
        private final float value;
        private int closes;

        TrackedBuffer(TensorDescriptor descriptor, int ordinal, float value) {
            this.descriptor = descriptor;
            this.ordinal = ordinal;
            this.value = value;
        }
        @Override public TensorDescriptor descriptor() { return descriptor; }
        @Override public long byteSize() { return Float.BYTES; }
        @Override public int deviceOrdinal() { return ordinal; }
        @Override public boolean isClosed() { return closes != 0; }
        @Override public void close() { closes++; }
    }
}
