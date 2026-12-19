package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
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
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.trace.TraceCacheStatus;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class LoweringBoundaryTest {
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void aStaticArtifactSessionCompilesOnceForRepeatedRuns(String backend) {
        var x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(x.neg())).withInputs(List.of(x)), schema, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), trace);
             var session = Execution.on(runtime, trace).load(artifact).specializationLimit(1).compileInference()) {
            assertEquals(1, events.stream().filter(event -> event.phase() == TracePhase.COMPILE).count());
            for (float sample : new float[]{2, 3}) {
                assertArrayEquals(new float[]{-sample}, session.run(List.of(HostValue.floats(Shape.scalar(), sample)))
                        .getFirst().toFloatArray());
            }
            assertEquals(1, events.stream().filter(event -> event.phase() == TracePhase.COMPILE).count());
        }
    }

    @ParameterizedTest
    @CsvSource({"xla,1", "xla,2", "iree,1", "iree,2"})
    void freshAndStoredSymbolicInferenceUseTheSameCachePolicy(String backend, int capacity) {
        var shape = Shape.ofDimensions(new DynamicDimension("batch"));
        var model = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, shape))
                .then(Tensor::neg).build();
        var a = HostValue.floats(Shape.of(2), 1, 2);
        var b = HostValue.floats(Shape.of(3), 1, 2, 3);
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), trace)) {
            var execution = Execution.on(runtime, trace);
            ModelArtifact stored;
            try (var fresh = execution.inference(model).specializationLimit(capacity).compile()) {
                stored = fresh.artifact();
                assertSymbolicRuns(fresh, events, a, b, capacity);
            }
            events.clear();
            try (var reopened = execution.load(stored).specializationLimit(capacity).compileInference()) {
                assertSymbolicRuns(reopened, events, a, b, capacity);
            }
        }
    }

    private static void assertSymbolicRuns(InferenceSession session, List<TraceEvent> events, HostValue a, HostValue b,
                                           int capacity) {
        assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.COMPILE));
        assertArrayEquals(new float[]{-1, -2}, session.run(List.of(a)).getFirst().toFloatArray());
        assertArrayEquals(new float[]{-1, -2, -3}, session.run(List.of(b)).getFirst().toFloatArray());
        assertArrayEquals(new float[]{-1, -2}, session.run(List.of(a)).getFirst().toFloatArray());
        assertEquals(capacity == 1 ? 3 : 2, events.stream().filter(event -> event.phase() == TracePhase.COMPILE).count());
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void polymorphicFunctionEvictsDifferentShapeValuesWithIdenticalDescriptors(String backend) {
        var values = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var sizes = Tensor.input(DataType.INT64, Shape.of(2));
        var reshaped = RuntimeShapeOps.reshape(values, sizes, false);
        var data = HostValue.floats(Shape.of(4), 1, 2, 3, 4);
        var a = HostValue.longs(Shape.of(2), 2, 2);
        var b = HostValue.longs(Shape.of(2), 1, 4);
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), trace)) {
            var builder = Execution.on(runtime, trace).function(reshaped).inputs(values, sizes);
            try (var function = builder.compilePolymorphic(1)) {
                for (var shape : List.of(a, b, a)) {
                    var requested = shape.toLongArray();
                    var result = function.run(List.of(data, shape)).getFirst();
                    assertEquals(Shape.of(requested), result.descriptor().shape());
                    assertArrayEquals(data.toFloatArray(), result.toFloatArray());
                    assertEquals(1, function.specializationCount());
                }
            }
            // Reopening the last signature must also compile: closing the function releases its retained lease.
            try (var reopened = builder.compilePolymorphic(1)) {
                assertEquals(Shape.of(2, 2), reopened.run(List.of(data, a)).getFirst().descriptor().shape());
            }
            assertEquals(List.of(TraceCacheStatus.MISS, TraceCacheStatus.MISS, TraceCacheStatus.MISS, TraceCacheStatus.MISS),
                    events.stream().filter(event -> event.phase() == TracePhase.COMPILE)
                            .map(event -> ((TracePayload.Compilation) event.payload().orElseThrow()).cacheStatus()).toList());
        }
    }

    @ParameterizedTest
    @CsvSource({"xla,false", "iree,false", "xla,true", "iree,true"})
    void aliasesAndStateSurviveReturningToADescriptorOrShapeValueVariantAndReopening(String backend, boolean byValue)
            throws IOException {
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(3)));
        var axis = Tensor.input(DataType.INT64, Shape.of(1));
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var resultShape = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()),
                DimensionExpressions.unknown(0, Optional.empty()));
        var reduced = new TensorProducer(new Operation.SumWithAxes(resultShape, true, false), List.of(x, axis)).output(0);
        var request = CaptureRequest.forward(List.of(reduced, rng.sum(), reduced)).withInputs(List.of(x, axis, rng));
        var schema = new StateSchema(List.of(new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        var graph = StateCapture.capture(request, schema, Map.of("rng", rng), Map.of("rng", rng.add(ScalarValue.int64(1))));
        var start = StateSnapshot.copyOf(schema, Map.of("rng", HostValue.longs(Shape.of(2), 0, 20).data()));
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), start);
        var sample2 = HostValue.floats(Shape.of(2, 3), 1, 2, 3, 4, 5, 6);
        var alongRows = HostValue.longs(Shape.of(1), 0);
        var alongColumns = HostValue.longs(Shape.of(1), 1);
        var a = List.of(sample2, alongColumns);
        var b = byValue ? List.of(sample2, alongRows)
                : List.of(HostValue.floats(Shape.of(3, 3), 1, 2, 3, 4, 5, 6, 7, 8, 9), alongColumns);
        var file = directory.resolve("specialized.synmodel");
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), trace)) {
            var execution = Execution.on(runtime, trace);
            StateSnapshot uninterrupted;
            try (var session = execution.load(artifact).specializationLimit(2).compileInference()) {
                assertPublications(session.run(a), Shape.of(2, 1), new float[]{6, 15}, 20);
                assertPublications(session.run(b), byValue ? Shape.of(1, 3) : Shape.of(3, 1),
                        byValue ? new float[]{5, 7, 9} : new float[]{6, 15, 24}, 22);
                assertEquals(2, events.stream().filter(event -> event.phase() == TracePhase.COMPILE).count());
                session.save(file);
                events.clear();
                assertPublications(session.run(a), Shape.of(2, 1), new float[]{6, 15}, 24);
                assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.LOWER || event.phase() == TracePhase.COMPILE));
                uninterrupted = session.snapshot();
                assertEquals(-1L, uninterrupted.data("rng").mismatch(HostValue.longs(Shape.of(2), 3, 23).data()));
            }
            try (var reopened = execution.load(file).specializationLimit(2).compileInference()) {
                assertPublications(reopened.run(a), Shape.of(2, 1), new float[]{6, 15}, 24);
                assertEquals(-1L, reopened.snapshot().data("rng").mismatch(uninterrupted.data("rng")));
            }
        }
    }

    private static void assertPublications(List<HostValue> outputs, Shape shape, float[] values, long marker) {
        assertEquals(3, outputs.size());
        assertEquals(shape, outputs.getFirst().descriptor().shape());
        assertArrayEquals(values, outputs.getFirst().toFloatArray());
        assertArrayEquals(new long[]{marker}, outputs.get(1).toLongArray());
        assertEquals(shape, outputs.getLast().descriptor().shape());
        assertArrayEquals(values, outputs.getLast().toFloatArray());
    }
}
