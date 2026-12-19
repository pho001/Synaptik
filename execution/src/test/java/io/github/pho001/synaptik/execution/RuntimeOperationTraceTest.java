package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.trace.TraceCacheStatus;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.GradientMode;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import static io.github.pho001.synaptik.trace.TracePhase.*;
import static org.junit.jupiter.api.Assertions.*;

class RuntimeOperationTraceTest {
    private static final Shape SCALAR = Shape.scalar();
    private static final Shape PAIR = Shape.of(2);

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void guardsCompoundLoweringCompilationBuildersAndFirstAndLaterSpecializations(String backend) {
        var probe = new CloseProbe();
        var x = Tensor.input(DataType.FLOAT32, SCALAR);
        var y = x.neg();
        var request = CaptureRequest.forward(List.of(y)).withInputs(List.of(x));
        var captured = GraphCapture.capture(request);
        var empty = new StateSchema(List.of());
        var stateful = StateCapture.capture(request, empty, Map.of(), Map.of());
        var three = HostValue.floats(SCALAR, 3);
        try (var runtime = probe.open(backend); var other = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime, probe.logicalTrace);
            var target = runtime.device().target();
            var lowered = runtime.withOperation(() ->
                    StableHloLowering.lower(captured, ShapeBindings.empty(), target, probe.logicalTrace));
            probe.observed(SPECIALIZE, LOWER);
            var transition = runtime.withOperation(() ->
                    StableHloLowering.lower(stateful, ShapeBindings.empty(), target, probe.logicalTrace));
            probe.observed(SPECIALIZE, LOWER);
            try (var function = runtime.compile(lowered); var input = runtime.upload(x.descriptor(), three.data());
                 var result = function.execute(List.of(input))) {
                assertArrayEquals(HostValue.floats(SCALAR, -3).toByteArray(), result.forwardOutputs().getFirst().toHost());
            }
            probe.observed(COMPILE);
            try (var function = runtime.compile(transition); var state = runtime.uploadState(StateSnapshot.of(empty, Map.of()));
                 var input = runtime.upload(x.descriptor(), three.data()); var result = function.execute(state, List.of(input))) {
                assertArrayEquals(HostValue.floats(SCALAR, -3).toByteArray(), result.outputs().getFirst().toHost());
            }
            probe.observed(COMPILE);

            probe.duringCallback = other::close;
            try (var function = execution.function(y).inputs(x).compile();
                 var input = runtime.upload(x.descriptor(), three.data()); var result = function.execute(List.of(input))) {
                assertEquals(runtime.device().target(), function.module().target());
                assertArrayEquals(HostValue.floats(SCALAR, -3).toByteArray(), result.forwardOutputs().getFirst().toHost());
            }
            assertTrue(other.isClosed());
            probe.observed(CAPTURE, SPECIALIZE, LOWER, COMPILE);
            assertArrayEquals(new float[]{-3}, execution.compute(y, Map.of(x, three)).toFloatArray());
            probe.observed(CAPTURE, SPECIALIZE, LOWER, COMPILE);
            var gradient = execution.backward(x.mul(x), List.of(x), Map.of(x, three));
            assertArrayEquals(new float[]{9}, gradient.objective().toFloatArray());
            assertArrayEquals(new float[]{6}, gradient.gradients().getFirst().toFloatArray());
            probe.observed(CAPTURE, SPECIALIZE, LOWER, COMPILE);
            assertArrayEquals(new float[]{-3}, Execution.on(runtime).compute(y, Map.of(x, three)).toFloatArray());
            probe.observed(COMPILE);

            var n = new DynamicDimension("trace_N");
            var sample = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n));
            try (var function = execution.function(sample.neg()).inputs(sample).compilePolymorphic(2)) {
                probe.observed(CAPTURE);
                assertArrayEquals(new float[]{-3, -4}, function.run(List.of(HostValue.floats(PAIR, 3, 4))).getFirst().toFloatArray());
                probe.observed(SPECIALIZE, LOWER, COMPILE);
                var longer = HostValue.floats(Shape.of(3), 5, 6, 7);
                try (var input = runtime.upload(longer.descriptor(), longer.data()); var result = function.execute(List.of(input))) {
                    assertArrayEquals(HostValue.floats(Shape.of(3), -5, -6, -7).toByteArray(), result.forwardOutputs().getFirst().toHost());
                }
                probe.observed(SPECIALIZE, LOWER, COMPILE);
            }
        }
        assertTrue(probe.runtime.isClosed());
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void guardsLiveAndRestoredSessionsPartialStateReadsAndAccumulationReset(String backend) {
        var probe = new CloseProbe();
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("projection").linear(2, false).build();
        var emptyInput = HostValue.floats(Shape.of(1, 2), 0, 0);
        var weights = model.parameters().getFirst();
        var initial = StateSlice.from(model.initialState(), weights, 1, 1).values().toFloatArray();
        try (var runtime = probe.open(backend)) {
            var execution = Execution.on(runtime, probe.logicalTrace);
            try (var inference = execution.inference(model).compile()) {
                probe.observed(CAPTURE, SPECIALIZE, LOWER, COMPILE);
                assertArrayEquals(new float[]{0, 0}, inference.run(List.of(emptyInput)).getFirst().toFloatArray());
                probe.observed();
            }
            ModelArtifact stored;
            try (var training = execution.training(model).objective(model.outputDescriptor(),
                    (prediction, target) -> prediction.sub(target).sum()).optimizer(new Sgd(.125)).gradientAccumulation().compile()) {
                probe.observed(CAPTURE, SPECIALIZE, LOWER, COMPILE);
                assertArrayEquals(initial, training.readState(weights, 1, 1).values().toFloatArray());
                probe.observed(CAPTURE, SPECIALIZE, LOWER, COMPILE);
                assertArrayEquals(new float[]{0}, training.run(List.of(emptyInput, emptyInput), GradientMode.ACCUMULATE).toFloatArray());
                assertEquals(1L, training.accumulationState().pendingBatches());
                probe.observed();
                training.zeroGrad();
                assertEquals(0L, training.accumulationState().pendingBatches());
                probe.observed(SPECIALIZE, LOWER, COMPILE);
                stored = training.artifact();
            }
            try (var inference = execution.load(stored).compileInference()) {
                probe.observed(SPECIALIZE, LOWER, COMPILE);
                assertArrayEquals(new float[]{0, 0}, inference.run(List.of(emptyInput)).getFirst().toFloatArray());
                probe.observed();
            }
            try (var training = execution.load(stored).compileTraining()) {
                probe.observed(SPECIALIZE, LOWER, COMPILE);
                assertArrayEquals(new float[]{0}, training.run(List.of(emptyInput, emptyInput)).toFloatArray());
                probe.observed();
            }

            var x = Tensor.input(DataType.FLOAT32, SCALAR);
            var empty = new StateSchema(List.of());
            var graph = StatefulTraining.capture(empty, Map.of("x", x), Map.of(), Map.of("result", x.neg()), Map.of());
            var program = new ModelProgram(graph.graph(), Optional.empty(), Map.of()).withStatefulTraining(
                    StatefulTraining.builder(empty).algorithm("update", Optional.empty(), Optional.of(graph)).build());
            try (var interchange = execution.statefulTraining(new ModelArtifact(program, StateSnapshot.of(empty, Map.of())))) {
                assertArrayEquals(new float[]{-3}, interchange.step(0, List.of(HostValue.floats(SCALAR, 3))).getFirst().toFloatArray());
                probe.observed(SPECIALIZE, LOWER, COMPILE);
            }
        }
        assertTrue(probe.runtime.isClosed());
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void guardsEveryNewSignatureOfLiveAndRestoredModelSessions(String backend) {
        var probe = new CloseProbe();
        var batch = new DynamicDimension("session_batch");
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(batch, new StaticDimension(2)));
        var dynamic = Model.builder().inputExact(input).named("projection").linear(2, false).build();
        try (var runtime = probe.open(backend)) {
            var execution = Execution.on(runtime, probe.logicalTrace);
            ModelArtifact stored;
            try (var inference = execution.inference(dynamic).specializationLimit(2).compile();
                 var training = execution.training(dynamic).objective(dynamic.outputDescriptor(),
                         (prediction, target) -> prediction.sub(target).sum()).optimizer(new Sgd(.125)).specializationLimit(2).compile()) {
                probe.observed(CAPTURE);
                exerciseSignatures(runtime, probe, inference, training);
                stored = training.artifact();
            }
            try (var inference = execution.load(stored).specializationLimit(2).compileInference();
                 var training = execution.load(stored).specializationLimit(2).compileTraining()) {
                probe.observed();
                exerciseSignatures(runtime, probe, inference, training);
            }
        }
        assertTrue(probe.runtime.isClosed());
    }

    private static void exerciseSignatures(DeviceRuntime runtime, CloseProbe probe, InferenceSession inference,
                                           TrainingSession training) {
        for (int rows = 1; rows <= 2; rows++) {
            var shape = Shape.of(rows, 2);
            var zero = HostValue.floats(shape, new float[rows * 2]);
            var target = HostValue.floats(shape, rows == 1 ? new float[]{1, 2} : new float[]{1, 2, 3, 4});
            try (var input = runtime.upload(zero.descriptor(), zero.data()); var output = inference.infer(List.of(input))) {
                assertEquals(shape, output.outputs().getFirst().descriptor().shape());
                assertArrayEquals(zero.toByteArray(), output.outputs().getFirst().toHost());
            }
            probe.observed(SPECIALIZE, LOWER, COMPILE);
            assertArrayEquals(new float[]{rows == 1 ? -3 : -10}, training.run(List.of(zero, target)).toFloatArray());
            probe.observed(SPECIALIZE, LOWER, COMPILE);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void phaseAndObserverFailuresReleaseProtectionAndUnpublishedCompileLeases(String backend) {
        var probe = new CloseProbe();
        try (var runtime = probe.open(backend)) {
            var execution = Execution.on(runtime, probe.logicalTrace);
            var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("needs_extent")));
            assertThrows(IllegalArgumentException.class, () -> execution.function(x.neg()).inputs(x).compile());
            probe.observed(CAPTURE, SPECIALIZE);

            var constant = Tensor.scalar(ScalarValue.float32(3)).neg();
            var sentinel = new AssertionError("observer abort");
            probe.failure = sentinel;
            probe.failOn = CAPTURE;
            assertSame(sentinel, assertThrows(AssertionError.class, () -> execution.compute(constant, Map.of())));
            probe.observed(CAPTURE);
            var program = runtime.withOperation(() -> StableHloLowering.lower(GraphCapture.capture(List.of(constant)),
                    ShapeBindings.empty(), runtime.device().target(), probe.logicalTrace));
            probe.observed(SPECIALIZE, LOWER);
            runtime.withOperation(() -> {
                probe.failure = sentinel;
                probe.failOn = COMPILE;
                assertSame(sentinel, assertThrows(AssertionError.class, () -> runtime.compile(program)));
                probe.observed(COMPILE);
                assertThrows(IllegalStateException.class, runtime::close);
                try (var function = runtime.compile(program); var result = function.execute(List.of())) {
                    assertArrayEquals(HostValue.floats(SCALAR, -3).toByteArray(), result.forwardOutputs().getFirst().toHost());
                }
                assertEquals(TraceCacheStatus.MISS, probe.cache);
                probe.observed(COMPILE);
                return null;
            });

            // Capture without a runtime has no protection, even on this same thread.
            GraphCapture.capture(List.of(constant), TraceContext.of(event -> runtime.close(), Set.of(CAPTURE)));
            assertTrue(runtime.isClosed());
        }
    }

    private static final class CloseProbe {
        final Set<TracePhase> seen = EnumSet.noneOf(TracePhase.class);
        final TraceContext logicalTrace = TraceContext.of(this::observe, Set.of(CAPTURE, SPECIALIZE, LOWER));
        DeviceRuntime runtime;
        TraceCacheStatus cache;
        Runnable duringCallback;
        TracePhase failOn;
        AssertionError failure;

        DeviceRuntime open(String backend) {
            return runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), TraceContext.of(this::observe, Set.of(COMPILE)));
        }

        private void observe(TraceEvent event) {
            seen.add(event.phase());
            assertThrows(IllegalStateException.class, runtime::close, event.phase().name());
            if (event.payload().orElse(null) instanceof TracePayload.Compilation compiled) cache = compiled.cacheStatus();
            if (duringCallback != null) {
                var work = duringCallback;
                duringCallback = null;
                work.run();
            }
            if (event.phase() == failOn) {
                failOn = null;
                throw failure;
            }
        }

        void observed(TracePhase... phases) {
            assertEquals(Set.of(phases), seen);
            seen.clear();
        }
    }
}
