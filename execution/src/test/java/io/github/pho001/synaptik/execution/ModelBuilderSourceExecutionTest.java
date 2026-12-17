package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.StructuredScopes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.Sgd;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class ModelBuilderSourceExecutionTest {
    private static final Shape VECTOR = Shape.of(4);
    private static final TensorDescriptor IDS = new TensorDescriptor(DataType.INT64, VECTOR);
    private static final TensorDescriptor FLAG = new TensorDescriptor(DataType.BOOL, Shape.scalar());
    private static final String RNG = "features/regularized/drop/rng";
    private static final HostValue START = HostValue.longs(Shape.of(2), 42, 7);
    @TempDir Path directory;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void inferenceReexportPreservesAuthoredRandomStateWithoutRunningTraining(String backend) throws Exception {
        var model = builderModel(.5, true);
        var initial = model.initialState(Map.of(RNG, START.toByteArray()));
        var path = directory.resolve("initial.synmodel");
        var exported = directory.resolve("exported.synmodel");
        var values = HostValue.floats(VECTOR, 2, 3, 5, 7);
        var indices = HostValue.longs(VECTOR, 3, 1, 0, 2);
        var publicTrue = HostValue.copyOf(FLAG, new byte[]{1});
        var publicFalse = HostValue.copyOf(FLAG, new byte[]{0});
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var session = execution.inference(model).initialState(initial).compile()) {
                session.save(path);
            }
            try (var session = execution.load(path).compileInference()) {
                assertArrayEquals(new float[]{7, 3, 2, 5, 7, 3, 2, 5},
                        session.run(List.of(values, indices, publicTrue)).getFirst().toFloatArray());
                session.save(exported);
            }
            var restored = Artifacts.load(exported);
            assertTrue(restored.program().structure().isEmpty());
            assertTrue(restored.runSection().isEmpty());
            assertEquals(-1L, initial.data(RNG).mismatch(restored.state().data(RNG)));
            var editable = Model.fromSource(restored.program().source().orElseThrow(), restored.state());
            try (var session = execution.inference(editable).compile()) {
                assertArrayEquals(new float[]{7, 3, 2, 5, 7, 3, 2, 5},
                        session.run(List.of(values, indices, publicTrue)).getFirst().toFloatArray());
                assertEquals(-1L, initial.data(RNG).mismatch(session.snapshot().data(RNG)));
            }
            var data = Tensor.input(values.descriptor());
            var ids = Tensor.input(IDS);
            var flag = Tensor.input(FLAG);
            var rng = Tensor.input(START.descriptor());
            var training = editable.forward(List.of(data, ids, flag), Map.of(RNG, rng), ForwardMode.TRAINING);
            var cursor = HostValue.copyOf(START.descriptor(), editable.initialState().data(RNG)
                    .toArray(java.lang.foreign.ValueLayout.JAVA_BYTE));
            var actual = execution.compute(List.of(training.output(), training.updates().get(RNG)),
                    Map.of(data, values, ids, indices, flag, publicFalse, rng, cursor));
            assertArrayEquals(new float[]{14, 0, 4, 0, 7, 3, 2, 5}, actual.getFirst().toFloatArray());
            assertArrayEquals(new long[]{42, 11}, actual.getLast().toLongArray());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void reopenedAuthoredModelCompilesTrainingAndAdvancesItsSavedDropout(String backend) throws Exception {
        var shape = Shape.of(4, 1);
        var descriptor = new TensorDescriptor(DataType.FLOAT32, shape);
        var model = Model.builder().inputExact(descriptor).named("projection").linear(1, false)
                .named("drop").dropout(.5).build();
        var initial = model.initialState(Map.of(
                "projection/weight", HostValue.floats(Shape.of(1, 1), 2).toByteArray(),
                "drop/rng", START.toByteArray()));
        var path = directory.resolve("authored-training-source.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, initial));
        var artifact = Artifacts.load(path);
        var reopened = Model.fromSource(artifact.program().source().orElseThrow(), artifact.state());
        var input = HostValue.floats(shape, 7, 3, 2, 5);
        var target = HostValue.floats(shape, 0, 0, 0, 0);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).training(reopened)
                     .objective(descriptor, (prediction, desired) -> prediction.sub(desired).sum())
                     .optimizer(new Sgd(.125)).compile()) {
            assertArrayEquals(new float[]{36}, session.run(List.of(input, target)).toFloatArray());
            var trained = session.artifact();
            assertEquals(artifact.program().source(), trained.program().source());
            assertArrayEquals(new long[]{42, 11}, HostValue.copyOf(START.descriptor(),
                    trained.state().data("drop/rng").toArray(java.lang.foreign.ValueLayout.JAVA_BYTE)).toLongArray());
        }
    }

    @Test
    void authoredAndJavaLinearUseTheSamePreviouslyPublishedWeightAndBias() {
        var matrix = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
        var weight = Tensor.input(matrix);
        var bias = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, matrix),
                new StateEntry("bias", StateRole.PARAMETER, bias.descriptor())));
        var update = Model.define(PrecisionPolicy.FLOAT32, List.of(matrix), schema, Map.of("weight", weight, "bias", bias),
                (inputs, state, mode) -> new ForwardResult(List.of(state.get("weight")), mode == ForwardMode.INFERENCE
                        ? Map.of() : Map.of("weight", inputs.getFirst(), "bias", inputs.getFirst().sum(0))));
        var child = Model.builder().inputExact(matrix).then("update", update).build();
        var builder = Model.builder().inputExact(matrix).then("embedded", child).named("projection").linear(weight, bias);
        var authored = builder.build();
        // Non-Concat forks still use the ordinary Java composition.
        var fallback = builder.fork("requires-java").branch("one", branch -> branch.identity())
                .branch("zero", branch -> branch.then(value -> value.mul(ScalarValue.float32(0)))).add().build();
        assertTrue(authored.source().isPresent());
        assertTrue(fallback.source().isEmpty());

        var x = Tensor.input(matrix);
        var w = Tensor.input(matrix);
        var b = Tensor.input(bias.descriptor());
        var state = Map.of("embedded/update/weight", w, "embedded/update/bias", b);
        var values = Map.of(x, HostValue.floats(Shape.of(2, 2), 2, 0, 1, 3),
                w, HostValue.floats(Shape.of(2, 2), 1, 2, 3, 4), b, HostValue.floats(Shape.of(2), -1, 4));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            for (var mode : ForwardMode.values()) {
                var outputs = execution.compute(List.of(authored.forward(List.of(x), state, mode).output(),
                        fallback.forward(List.of(x), state, mode).output()), values);
                // Training uses W @ X.T + sum_rows(X); inference uses W @ W.T + the saved bias.
                var expected = mode == ForwardMode.TRAINING ? new float[]{5, 10, 9, 18} : new float[]{4, 15, 10, 29};
                for (var output : outputs) assertArrayEquals(expected, output.toFloatArray(), mode.name());
            }
        }
    }

    @Test
    void rawModelKeepsLegacyInspectionWhenCompiledForInferenceAndTraining() {
        var value = HostValue.floats(Shape.scalar(), 2);
        var descriptor = value.descriptor();
        var weight = Tensor.input(descriptor);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, descriptor)));
        var initial = StateSnapshot.of(schema, Map.of("weight", value.toByteArray()));
        var model = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema, Map.of("weight", weight), initial,
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("weight"))));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            try (var inference = execution.inference(model).compile()) {
                assertArrayEquals(new float[]{4}, inference.run(List.of(value)).getFirst().toFloatArray());
                assertEquals(model.structure(), inference.artifact().program().structure().orElseThrow());
            }
            try (var training = execution.training(model).objective(descriptor, (prediction, target) -> prediction.sub(target))
                    .optimizer(new Sgd(.125)).compile()) {
                assertArrayEquals(new float[]{2}, training.run(List.of(value, value)).toFloatArray());
                assertEquals(model.structure(), training.artifact().program().structure().orElseThrow());
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void fixedDropoutUsesExplicitModeAndStateWithoutChangingConcatOrder(String backend) {
        var data = Tensor.input(DataType.FLOAT32, VECTOR);
        var ids = Tensor.input(IDS);
        var flag = Tensor.input(FLAG);
        var rng = Tensor.input(START.descriptor());
        var inputs = List.of(data, ids, flag);
        var values = HostValue.floats(VECTOR, 2, 3, 5, 7);
        var indices = HostValue.longs(VECTOR, 3, 1, 0, 2);
        var publicTrue = HostValue.copyOf(FLAG, new byte[]{1});
        var publicFalse = HostValue.copyOf(FLAG, new byte[]{0});
        var inferenceValues = new float[]{7, 3, 2, 5, 7, 3, 2, 5};
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            for (double probability : new double[]{0, .5}) {
                for (boolean dropoutFirst : new boolean[]{false, true}) {
                    var model = builderModel(probability, dropoutFirst);
                    assertTrue(model.source().isPresent());
                    var state = Map.of(RNG, rng);
                    var inference = model.forward(inputs, state, ForwardMode.INFERENCE);
                    assertTrue(inference.updates().isEmpty());
                    // A true public Bool must not enable training or introduce an RNG dependency.
                    assertArrayEquals(inferenceValues, execution.compute(inference.output(),
                            Map.of(data, values, ids, indices, flag, publicTrue)).toFloatArray());
                    try (var session = execution.inference(model).compile()) {
                        assertEquals(List.of(values.descriptor(), IDS, FLAG), session.inputDescriptors());
                        assertArrayEquals(inferenceValues, session.run(List.of(values, indices, publicTrue)).getFirst().toFloatArray());
                        assertEquals(-1L, session.snapshot().data(RNG).mismatch(model.initialState().data(RNG)));
                    }

                    var training = model.forward(inputs, state, ForwardMode.TRAINING);
                    // A false public Bool must not disable training. Even p=0 consumes the four draws.
                    var outputs = execution.compute(List.of(training.output(), training.updates().get(RNG)),
                            Map.of(data, values, ids, indices, flag, publicFalse, rng, START));
                    float[] expected = probability == 0 ? inferenceValues : dropoutFirst
                            ? new float[]{14, 0, 4, 0, 7, 3, 2, 5} : new float[]{7, 3, 2, 5, 14, 0, 4, 0};
                    assertArrayEquals(expected, outputs.getFirst().toFloatArray());
                    assertArrayEquals(new long[]{42, 11}, outputs.getLast().toLongArray());
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void opaqueCustomStepRetainsItsStateAcrossTheNeighboringGather(String backend) {
        var offset = Tensor.input(DataType.FLOAT32, Shape.scalar());
        String name = "custom/offset";
        var schema = new StateSchema(List.of(new StateEntry(name, StateRole.BUFFER, offset.descriptor())));
        var model = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, VECTOR))
                .named("custom").then(schema, Map.of(name, offset), (value, state) -> value.add(state.get(name)))
                .named("selected").gather("ids", 0).input("ids", IDS).build();
        var source = model.source().orElseThrow();
        assertTrue(source.stateSlots().containsKey(name));
        var values = HostValue.floats(VECTOR, 2, 3, 5, 7);
        var indices = HostValue.longs(VECTOR, 3, 1, 0, 3);
        var supplied = HostValue.floats(Shape.scalar(), 10);
        var snapshot = StateSnapshot.of(schema, Map.of(name, supplied.toByteArray()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var session = Execution.on(runtime).inference(model).initialState(snapshot).compile()) {
            assertArrayEquals(new float[]{17, 13, 12, 17}, session.run(List.of(values, indices)).getFirst().toFloatArray());
            assertEquals(-1L, session.snapshot().data(name).mismatch(supplied.data()));
        }
    }

    @Test
    void publicAutogradValidationIsNotRemovedFromACallback() {
        var flag = Tensor.input(FLAG);
        var input = Tensor.input(DataType.FLOAT32, VECTOR);
        var yes = Tensor.input(input.descriptor());
        var no = Tensor.input(input.descriptor());
        var selected = RuntimeControlOps.conditional(flag, List.of(input),
                FunctionBody.recomputing(List.of(yes), List.of(yes.neg())),
                FunctionBody.recomputing(List.of(no), List.of(no))).getFirst();
        var model = Model.builder().inputExact(selected.descriptor())
                .then(value -> {
                    StructuredScopes.validateForAutograd(List.of(value));
                    return value;
                }).build();

        var plain = Tensor.input(selected.descriptor());
        assertSame(plain, model.forward(plain));
        assertTrue(model.source().isEmpty());
        assertThrows(UnsupportedOperationException.class, () -> model.forward(selected));
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void closedScalarAliasKeepsItsGradientThroughBothOperandEdges(String backend) {
        var captured = Tensor.scalar(ScalarValue.float32(3));
        var independent = Tensor.scalar(ScalarValue.float32(3));
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(captured.descriptor()), new StateSchema(List.of()),
                Map.of(), (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().add(captured)));
        var model = Model.builder().inputExact(captured.descriptor()).then("add", child).build();
        var sharedGradient = model.forward(captured).backward().get(captured);
        var independentGradient = model.forward(independent).backward().get(independent);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            var results = execution.compute(List.of(sharedGradient, independentGradient), Map.of());
            assertArrayEquals(new float[]{2}, results.getFirst().toFloatArray());
            assertArrayEquals(new float[]{1}, results.getLast().toFloatArray());
        }
    }

    private static Model builderModel(double probability, boolean dropoutFirst) {
        var builder = Model.builder().input(DataType.FLOAT32, 4).named("selected").gather("ids", 0)
                .input("ids", IDS).input("publicFlag", FLAG);
        var fork = builder.fork("features");
        if (dropoutFirst) {
            fork.branch("regularized", branch -> branch.named("drop").dropout(probability));
            fork.branch("plain", branch -> branch.identity());
        } else {
            fork.branch("plain", branch -> branch.identity());
            fork.branch("regularized", branch -> branch.named("drop").dropout(probability));
        }
        return fork.concat(0).build();
    }
}
