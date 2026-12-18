package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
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

import java.io.IOException;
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
    void trainedAuthoredModelExportsLearnedStateForEditableInference(String backend) throws Exception {
        var shape = Shape.of(4, 1);
        var descriptor = new TensorDescriptor(DataType.FLOAT32, shape);
        var model = Model.builder().inputExact(descriptor).named("projection").linear(1, false)
                .named("drop").dropout(.5).build();
        String weight = "projection/weight";
        String rng = "drop/rng";
        var initial = model.initialState(Map.of(
                weight, HostValue.floats(Shape.of(1, 1), 2).toByteArray(),
                rng, START.toByteArray()));
        var authored = model.source().orElseThrow();
        var inputs = List.of("features");
        var outputs = List.of("scores");
        var inputPort = authored.inputs().getFirst();
        var named = new Model.Source(authored.computation(), authored.structure(), authored.precision(),
                List.of(new Model.DataInput(inputs.getFirst(), inputPort.graphInputIndex(), inputPort.policy())),
                outputs, authored.modeInputIndex(), authored.stateSlots());
        var path = directory.resolve("authored-training-source.synmodel");
        var exported = directory.resolve("prediction.synmodel");
        var edited = directory.resolve("edited-prediction.synmodel");
        Artifacts.save(path, ModelPreparation.inference(Model.fromSource(named, initial), initial));
        var artifact = Artifacts.load(path);
        var reopened = Model.fromSource(artifact.program().source().orElseThrow(), artifact.state());
        var input = HostValue.floats(shape, 7, 3, 2, 5);
        var target = HostValue.floats(shape, 0, 0, 0, 0);
        var data = directory.resolve("train.synbatch");
        BatchFiles.write(data, List.of(descriptor, descriptor), 1,
                List.of(new TrainingBatch(List.of(input, target), 4)));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend)); var source = BatchFiles.open(data)) {
            var execution = Execution.on(runtime);
            var training = execution.training(reopened)
                    .objective(descriptor, (prediction, desired) -> prediction.sub(desired).sum())
                    .optimizer(new Sgd(.125, .5, 0));
            StateSnapshot trained;
            try (var runner = TrainingRunner.create(training, source, RunOptions.epochs(1))) {
                runner.run();
                var checkpoint = runner.checkpoint();
                assertEquals(36d, checkpoint.progress().lastLoss().orElseThrow());
                assertTrue(checkpoint.model().program().training().isPresent());
                trained = checkpoint.model().state();
                RunFiles.save(directory.resolve("trained.synmodel"), checkpoint);
                Artifacts.save(exported, runner.inferenceArtifact());
            }
            var saved = Artifacts.load(exported);
            assertEquals(named, saved.program().source().orElseThrow());
            assertEquals(inputs, saved.program().inputNames());
            assertEquals(outputs, saved.program().outputNames());
            var noContinuation = assertThrows(IOException.class, () -> RunFiles.load(exported));
            assertTrue(noContinuation.getMessage().contains("no run continuation"), noContinuation::getMessage);
            assertThrows(IllegalStateException.class, () -> execution.load(saved).compileTraining());
            assertEquals(model.schema(), saved.state().schema());
            for (var entry : model.schema().entries()) {
                assertEquals(-1L, trained.data(entry.name()).mismatch(saved.state().data(entry.name())), entry.name());
            }
            assertEquals(-1L, HostValue.longs(Shape.of(2), 42, 11).data().mismatch(saved.state().data(rng)));

            var projection = named.structure().children().getFirst();
            var id = projection.useId().orElseThrow();
            var revised = ModelRevision.open(saved).withUseName(id, "readout").build(true);
            Artifacts.save(edited, revised.artifact());
            try (var inference = execution.load(edited).compileInference()) {
                var sourceAfterEdit = inference.program().source().orElseThrow();
                var readout = sourceAfterEdit.structure().children().getFirst();
                assertEquals("readout", readout.layer().name());
                assertEquals(projection.useId(), readout.useId());
                assertEquals(named.stateSlots(), sourceAfterEdit.stateSlots());
                assertEquals(inputs, inference.program().inputNames());
                assertEquals(outputs, inference.program().outputNames());
                // Only rows 0 and 2 survive dropout during training: w = 2 - .125 * 2 * (7 + 2).
                assertArrayEquals(new float[]{-1.75f, -.75f, -.5f, -1.25f},
                        inference.run(List.of(input)).getFirst().toFloatArray());
            }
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
        // A callback that observes its operand's producer cannot be captured as a closed graph.
        var fallback = builder.then(value -> value.provenance().isPresent()
                ? value : value.add(ScalarValue.float32(0))).build();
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
    void rawJavaExportsRunWithoutAPlaceholderHierarchy() throws IOException {
        var value = HostValue.floats(Shape.scalar(), 2);
        var descriptor = value.descriptor();
        var weight = Tensor.input(descriptor);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, descriptor)));
        var initial = StateSnapshot.of(schema, Map.of("weight", value.toByteArray()));
        Model.Definition multiply = (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("weight")));
        var model = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema, Map.of("weight", weight), initial, multiply);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            var inferenceFile = directory.resolve("raw-inference.synmodel");
            var trainingFile = directory.resolve("raw-training.synmodel");
            try (var inference = execution.inference(model).compile()) {
                inference.save(inferenceFile);
            }
            try (var training = execution.training(model).objective(descriptor, (prediction, target) -> prediction.sub(target))
                    .optimizer(new Sgd(.125)).compile()) {
                training.save(trainingFile);
            }
            for (var file : List.of(inferenceFile, trainingFile)) {
                var artifact = Artifacts.load(file);
                assertTrue(artifact.program().structure().isEmpty());
                assertTrue(artifact.program().source().isEmpty());
                assertEquals("Captured", ModelRevision.open(artifact).definition().layer().kind());
            }
            try (var inference = execution.load(inferenceFile).compileInference();
                 var training = execution.load(trainingFile).compileTraining()) {
                assertArrayEquals(new float[]{4}, inference.run(List.of(value)).getFirst().toFloatArray());
                assertArrayEquals(new float[]{2}, training.run(List.of(value, value)).toFloatArray());
            }
            // A caller can deliberately omit the weight from the displayed inspection row.
            var presented = Model.define(model.precision(), model.inputDescriptors(), schema, model.stateInputs(),
                    model.initializations(), multiply, boundary -> {
                        var hidden = new LayerInfo(boundary.name(), boundary.kind(), boundary.inputs(), boundary.outputs(), List.of());
                        return new ModelStructure(hidden, List.of(), Map.of());
                    });
            var described = directory.resolve("explicit-inspection.synmodel");
            try (var inference = execution.inference(presented).compile()) {
                inference.save(described);
            }
            var restored = Artifacts.load(described);
            assertTrue(restored.program().structure().isEmpty());
            assertTrue(restored.program().source().isEmpty());
            try (var inference = execution.load(restored).compileInference()) {
                assertArrayEquals(new float[]{4}, inference.run(List.of(value)).getFirst().toFloatArray());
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
