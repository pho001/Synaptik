package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.xla.XlaBackend;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class ModelArtifactSessionTest {
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    private static final LossScaling SCALING = new LossScaling(8, 2, 2, .5f, 1, 64);
    @TempDir Path directory;

    @ParameterizedTest(name = "{0}, structured={1}")
    @CsvSource({"xla,false", "xla,true", "iree,false", "iree,true"})
    void inferenceExportKeepsOnlyPredictionWeightsAcrossReopen(String backend, boolean structured) throws Exception {
        var weight = HostValue.floats(Shape.scalar(), Math.nextUp(1.75f));
        var model = weightedArtifactWithTrainingBuffer(weight, structured);
        var full = directory.resolve("full.synmodel");
        var exported = directory.resolve("prediction.synmodel");
        var changed = directory.resolve("changed.synmodel");
        var replacement = HostValue.floats(Shape.scalar(), -2.5f);
        Artifacts.save(full, model);
        var inputs = List.of(HostValue.floats(Shape.scalar(), 4));
        float expectedPrediction = Math.nextUp(7f);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var session = execution.load(full).compileInference()) {
                assertEquals(expectedPrediction, session.run(inputs).getFirst().toFloatArray()[0]);
                var original = session.snapshot();
                session.restore(StateSnapshot.of(session.schema(), Map.of("weight", replacement.toByteArray())));
                session.save(changed);
                session.restore(original);
                session.save(exported);
            }
            var modified = Artifacts.load(changed);
            assertArrayEquals(replacement.toByteArray(), bytes(modified.state(), "weight"));
            assertEquals(model.inferenceOnly().program(), modified.program());
            try (var reopened = execution.load(modified).compileInference()) {
                assertEquals(-10f, reopened.run(inputs).getFirst().toFloatArray()[0]);
            }
            var saved = Artifacts.load(exported);
            assertTrue(saved.program().statefulTraining().isEmpty());
            assertEquals(List.of(model.state().schema().entry("weight")), saved.state().schema().entries());
            assertArrayEquals(weight.toByteArray(), bytes(saved.state(), "weight"));
            assertEquals(model.inferenceOnly().program(), saved.program());
            try (var reopened = execution.load(saved).compileInference()) {
                assertEquals(expectedPrediction, reopened.run(inputs).getFirst().toFloatArray()[0]);
                assertSnapshot(saved.state(), reopened.snapshot());
            }
        }
    }

    private static ModelArtifact weightedArtifactWithTrainingBuffer(HostValue weight, boolean structured) {
        var descriptor = weight.descriptor();
        var type = new ValueType.Tensor(descriptor);
        var parameter = new StateEntry("weight", StateRole.PARAMETER, descriptor);
        var weights = new StateSchema(List.of(parameter));
        var fullSchema = new StateSchema(List.of(parameter, new StateEntry("phase/b", StateRole.BUFFER, descriptor)));
        var x = Tensor.input(descriptor);
        var w = Tensor.input(descriptor);
        var multiply = StateCapture.capture(CaptureRequest.forward(List.of(x.mul(w))).withInputs(List.of(x, w)),
                weights, Map.of("weight", w), Map.of());
        ModelProgram program;
        if (structured) {
            var input = new StructuredGraph.Port("x", type);
            var output = new StructuredGraph.Port("y", type);
            var kernel = new StructuredGraph.Kernel(List.of("x"), List.of(output), multiply, Map.of(), Map.of("weight", "weight"));
            var block = new StructuredGraph.Block(List.of(input), List.of(kernel), List.of(output));
            program = ModelProgram.structured(new StructuredGraph(block, weights));
        } else {
            program = new ModelProgram(multiply, Optional.empty(), Map.of());
        }
        var training = StatefulTraining.builder(fullSchema);
        var update = training.values();
        update.write("phase/b", update.input("target", type));
        training.algorithm("train", Optional.empty(), Optional.of(update.build()));
        var state = StateSnapshot.of(fullSchema, Map.of("weight", weight.toByteArray(), "phase/b", new byte[Float.BYTES]));
        return new ModelArtifact(program.withStatefulTraining(training.build()), state);
    }

    @Test
    void convolutionAndPoolTrainingResumeFromTheSavedOptimizerState() throws Exception {
        Model model = Model.builder().input(DataType.FLOAT64, 1, 1, 6, 6)
                .precision(PrecisionPolicy.FLOAT64).conv2d(2, 2, 2).maxPool2d(2, 2)
                .conv2d(2, 1, 1).maxPool2d(2, 2).flatten().linear(1).build();
        var values = new java.util.LinkedHashMap<String, byte[]>();
        for (var entry : model.schema().entries()) {
            double[] data = new double[Math.toIntExact(entry.descriptor().shape().elementCount())];
            java.util.Arrays.fill(data, .125);
            values.put(entry.name(), encode(DataType.FLOAT64, data));
        }
        double[] image = new double[36];
        for (int i = 0; i < image.length; i++) image[i] = (i + 1) / 36.0;
        var inputs = List.of(host(model.inputDescriptor(), image), host(model.outputDescriptor(), 0));
        Path path = directory.resolve("cnn.synmodel");
        StateSnapshot saved, expected;
        double expectedLoss;
        try (var runtime = XlaBackend.open();
             var session = regression(Execution.on(runtime), model, new Sgd(.01, .25, .001))
                     .initialState(model.initialState(values)).compile()) {
            session.run(inputs);
            saved = session.snapshot();
            session.save(path);
            expectedLoss = read(session.run(inputs).toByteArray(), DataType.FLOAT64);
            expected = session.snapshot();
        }
        try (var runtime = XlaBackend.open();
             var resumed = Execution.on(runtime).load(path).compileTraining()) {
            assertSnapshot(saved, resumed.snapshot());
            assertEquals(expectedLoss, read(resumed.run(inputs).toByteArray(), DataType.FLOAT64), 1e-12);
            assertSnapshot(expected, resumed.snapshot());
        }
    }

    @Test
    void everyPrecisionExportsCurrentInferenceAndTrainingWithNoFrontendRecaptureOnLoad() throws Exception {
        for (var precision : PrecisionPolicy.values()) {
            var calls = new AtomicInteger();
            Tensor weight = Tensor.input(precision.parameterType(), Shape.of(1, 1));
            Model model = Model.builder().input(precision.parameterType(), 1, 1).precision(precision)
                    .linear(weight).build();
            var initial = model.initialState(Map.of(model.parameters().getFirst(), encode(precision.parameterType(), 2)));
            var input = host(model.inputDescriptor(), 3);
            var target = host(model.outputDescriptor(), 0);
            Path full = directory.resolve(precision + ".synmodel");
            Path inference = directory.resolve(precision + "-inference.synmodel");
            StateSnapshot expected;
            byte[] prediction;
            try (var runtime = XlaBackend.open();
                 var session = Execution.on(runtime).training(model).initialState(initial)
                         .objective(model.outputDescriptor(), (value, truth) -> {
                             calls.incrementAndGet();
                             Tensor error = value.sub(truth);
                             return error.mul(error).sum();
                         }).optimizer(new Sgd(.125)).compile()) {
                assertEquals(36, read(session.run(List.of(input, target)).toByteArray(), model.outputDescriptor().dataType()), .001);
                expected = session.snapshot();
                try (var x = runtime.upload(input.descriptor(), input.data()); var result = session.infer(List.of(x))) {
                    prediction = result.outputs().getFirst().toHost();
                    assertEquals(-7.5, read(prediction, model.outputDescriptor().dataType()), .001);
                }
                session.save(full);
                session.saveInference(inference);
            }
            int capturedCalls = calls.get();
            try (var runtime = XlaBackend.open();
                 var resumed = Execution.on(runtime).load(full).compileTraining();
                 var loaded = Execution.on(runtime).load(inference).compileInference()) {
                assertEquals(capturedCalls, calls.get(), "Loading must not invoke original callbacks");
                assertEquals(model.source(), resumed.program().source());
                assertEquals(model.source(), loaded.program().source());
                assertSnapshot(expected, resumed.snapshot());
                assertEquals(new Sgd(.125), resumed.optimizer());
                assertEquals(model.parameters(), resumed.parameters());
                assertArrayEquals(prediction, loaded.run(List.of(input)).getFirst().toByteArray());
                assertSnapshot(expected.project(model.schema()), loaded.snapshot());
                assertThrows(IllegalStateException.class, () -> Execution.on(runtime).load(inference).compileTraining());
            }
        }
    }

    @Test
    void bothOptimizersContinueBitExactlyWithFrozenSelectionAndScalerMetadata() throws Exception {
        for (Optimizer optimizer : List.of(new Sgd(.125, .5, .1), new AdamW(.05, .7, .8, .01, .1))) {
            Model model = selectedModel();
            var inputs = List.of(host(SCALAR, .5), host(SCALAR, 1));
            Path path = directory.resolve(optimizer.getClass().getSimpleName() + ".synmodel");
            StateSnapshot saved;
            StateSnapshot expected;
            byte[] loss;
            ModelArtifact inference;
            try (var runtime = XlaBackend.open(); var session = regression(Execution.on(runtime), model, optimizer)
                    .parameters(List.of("weight")).lossScaling(SCALING).compile()) {
                session.run(inputs);
                session.run(inputs);
                saved = session.snapshot();
                session.save(path);
                inference = session.inferenceArtifact();
                assertTrue(inference.program().training().isEmpty());
                assertEquals(model.schema(), inference.state().schema());
                session.run(inputs);
                loss = session.run(inputs).toByteArray();
                expected = session.snapshot();
                assertArrayEquals(encode(DataType.FLOAT64, 1), bytes(expected, "fixed"));
            }
            try (var runtime = XlaBackend.open(); var loaded = Execution.on(runtime).load(path).compileTraining();
                 var predict = Execution.on(runtime).load(inference).compileInference()) {
                assertEquals(optimizer, loaded.optimizer());
                assertEquals(List.of("weight"), loaded.parameters());
                assertEquals(java.util.Optional.of(SCALING), loaded.lossScaling());
                assertSnapshot(saved, loaded.snapshot());
                for (int replay = 0; replay < 2; replay++) {
                    loaded.run(inputs);
                    assertArrayEquals(loss, loaded.run(inputs).toByteArray());
                    assertSnapshot(expected, loaded.snapshot());
                    loaded.restore(saved);
                }
                assertSnapshot(saved.project(model.schema()), predict.snapshot());
            }
        }
    }

    @Test
    void batchNormDropoutRngAndScalerSkipSurviveStoredTrainingAndInferencePrograms() throws Exception {
        Model model = Model.builder().input(DataType.FLOAT64, 2, 1).precision(PrecisionPolicy.FLOAT64).seed(19)
                .batchNorm(1, .25, 1).dropout(.5).build();
        var initial = model.initialState(Map.of("layers/1/rng", longs(Long.MIN_VALUE + 17, Long.MAX_VALUE - 2)));
        var values = List.of(host(model.inputDescriptor(), 1, 3), host(model.outputDescriptor(), 0, 0));
        Path path = directory.resolve("mode.synmodel");
        StateSnapshot saved;
        StateSnapshot expected;
        byte[] expectedLoss;
        byte[] prediction;
        try (var runtime = XlaBackend.open(); var session = regression(Execution.on(runtime), model,
                new AdamW(.05, .5, .75, .2, .1)).initialState(initial).lossScaling(SCALING).compile()) {
            session.run(values);
            StateSnapshot beforeSkip = session.snapshot();
            session.run(List.of(values.getFirst(), host(model.outputDescriptor(), Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY)));
            StateSnapshot afterSkip = session.snapshot();
            assertArrayEquals(bytes(beforeSkip, "optimizer/adamw/step"), bytes(afterSkip, "optimizer/adamw/step"));
            assertArrayEquals(longs(Long.MIN_VALUE + 17, Long.MAX_VALUE), bytes(beforeSkip, "layers/1/rng"));
            assertArrayEquals(longs(Long.MIN_VALUE + 17, Long.MIN_VALUE + 1), bytes(afterSkip, "layers/1/rng"));
            assertEquals(.5, read(bytes(beforeSkip, "layers/0/runningMean"), DataType.FLOAT64), 0);
            assertEquals(.875, read(bytes(afterSkip, "layers/0/runningMean"), DataType.FLOAT64), 0);
            saved = afterSkip;
            session.save(path);
            try (var input = runtime.upload(values.getFirst().descriptor(), values.getFirst().data());
                 var result = session.infer(List.of(input))) {
                prediction = result.outputs().getFirst().toHost();
            }
            session.run(values);
            expectedLoss = session.run(values).toByteArray();
            expected = session.snapshot();
        }
        try (var runtime = XlaBackend.open(); var loaded = Execution.on(runtime).load(path).compileTraining();
             var inference = Execution.on(runtime).load(path).compileInference()) {
            assertSnapshot(saved, loaded.snapshot());
            assertEquals(model.schema(), inference.schema(), "Inference must not upload optimizer/scaler slots");
            assertArrayEquals(prediction, inference.run(List.of(values.getFirst())).getFirst().toByteArray());
            assertSnapshot(saved.project(model.schema()), inference.snapshot());
            var exported = directory.resolve("mode-editable.synmodel");
            inference.save(exported);
            var editorial = Artifacts.load(exported);
            assertTrue(editorial.runSection().isEmpty());
            assertTrue(editorial.program().training().isEmpty());
            assertSnapshot(saved.project(model.schema()), editorial.state());
            loaded.run(values);
            assertArrayEquals(expectedLoss, loaded.run(values).toByteArray());
            assertSnapshot(expected, loaded.snapshot());
        }
    }

    @ParameterizedTest
    @CsvSource({"xla", "iree"})
    void trainedAuthoredDropoutKeepsItsAdvancedCursorThroughAnInferenceReexport(String backend) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 4));
        var model = Model.builder().inputExact(input).seed(19).linear(1, false).dropout(.5).build();
        var rng = "layers/1/rng";
        var initial = model.initialState(Map.of(rng, longs(42, 7)));
        var features = HostValue.floats(Shape.of(1, 4), 1, 2, 3, 4);
        var target = HostValue.floats(Shape.of(1, 1), 0);
        var trained = directory.resolve("trained.synmodel");
        var exported = directory.resolve("editable.synmodel");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var session = regression(execution, model, new Sgd(.125)).initialState(initial).compile()) {
                session.run(List.of(features, target));
                session.save(trained);
            }
            try (var session = execution.load(trained).compileInference()) {
                session.run(List.of(features));
                session.save(exported);
            }
            var restored = Artifacts.load(exported);
            assertSnapshot(Artifacts.load(trained).state().project(model.schema()), restored.state());
            var editable = Model.fromSource(restored.program().source().orElseThrow(), restored.state());
            assertArrayEquals(longs(42, 8), bytes(editable.initialState(), rng));
        }
    }

    @Test
    void integerEmbeddingAndNormsPreserveCheckedSemanticsAcrossArtifactReload() throws Exception {
        for (DataType type : List.of(DataType.INT32, DataType.INT64)) {
            for (Optimizer optimizer : List.of(new Sgd(.125, .5, .1), new AdamW(.05, .5, .75, .2, .1))) {
                var policy = type == DataType.INT32 ? PrecisionPolicy.MIXED_FLOAT16 : PrecisionPolicy.MIXED_BFLOAT16;
                Model model = Model.builder().input(type, 3).precision(policy).seed(31).embedding(4, 2)
                        .layerNorm(Shape.of(2), 1).rmsNorm(Shape.of(2), 1).build();
                var ids = HostValue.copyOf(model.inputDescriptor(), indices(type, 1, 1, 3));
                var target = host(model.outputDescriptor(), 0, 1, 1, 0, -1, 1);
                var values = List.of(ids, target);
                Path path = directory.resolve(type + "-" + optimizer.getClass().getSimpleName() + ".synmodel");
                StateSnapshot saved;
                StateSnapshot expected;
                byte[] loss;
                byte[] prediction;
                try (var runtime = XlaBackend.open(); var session = regression(Execution.on(runtime), model, optimizer)
                        .lossScaling(SCALING).compile()) {
                    session.run(values);
                    saved = session.snapshot();
                    session.save(path);
                    try (var x = runtime.upload(ids.descriptor(), ids.data()); var result = session.infer(List.of(x))) {
                        prediction = result.outputs().getFirst().toHost();
                    }
                    loss = session.run(values).toByteArray();
                    expected = session.snapshot();
                }
                try (var runtime = XlaBackend.open(); var loaded = Execution.on(runtime).load(path).compileTraining();
                     var inference = Execution.on(runtime).load(path).compileInference();
                     var x = runtime.upload(ids.descriptor(), ids.data());
                     var y = runtime.upload(target.descriptor(), target.data())) {
                    for (long bad : new long[]{-1, 4, type == DataType.INT32 ? Integer.MAX_VALUE : Long.MAX_VALUE}) {
                        byte[] invalidBytes = indices(type, 1, bad, 1);
                        try (var invalid = runtime.upload(ids.descriptor(), invalidBytes)) {
                            assertThrows(IllegalArgumentException.class, () -> loaded.step(List.of(invalid, y)));
                            assertThrows(IllegalArgumentException.class, () -> inference.infer(List.of(invalid)));
                            assertSnapshot(saved, loaded.snapshot());
                            assertSnapshot(saved.project(model.schema()), inference.snapshot());
                            assertArrayEquals(invalidBytes, invalid.toHost());
                        }
                    }
                    assertArrayEquals(prediction, inference.run(List.of(ids)).getFirst().toByteArray());
                    assertArrayEquals(loss, loaded.run(values).toByteArray());
                    assertSnapshot(expected, loaded.snapshot());
                    assertArrayEquals(ids.toByteArray(), x.toHost());
                    assertArrayEquals(target.toByteArray(), y.toHost());
                }
            }
        }
    }

    @Test
    void inferenceBorrowsRuntimeAndInputsRejectsInvalidCallsAndLetsPublicationsOutliveSession() throws Exception {
        var events = new ArrayList<TraceEvent>();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add)); var other = XlaBackend.open();
             var session = Execution.on(runtime).inference(selectedModel()).compile();
             var x = runtime.upload(SCALAR, encode(DataType.FLOAT64, 3));
             var foreign = other.upload(SCALAR, encode(DataType.FLOAT64, 3));
             var wrongShape = runtime.upload(new TensorDescriptor(DataType.FLOAT64, Shape.of(1)), encode(DataType.FLOAT64, 3));
             var wrongType = runtime.upload(new TensorDescriptor(DataType.FLOAT32, Shape.scalar()), encode(DataType.FLOAT32, 3))) {
            StateSnapshot initial = session.snapshot();
            assertThrows(IllegalArgumentException.class, () -> session.infer(List.of(foreign)));
            assertThrows(IllegalArgumentException.class, () -> session.infer(List.of(wrongShape)));
            assertThrows(IllegalArgumentException.class, () -> session.infer(List.of(wrongType)));
            assertThrows(IllegalArgumentException.class, () -> session.infer(List.of()));
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(host(wrongType.descriptor(), 3))));
            assertThrows(IllegalArgumentException.class, () -> session.restore(StateSnapshot.of(new StateSchema(List.of()), Map.of())));
            DeviceBuffer closed = runtime.upload(SCALAR, encode(DataType.FLOAT64, 3));
            closed.close();
            assertThrows(IllegalStateException.class, () -> session.infer(List.of(closed)));
            assertSnapshot(initial, session.snapshot());
            long downloads = count(events, TracePhase.DEVICE_TO_HOST);
            long uploads = count(events, TracePhase.HOST_TO_DEVICE);
            long compilations = count(events, TracePhase.COMPILE);
            try (var result = session.infer(List.of(x))) {
                assertEquals(downloads, count(events, TracePhase.DEVICE_TO_HOST));
                assertEquals(uploads, count(events, TracePhase.HOST_TO_DEVICE));
                assertEquals(compilations, count(events, TracePhase.COMPILE));
                var replacement = StateSnapshot.of(session.schema(), Map.of("weight", encode(DataType.FLOAT64, 4), "fixed", encode(DataType.FLOAT64, 1)));
                session.restore(replacement);
                assertEquals(13, read(session.run(List.of(host(SCALAR, 3))).getFirst().toByteArray(), DataType.FLOAT64));
                session.restore(initial);
                Path path = directory.resolve("inference.synmodel");
                session.save(path);
                assertSnapshot(initial, Artifacts.load(path).state());
                session.close();
                assertEquals(7, read(result.outputs().getFirst().toHost(), DataType.FLOAT64));
                assertSnapshot(initial, result.nextState().snapshot());
                assertFalse(runtime.isClosed());
                assertFalse(x.isClosed());
            }
            assertThrows(IllegalStateException.class, session::artifact);
        }
    }

    @Test
    void inferenceTraceReentryRejectsBeforeLifecycleMutationAndRuntimeClosureRemainsBorrowed() {
        var reference = new AtomicReference<InferenceSession>();
        var saved = new AtomicReference<StateSnapshot>();
        var rejections = new AtomicInteger();
        TraceContext trace = TraceContext.of(event -> {
            var session = reference.get();
            if (session == null || event.phase() != TracePhase.EXECUTE) return;
            assertThrows(IllegalStateException.class, session::close);
            assertThrows(IllegalStateException.class, session::artifact);
            assertThrows(IllegalStateException.class, () -> session.restore(saved.get()));
            assertFalse(session.isClosed());
            rejections.incrementAndGet();
        });
        try (var runtime = XlaBackend.open(trace); var session = Execution.on(runtime).inference(selectedModel()).compile()) {
            saved.set(session.snapshot());
            reference.set(session);
            assertEquals(7, read(session.run(List.of(host(SCALAR, 3))).getFirst().toByteArray(), DataType.FLOAT64));
            assertTrue(rejections.get() > 0);
            assertSnapshot(saved.get(), session.snapshot());
            runtime.close();
            assertTrue(session.isClosed());
            assertThrows(IllegalStateException.class, session::snapshot);
            session.close();
        }
    }

    @Test
    void savedAuthoredDimensionsAndTemporaryRuntimeBoundsAreIndependent() throws Exception {
        var batch = new DynamicDimension("batch");
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.ofDimensions(batch));
        Model model = Model.builder().inputExact(descriptor).precision(PrecisionPolicy.FLOAT64).relu().build();
        Path fixed = directory.resolve("fixed.synmodel");
        Path dynamic = directory.resolve("dynamic.synmodel");
        Path temporary = directory.resolve("temporary.synmodel");
        var two = new ShapeBindings(Map.of(batch, 2L));
        var three = new ShapeBindings(Map.of(batch, 3L));
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            try (var original = execution.inference(model).shapes(two).compile();
                 var symbolic = execution.inference(model).compile()) {
                assertArrayEquals(new double[]{0, 2}, original.run(List.of(HostValue.doubles(Shape.of(2), -1, 2)))
                        .getFirst().toDoubleArray());
                original.save(fixed);
                symbolic.save(dynamic);
            }
            try (var defaults = execution.load(fixed).compileInference();
                 var override = execution.load(fixed).shapes(three).compileInference();
                 var constrained = execution.load(dynamic).constrainShapes(three).compileInference()) {
                assertEquals(List.of(new TensorDescriptor(DataType.FLOAT64, Shape.of(2))), defaults.inputDescriptors());
                var values = List.of(HostValue.doubles(Shape.of(3), -1, 2, -3));
                assertArrayEquals(new double[]{0, 2, 0}, override.run(values).getFirst().toDoubleArray());
                assertArrayEquals(new double[]{0, 2, 0}, constrained.run(values).getFirst().toDoubleArray());
                assertEquals(three.dimensions(), override.artifact().program().dimensions());
                assertEquals(model.source(), defaults.program().source());
                assertEquals(model.source(), override.program().source());
                assertNotEquals(defaults.program().phaseOrigins(), override.program().phaseOrigins());
                constrained.save(temporary);
            }
            var restored = Artifacts.load(temporary);
            assertEquals(Artifacts.load(dynamic).program().phaseOrigins(), restored.program().phaseOrigins());
            assertTrue(restored.program().dimensions().isEmpty());
            try (var session = execution.load(restored).compileInference()) {
                assertArrayEquals(new double[]{1, 0, 3, 0}, session.run(List.of(HostValue.doubles(Shape.of(4), 1, -2, 3, -4)))
                        .getFirst().toDoubleArray());
            }
        }
    }

    @Test
    void coreTrainingWithoutInferenceRemainsUsableButRejectsEveryArtifactExport() {
        Tensor p = Tensor.input(SCALAR);
        Tensor x = Tensor.input(SCALAR);
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, SCALAR)));
        var initial = StateSnapshot.of(schema, Map.of("p", encode(DataType.FLOAT64, 2)));
        var step = TrainingStep.capture(new TrainingRequest(p.mul(x), List.of(x), schema, Map.of("p", p), List.of("p")), new Sgd(.125));
        try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).training(step).initialState(initial).compile()) {
            assertEquals(new Sgd(.125), session.optimizer());
            assertEquals(4, session.run(List.of(host(SCALAR, 2))).toDoubleArray()[0]);
            StateSnapshot current = session.snapshot();
            assertThrows(IllegalStateException.class, session::artifact);
            assertThrows(IllegalStateException.class, session::inferenceArtifact);
            assertThrows(IllegalStateException.class, () -> session.save(directory.resolve("missing.synmodel")));
            assertThrows(IllegalStateException.class, () -> session.saveInference(directory.resolve("missing-infer.synmodel")));
            assertSnapshot(current, session.snapshot());
            var graph = StateCapture.capture(CaptureRequest.forward(List.of(p.mul(x))).withInputs(List.of(x, p)),
                    schema, Map.of("p", p), Map.of());
            try (var exportable = Execution.on(runtime).training(step).initialState(initial).inference(graph).compile();
                 var loaded = Execution.on(runtime).load(exportable.artifact()).compileTraining()) {
                assertEquals(4, loaded.run(List.of(host(SCALAR, 2))).toDoubleArray()[0]);
            }
        }
    }

    @Test
    void inferenceInitializesOnlyAtCompileAndPreservesMultipleInputsAndInputPublications() throws Exception {
        Tensor weight = Tensor.input(SCALAR);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, SCALAR)));
        Model model = Model.define(PrecisionPolicy.FLOAT64, List.of(SCALAR, SCALAR), schema, Map.of("weight", weight),
                (inputs, state, mode) -> {
                    Tensor output = inputs.get(0).mul(state.get("weight")).add(inputs.get(1));
                    return ForwardResult.of(List.of(output, output.neg(), inputs.getFirst()));
                });
        Path path = directory.resolve("multiple.synmodel");
        try (var runtime = XlaBackend.open()) {
            var builder = Execution.on(runtime).inference(model);
            assertThrows(IllegalStateException.class, builder::compile);
            var initial = StateSnapshot.of(schema, Map.of("weight", encode(DataType.FLOAT64, 2)));
            var wrong = StateSnapshot.of(new StateSchema(List.of()), Map.of());
            assertThrows(IllegalArgumentException.class, () -> builder.initialState(wrong).compile());
            try (var session = builder.initialState(initial).compile()) {
                assertEquals(List.of(SCALAR, SCALAR), session.inputDescriptors());
                var outputs = session.run(List.of(host(SCALAR, 3), host(SCALAR, 1)));
                assertEquals(3, outputs.size());
                assertEquals(7, outputs.get(0).toDoubleArray()[0]);
                assertEquals(-7, outputs.get(1).toDoubleArray()[0]);
                assertEquals(3, outputs.get(2).toDoubleArray()[0]);
                session.save(path);
            }
            try (var loaded = Execution.on(runtime).load(path).compileInference()) {
                var outputs = loaded.run(List.of(host(SCALAR, 3), host(SCALAR, 1)));
                assertEquals(3, outputs.size());
                assertEquals(7, outputs.get(0).toDoubleArray()[0]);
                assertEquals(-7, outputs.get(1).toDoubleArray()[0]);
                assertEquals(3, outputs.get(2).toDoubleArray()[0]);
            }
            Model automatic = Model.builder().input(DataType.FLOAT64, 1, 1).precision(PrecisionPolicy.FLOAT64)
                    .linear(1, false).build();
            try (var session = Execution.on(runtime).inference(automatic).compile()) {
                assertSnapshot(automatic.initialState(), session.snapshot());
            }
        }
    }

    @Test
    void advancedInferenceCanRequireAnOptimizerSlotAndProjectsExactlyThatSchema() {
        Tensor p = Tensor.input(SCALAR);
        Tensor x = Tensor.input(SCALAR);
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, SCALAR)));
        var initial = StateSnapshot.of(schema, Map.of("p", encode(DataType.FLOAT64, 2)));
        var step = TrainingStep.capture(new TrainingRequest(p.mul(x), List.of(x), schema, Map.of("p", p), List.of("p")), new Sgd(.125));
        var counterEntry = step.schema().entry("optimizer/sgd/step");
        var counterSchema = new StateSchema(List.of(counterEntry));
        Tensor counter = Tensor.input(counterEntry.descriptor());
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(counter)).withInputs(List.of(counter)),
                counterSchema, Map.of(counterEntry.name(), counter), Map.of());
        try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).training(step).initialState(initial)
                .inference(inference).compile()) {
            session.run(List.of(host(SCALAR, 2)));
            ModelArtifact artifact = session.artifact();
            assertEquals(counterSchema, session.inferenceArtifact().state().schema());
            try (var loaded = Execution.on(runtime).load(artifact).compileInference();
                 var training = Execution.on(runtime).load(artifact).compileTraining()) {
                assertEquals(counterSchema, loaded.schema());
                assertTrue(loaded.inputDescriptors().isEmpty());
                assertArrayEquals(longs(1), loaded.run(List.of()).getFirst().toByteArray());
                training.run(List.of(host(SCALAR, 2)));
                try (var result = training.infer(List.of())) {
                    assertArrayEquals(longs(2), result.outputs().getFirst().toHost());
                }
                assertArrayEquals(longs(1), loaded.run(List.of()).getFirst().toByteArray());
            }
        }
    }

    private static TrainingBuilder regression(Execution execution, Model model, Optimizer optimizer) {
        return execution.training(model).objective(model.outputDescriptor(), (prediction, target) -> {
            Tensor error = prediction.sub(target);
            return error.mul(error).sum();
        }).optimizer(optimizer);
    }

    private static Model selectedModel() {
        Tensor weight = Tensor.input(SCALAR);
        Tensor fixed = Tensor.input(SCALAR);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, SCALAR),
                new StateEntry("fixed", StateRole.PARAMETER, SCALAR)));
        return Model.define(PrecisionPolicy.FLOAT64, List.of(SCALAR), schema, Map.of("weight", weight, "fixed", fixed),
                StateSnapshot.of(schema, Map.of("weight", encode(DataType.FLOAT64, 2), "fixed", encode(DataType.FLOAT64, 1))),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().mul(state.get("weight")).add(state.get("fixed"))));
    }

    private static HostValue host(TensorDescriptor descriptor, double... values) { return HostValue.copyOf(descriptor, encode(descriptor.dataType(), values)); }
    private static byte[] encode(DataType type, double... values) {
        int width = switch (type) { case FLOAT64 -> 8; case FLOAT32 -> 4; case FLOAT16, BFLOAT16 -> 2; default -> throw new IllegalArgumentException(); };
        var bytes = ByteBuffer.allocate(width * values.length).order(ByteOrder.nativeOrder());
        for (double value : values) {
            switch (type) {
                case FLOAT64 -> bytes.putDouble(value);
                case FLOAT32 -> bytes.putFloat((float) value);
                case FLOAT16 -> bytes.putShort(Float16Bits.fromDouble(value));
                case BFLOAT16 -> bytes.putShort(BFloat16Bits.fromFloat((float) value));
                default -> throw new IllegalArgumentException();
            }
        }
        return bytes.array();
    }
    private static double read(byte[] bytes, DataType type) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        return switch (type) {
            case FLOAT64 -> buffer.getDouble();
            case FLOAT32 -> buffer.getFloat();
            case FLOAT16 -> Float.float16ToFloat(buffer.getShort());
            case BFLOAT16 -> BFloat16Bits.toFloat(buffer.getShort());
            default -> throw new IllegalArgumentException();
        };
    }
    private static byte[] indices(DataType type, long... values) {
        var bytes = ByteBuffer.allocate(values.length * (type == DataType.INT32 ? 4 : 8)).order(ByteOrder.nativeOrder());
        for (long value : values) { if (type == DataType.INT32) bytes.putInt(Math.toIntExact(value)); else bytes.putLong(value); }
        return bytes.array();
    }
    private static byte[] longs(long... values) { return indices(DataType.INT64, values); }
    private static long count(List<TraceEvent> events, TracePhase phase) { return events.stream().filter(event -> event.phase() == phase).count(); }
    private static byte[] bytes(StateSnapshot snapshot, String name) { return snapshot.data(name).toArray(JAVA_BYTE); }
    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertArrayEquals(bytes(expected, entry.name()), bytes(actual, entry.name()), entry.name());
    }
}
