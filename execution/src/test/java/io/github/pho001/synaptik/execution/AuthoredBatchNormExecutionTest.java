package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AuthoredBatchNormExecutionTest {
    private static final Shape BATCH = Shape.of(2, 2);
    private static final Shape CHANNELS = Shape.of(2);
    private static final String SCALE = "norm/scale";
    private static final String BIAS = "norm/bias";
    private static final String MEAN = "norm/runningMean";
    private static final String VARIANCE = "norm/runningVariance";
    private static final float RATE = .125f;
    private static final float TOLERANCE = 2e-5f;

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void revisesSavedBatchNormAndContinuesWithLearnedAffineAndRunningStatistics(String backend, @TempDir Path temp)
            throws IOException {
        var probe = observations(0, -2, 8, 8);
        var target = HostValue.floats(BATCH, 1, 0, 1, 1);
        var model = Model.builder().inputExact(probe.descriptor()).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .named("norm").batchNorm(-1, .25, 8).build();
        var start = new BatchNormState(new float[]{2, -1}, new float[]{.5f, -.5f},
                new float[]{4, -2}, new float[]{1, 10});
        var initial = model.initialState(Map.of(SCALE, channelBytes(start.scale()), BIAS, channelBytes(start.bias()),
                MEAN, channelBytes(start.mean()), VARIANCE, channelBytes(start.variance())));
        var original = saveAndReopen(temp.resolve("batch-norm.synmodel"), ModelPreparation.inference(model, initial));
        var priorSource = original.program().source().orElseThrow();
        var use = priorSource.structure().children().getFirst();
        assertEquals("BatchNorm", use.layer().kind());
        var id = use.useId().orElseThrow();
        var roles = Set.of(new ModelStructure.StateUse("scale", SCALE), new ModelStructure.StateUse("bias", BIAS),
                new ModelStructure.StateUse("runningMean", MEAN), new ModelStructure.StateUse("runningVariance", VARIANCE));
        assertEquals(roles, Set.copyOf(use.stateUses()));

        var built = ModelRevision.open(original).withBatchNormMomentum(id, .5).withNormalizationEpsilon(id, 15).build(true);
        assertEquals(initial.schema().entries(), built.retained());
        assertTrue(built.initialized().isEmpty());
        var edited = saveAndReopen(temp.resolve("revised-batch-norm.synmodel"), built.artifact());
        var editedSource = edited.program().source().orElseThrow();
        var editedUse = editedSource.structure().children().getFirst();
        assertEquals(id, editedUse.useId().orElseThrow());
        assertEquals(roles, Set.copyOf(editedUse.stateUses()));
        assertEquals(priorSource.stateSlots(), editedSource.stateSlots());
        assertSnapshot(initial, original.state());
        assertSnapshot(initial, edited.state());
        var cold = ModelRevision.open(edited).build(false).artifact().state();
        assertChannelValues(new float[]{1, 1}, cold, SCALE);
        assertChannelValues(new float[]{0, 0}, cold, BIAS);
        assertChannelValues(new float[]{0, 0}, cold, MEAN);
        assertChannelValues(new float[]{1, 1}, cold, VARIANCE);

        var trainable = ModelRevision.open(edited).build(true).prepareTraining(0, target.descriptor(), (prediction, truth) -> {
            var error = prediction.sub(truth);
            return error.mul(error);
        }, new Sgd(RATE));
        var firstBatch = observations(1, -5, 3, 9);
        var secondBatch = observations(0, 1, 14, 3);
        var secondNormalized = new float[]{-.875f, -.25f, .875f, .25f};
        var secondMean = new float[]{5, 1};
        var secondVariance = new float[]{49.75f, 28};
        var checkpointPath = temp.resolve("trained-batch-norm.synmodel");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var probeBuffer = runtime.upload(probe.descriptor(), probe.data())) {
            var execution = Execution.on(runtime);
            assertInference(execution, original, probe, start.probePrediction(8));
            assertInference(execution, edited, probe, start.probePrediction(15));
            StateSnapshot checkpoint;
            StateSnapshot uninterrupted;
            BatchNormState first;
            try (var training = execution.load(trainable).compileTraining()) {
                assertSnapshot(initial, training.modelSnapshot());
                // The two channel variances are 1 and 49 in the denominator, but 2 and 98 in the running update.
                first = assertStep(training, firstBatch, target, start, new float[]{-.25f, -.875f, .25f, .875f},
                        new float[]{3, 0}, new float[]{1.5f, 54});
                assertInference(training, probeBuffer, first.probePrediction(15));
                checkpoint = training.snapshot();
                training.save(checkpointPath);
                assertStep(training, secondBatch, target, first, secondNormalized, secondMean, secondVariance);
                uninterrupted = training.snapshot();
            }
            try (var resumed = execution.load(checkpointPath).compileTraining()) {
                assertSnapshot(checkpoint, resumed.snapshot());
                var second = assertStep(resumed, secondBatch, target, first, secondNormalized, secondMean, secondVariance);
                assertInference(resumed, probeBuffer, second.probePrediction(15));
                assertSnapshot(uninterrupted, resumed.snapshot());
            }
        }
    }

    @Test
    void revisesPublishedBatchNormInBothModesEvenWithUnusedEarlierProducers(@TempDir Path temp) throws IOException {
        var batch = observations(2, -2, 6, 6);
        var model = Model.builder().inputExact(batch.descriptor()).precision(PrecisionPolicy.FLOAT32)
                .named("norm").batchNorm(1, .25, 1).build();
        var original = model.source().orElseThrow();
        var use = original.structure().children().getFirst();
        var call = original.graph().nodes().stream()
                .filter(node -> node.outputs().contains(use.anchor().orElseThrow().result())).findFirst().orElseThrow();
        var modes = (GraphOperation.If) call.operation();
        var decoys = new GraphOperation.If(prependUnusedBatchNorm(modes.whenTrue()), prependUnusedBatchNorm(modes.whenFalse()));
        var graph = GraphEdit.replace(original.graph(), call.id(), decoys, call.inputs()).graph();
        var stateful = original.computation();
        var decorated = new Model.Source(new StatefulGraph(new CapturedGraph(graph, stateful.graph().forwardOutputs(), List.of()),
                stateful.schema(), stateful.bindings(), stateful.forwardOutputCount()), original.structure(), original.precision(),
                original.inputs(), original.outputNames(), original.modeInputIndex(), original.stateSlots());
        var initial = model.initialState();
        var artifact = saveAndReopen(temp.resolve("batch-norm-with-unused-producers.synmodel"),
                ModelPreparation.inference(Model.fromSource(decorated, initial), initial));
        var id = use.useId().orElseThrow();
        var edited = ModelRevision.open(artifact).withNormalizationEpsilon(id, 3).withBatchNormMomentum(id, .5).build(true);
        var trainable = edited.prepareTraining(0, batch.descriptor(), (prediction, truth) -> {
            var error = prediction.sub(truth);
            return error.mul(error);
        }, new Sgd(RATE));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            assertInference(execution, edited.artifact(), batch, new float[]{1, -1, 3, 3});
            try (var training = execution.load(trainable).compileTraining()) {
                training.run(List.of(batch, observations(0, 0, 0, 0)));
                assertChannelValues(new float[]{2, 1}, training.modelSnapshot(), MEAN);
                assertChannelValues(new float[]{4.5f, 16.5f}, training.modelSnapshot(), VARIANCE);
            }
        }
    }

    private static GraphRegion prependUnusedBatchNorm(GraphRegion region) {
        var graph = region.graph();
        var values = new ArrayList<>(graph.values());
        var nodes = new ArrayList<GraphNode>(graph.nodes().size() + 1);
        for (var node : graph.nodes()) {
            if (node.operation() instanceof GraphOperation.Primitive primitive
                    && (primitive.operation() instanceof NeuralOperation.BatchNormTraining
                        || primitive.operation() instanceof NeuralOperation.BatchNormInference)) {
                var unused = new ArrayList<ValueId>(node.outputs().size());
                for (var output : node.outputs()) {
                    var duplicate = new ValueId(values.size());
                    values.add(new GraphValue(duplicate, graph.value(output).descriptor()));
                    unused.add(duplicate);
                }
                nodes.add(new GraphNode(new NodeId(nodes.size()), node.operation(), node.inputs(), unused));
            }
            nodes.add(new GraphNode(new NodeId(nodes.size()), node.operation(), node.inputs(), node.outputs()));
        }
        return new GraphRegion(new Graph(values, nodes, graph.inputs(), graph.outputs()), region.results(), region.residuals());
    }

    private static BatchNormState assertStep(TrainingSession session, HostValue batch, HostValue target,
                                             BatchNormState before, float[] normalized, float[] mean, float[] variance) {
        float[] truth = target.toFloatArray();
        float[] scale = before.scale().clone(), bias = before.bias().clone();
        float loss = 0;
        for (int i = 0; i < truth.length; i++) {
            int c = i % scale.length;
            float error = before.scale()[c] * normalized[i] + before.bias()[c] - truth[i];
            loss += error * error;
            float gradient = 2 * error / truth.length;
            scale[c] -= RATE * gradient * normalized[i];
            bias[c] -= RATE * gradient;
        }
        assertEquals(loss / truth.length, session.run(List.of(batch, target)).toFloatArray()[0], TOLERANCE);
        var state = session.modelSnapshot();
        assertChannelValues(scale, state, SCALE);
        assertChannelValues(bias, state, BIAS);
        assertChannelValues(mean, state, MEAN);
        assertChannelValues(variance, state, VARIANCE);
        return new BatchNormState(scale, bias, mean, variance);
    }

    private record BatchNormState(float[] scale, float[] bias, float[] mean, float[] variance) {
        float[] probePrediction(float epsilon) {
            float[] values = {0, -2, 8, 8};
            for (int i = 0; i < values.length; i++) {
                int c = i % scale.length;
                values[i] = (float) ((values[i] - mean[c]) / Math.sqrt(variance[c] + epsilon) * scale[c] + bias[c]);
            }
            return values;
        }
    }

    private static void assertInference(Execution execution, ModelArtifact artifact, HostValue probe, float[] expected) {
        try (var session = execution.load(artifact).compileInference()) {
            var result = session.run(List.of(probe)).getFirst();
            assertEquals(new TensorDescriptor(DataType.FLOAT32, BATCH), result.descriptor());
            assertArrayEquals(expected, result.toFloatArray(), TOLERANCE);
            assertSnapshot(artifact.state(), session.snapshot());
        }
    }

    private static void assertInference(TrainingSession session, DeviceBuffer probe, float[] expected) {
        var before = session.snapshot();
        try (var result = session.infer(List.of(probe))) {
            var prediction = result.outputs().getFirst();
            assertArrayEquals(expected, HostValue.copyOf(prediction.descriptor(), prediction.toHost()).toFloatArray(), TOLERANCE);
        }
        assertSnapshot(before, session.snapshot());
    }

    private static HostValue observations(float... values) {
        return HostValue.fromNestedArray(DataType.BFLOAT16, values).reshape(BATCH);
    }

    private static byte[] channelBytes(float[] values) { return HostValue.floats(CHANNELS, values).toByteArray(); }

    private static void assertChannelValues(float[] expected, StateSnapshot state, String name) {
        assertArrayEquals(expected, state.data(name).toArray(JAVA_FLOAT_UNALIGNED), TOLERANCE, name);
    }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            String name = entry.name();
            assertEquals(-1L, expected.data(name).mismatch(actual.data(name)), name);
        }
    }

    private static ModelArtifact saveAndReopen(Path path, ModelArtifact artifact) throws IOException {
        Artifacts.save(path, artifact);
        return Artifacts.load(path);
    }
}
