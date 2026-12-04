package io.github.pho001.synaptik.ml;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.ml.FittedModels.LinearDecision;
import io.github.pho001.synaptik.ml.FittedModels.ScoreTransform;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class FittedPipelineTest {
    @Test void nativeScalerClassifierPublishesExactLabelsAndOrderedScores(@TempDir Path directory) throws Exception {
        var shape = Shape.of(3, 2);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var scaled = FittedModels.scale(input, List.of(1f, -1f), List.of(2f, .5f));
        long first = Long.MIN_VALUE + 3, second = (1L << 54) + 3;
        var binary = FittedModels.linearClassifier(scaled, List.of(1f, -1f), List.of(), List.of(first, second),
                LinearDecision.BINARY_SIGNED_MARGIN, ScoreTransform.NONE);
        var multiclass = FittedModels.linearClassifier(scaled, List.of(0f, 0f, -.5f, 0f, -1f, 0f), List.of(),
                List.of(first, second, 17L), LinearDecision.BEST_TRANSFORMED, ScoreTransform.SOFTMAX_ZERO);
        var unary = FittedModels.linearClassifier(scaled, List.of(1f, -1f), List.of(), List.of(second),
                LinearDecision.THRESHOLD_TRANSFORMED, ScoreTransform.LOGISTIC);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(binary.labels(), binary.scores(), multiclass.labels(),
                multiclass.scores(), unary.labels(), unary.scores())).withInputs(List.of(input)), schema, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(capture, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var file = directory.resolve("fitted.synmodel");
        Artifacts.save(file, artifact);
        var loaded = Artifacts.load(file);
        var data = HostValue.floats(shape, 2, 1, 0, -1, 1, -1);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(loaded).compileInference()) {
                var actual = session.run(List.of(data));
                verify(actual, 0, 2, new long[]{second, first, first}, new float[]{-1, 1, 2, -2, 0, 0});
                // Row one has largest raw score 0 in column 0, but SOFTMAX_ZERO selects column 1.
                // Row three transforms three zero scores to a tie and selects the first class.
                verify(actual, 2, 3, new long[]{second, 17, first},
                        new float[]{0, .7310586f, .2689414f, 0, .2689414f, .7310586f, .5f, .5f, .5f});
                verify(actual, 4, 1, new long[]{second, 0, second}, new float[]{.7310586f, .11920292f, .5f});
            }
        }
    }

    @Test void binaryLayoutFollowsTheActualFeatureWidthWithoutRoundingTheFullDecision() {
        var input = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(new DynamicDimension("examples"),
                new DynamicDimension("features")));
        long negative = Long.MIN_VALUE + 3, positive = (1L << 54) + 3;
        var model = FittedModels.linearClassifier(input, List.of(1f, 0f, 1f, .5f), List.of(), List.of(negative, positive),
                LinearDecision.BINARY_BY_WIDTH, ScoreTransform.NONE);
        var gradient = Autograd.vjp(model.scores().sum(), Tensor.scalar(ScalarValue.float32(1))).get(input);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                var run = Execution.on(runtime).function(model.labels(), model.scores(), gradient).inputs(input).compilePolymorphic()) {
            var full = run.run(List.of(HostValue.doubles(Shape.of(1, 2), 16777216, 1)));
            verify(full, 0, 2, new long[]{positive}, new float[]{16777216, 16777216});
            assertArrayEquals(new double[]{2, .5}, full.getLast().toDoubleArray());
            var compact = run.run(List.of(HostValue.doubles(Shape.of(2, 4), 1, 7, 2, 6, -4, 7, 1, 0)));
            verify(compact, 0, 2, new long[]{positive, negative}, new float[]{-6, 6, 3, -3});
            assertArrayEquals(new double[8], compact.getLast().toDoubleArray());
            verify(run.run(List.of(HostValue.doubles(Shape.of(0, 2)))), 0, 2, new long[0], new float[0]);
            assertThrows(IllegalArgumentException.class,
                    () -> run.run(List.of(HostValue.doubles(Shape.of(0, 3)))), provider);
        }
    }

    private static void verify(List<HostValue> outputs, int start, int classes, long[] labels, float[] scores) {
        var label = outputs.get(start);
        var score = outputs.get(start + 1);
        assertEquals(DataType.INT64, label.descriptor().dataType());
        assertEquals(DataType.FLOAT32, score.descriptor().dataType());
        assertEquals(Shape.of(labels.length), label.descriptor().shape());
        assertEquals(Shape.of(labels.length, classes), score.descriptor().shape());
        assertArrayEquals(labels, label.toLongArray());
        assertArrayEquals(scores, score.toFloatArray(), 1e-6f);
    }
}
