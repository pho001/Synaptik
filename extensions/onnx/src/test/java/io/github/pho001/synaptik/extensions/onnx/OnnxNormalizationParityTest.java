package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.ops.AxisNormalizationOps;
import io.github.pho001.synaptik.tensor.ops.ChannelNormalizationOps;
import io.github.pho001.synaptik.tensor.ops.NormalizationOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class OnnxNormalizationParityTest {
    @TempDir Path directory;

    @Test void nativeGroupNormRoundTripsCenteredVarianceButOnnxGroupNormalizationKeepsRawMoments() throws Exception {
        var shape = Shape.of(1, 2, 1);
        var channels = Shape.of(2);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var scale = Tensor.input(DataType.FLOAT32, channels);
        var bias = Tensor.input(DataType.FLOAT32, channels);
        var inputs = List.of(x, scale, bias);
        var groups = AttributeProto.newBuilder().setName("num_groups").setType(AttributeProto.AttributeType.INT).setI(1).build();
        var epsilon = AttributeProto.newBuilder().setName("epsilon").setType(AttributeProto.AttributeType.FLOAT).setF(1).build();
        var plan = OnnxChannelNormalization.decode("GroupNormalization", List.of("y"),
                Map.of("num_groups", groups, "epsilon", epsilon), 21);
        var imported = plan.lower(inputs, null).getFirst();
        var nativeGroupNorm = ChannelNormalizationOps.groupNorm(x, scale, bias, 1, 1, DataType.FLOAT32);
        float normalized = (float) (1 / Math.sqrt(2));
        check(inputs, List.of(nativeGroupNorm, imported),
                List.of(HostValue.floats(shape, 9999, 10001), HostValue.floats(channels, 1, 1), HostValue.floats(channels, 0, 0)),
                List.of(HostValue.floats(shape, -normalized, normalized), HostValue.floats(shape, -1, 1)));
    }

    @Test void nativeSuffixNormalizationRetainsDoublePrecisionAndPromotesAffineTypes() throws Exception {
        var shape = Shape.of(1, 2);
        var vector = Shape.of(2);
        var x = Tensor.input(DataType.FLOAT64, shape);
        var s = Tensor.input(DataType.FLOAT32, vector);
        var b = Tensor.input(DataType.FLOAT64, vector);
        var layer = x.layerNorm(vector, s, b, ScalarValue.float64(3));
        var rms = x.rmsNorm(vector, s, ScalarValue.float64(4));
        check(List.of(x, s, b), List.of(layer, rms),
                List.of(HostValue.doubles(shape, 1, 3), HostValue.floats(vector, 2, 1), HostValue.doubles(vector, 1, -1)),
                List.of(HostValue.doubles(shape, 0, -.5), HostValue.doubles(shape, 2./3, 1)));
    }

    @Test void rmsRoundsToInputPrecisionBeforeApplyingWiderScale() throws Exception {
        var shape = Shape.of(1, 2);
        var x = Tensor.input(DataType.FLOAT16, shape);
        var scale = Tensor.input(DataType.FLOAT64, Shape.of(2));
        var rms = AxisNormalizationOps.rms(x, scale, -1, DataType.FLOAT64, .5f);
        double rounded = Float.float16ToFloat(Float.floatToFloat16((float) (1 / Math.sqrt(3))));
        check(List.of(x, scale), List.of(rms),
                List.of(HostValue.fromNestedArray(DataType.FLOAT16, new float[][] {{1, 2}}),
                        HostValue.doubles(Shape.of(2), 2, 3)),
                List.of(HostValue.doubles(shape, 2 * rounded, 6 * rounded)));
    }

    @Test void nativeAxisNormalizationUsesRuntimeRankWithoutWideningTheInput() throws Exception {
        var flat = Shape.of(8);
        var data = Tensor.input(DataType.FLOAT32, flat);
        var sizes = Tensor.input(DataType.INT64, Shape.ofDimensions(new DynamicDimension("rank")));
        var scale = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("scale_count")));
        var input = RuntimeShapeOps.reshape(data, sizes, true);
        var layer = AxisNormalizationOps.layer(input, scale, null, -2, DataType.FLOAT32, 3);
        var rms = AxisNormalizationOps.rms(input, scale, -2, DataType.FLOAT32, 3);
        var original = RuntimeShapeOps.shape(data);
        var mean = RuntimeShapeOps.flatten(layer.mean(), 0).squeeze(0);
        var gradient = Autograd.grad(layer.output().sum().add(rms.sum()), data);
        var outputs = List.of(RuntimeShapeOps.reshape(layer.output(), original, true, flat),
                RuntimeShapeOps.reshape(rms, original, true, flat), mean, gradient);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(List.of(data, sizes, scale)), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of()).withPortNames(
                List.of("data", "sizes", "scale"), List.of("layer", "rms", "mean", "dx"));
        Path saved = directory.resolve("axis-norm-rank.synmodel");
        Path wire = directory.resolve("axis-norm-rank.onnx");
        Artifacts.save(saved, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var cold = Artifacts.loadCurrent(saved);
        Onnx.write(wire, cold);
        var imported = Onnx.read(wire);
        var x = HostValue.floats(flat, 1, 3, 1, 3, 2, 6, 2, 6);
        var one = HostValue.floats(Shape.of(1), 2);
        var two = HostValue.floats(Shape.of(2), 2, -1);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(cold, imported)) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var matrix = session.run(List.of(x, HostValue.longs(Shape.of(2), 2, 4), one));
                assertArrayEquals(new float[]{3}, matrix.get(2).toFloatArray(), 1e-6f, backend);
                var invRms = 1 / Math.sqrt(15.5);
                assertEquals(2 * invRms - 6 * invRms * invRms * invRms, matrix.getLast().toFloatArray()[0], 1e-6, backend);
                var batches = session.run(List.of(x, HostValue.longs(Shape.of(3), 2, 2, 2), two));
                assertArrayEquals(new float[]{2, 4}, batches.get(2).toFloatArray(), 1e-6f, backend);
                assertEquals(.5625 + 2.0625 / Math.sqrt(8), batches.getLast().toFloatArray()[0], 1e-6, backend);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(x, HostValue.longs(Shape.of(1), 8), one)), backend);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(x, HostValue.longs(Shape.of(2), 8, 1), two)), backend);
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-runtime-axis-normalization");
    }

    @Test void repeatedSuffixNormalizesLargeFiniteLogitsWithoutTreatingInfinitiesAsUniform() throws Exception {
        var rows = Shape.of(4, 1, 1, 1);
        var shape = Shape.of(4, 257, 1, 1);
        var input = Tensor.input(DataType.FLOAT32, rows);
        var repeated = input.expand(shape);
        var probabilities = NormalizationOps.softmaxSuffix(repeated, 1, false);
        var logProbabilities = NormalizationOps.softmaxSuffix(repeated, 1, true);
        var p = new float[4 * 257];
        var log = new float[p.length];
        java.util.Arrays.fill(p, 0, 257, 1f / 257);
        java.util.Arrays.fill(log, 0, 257, (float) -Math.log(257));
        java.util.Arrays.fill(p, 257, p.length, Float.NaN);
        java.util.Arrays.fill(log, 257, log.length, Float.NaN);
        check(List.of(input), List.of(probabilities, logProbabilities),
                List.of(HostValue.floats(rows, 9.5e9f, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.NaN)),
                List.of(HostValue.floats(shape, p), HostValue.floats(shape, log)));
    }

    @Test void nativeBatchTrainingKeepsFiveOutputsAndUnbiasedVarianceOnNonstandardAxis() throws Exception {
        var shape = Shape.of(2, 1, 2);
        var vector = Shape.of(2);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var s = Tensor.input(DataType.FLOAT32, vector);
        var b = Tensor.input(DataType.FLOAT32, vector);
        var mean = Tensor.input(DataType.FLOAT32, vector);
        var variance = Tensor.input(DataType.FLOAT32, vector);
        var inputs = List.of(x, s, b, mean, variance);
        var training = new TensorProducer(new NeuralOperation.BatchNormTraining(2,
                ScalarValue.float32(.5f), ScalarValue.float32(3)), inputs);
        check(inputs, training.outputs(),
                List.of(HostValue.floats(shape, 1, 3, 3, 5), HostValue.floats(vector, 2, 1), HostValue.floats(vector, 0, 1),
                        HostValue.floats(vector, 10, 20), HostValue.floats(vector, 4, 8)),
                List.of(HostValue.floats(shape, -1, .5f, 1, 1.5f), HostValue.floats(vector, 6, 12),
                        HostValue.floats(vector, 3, 5), HostValue.floats(vector, 2, 4), HostValue.floats(vector, .5f, .5f)));
    }

    @Test void nativeBatchTrainingRejectsInvalidRuntimeCountsEvenWhenOnlyMeanIsUsed() throws Exception {
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(OnnxValueTypes.unknown(), new StaticDimension(2)));
        var scale = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var bias = Tensor.input(scale.descriptor());
        var mean = Tensor.input(scale.descriptor());
        var variance = Tensor.input(scale.descriptor());
        var inputs = List.of(x, scale, bias, mean, variance);
        var training = new TensorProducer(new NeuralOperation.BatchNormTraining(1,
                ScalarValue.float32(.5f), ScalarValue.float32(3)), inputs);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(training.output(3))).withInputs(inputs), schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("data", "scale", "bias", "running_mean", "running_variance"), List.of("mean"));
        var artifact = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
        var nativeFile = directory.resolve("batch-count.synmodel");
        Artifacts.save(nativeFile, artifact);
        var restored = Artifacts.loadCurrent(nativeFile);
        var exported = directory.resolve("batch-count.onnx");
        Onnx.write(exported, restored);
        var reimported = Onnx.read(exported);
        var v = HostValue.floats(Shape.of(2), 1, 1);
        for (String backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var model : List.of(restored, reimported))
                try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    assertArrayEquals(new float[]{2, 4}, session.run(List.of(
                            HostValue.floats(Shape.of(2, 2), 1, 3, 3, 5), v, v, v, v)).getFirst().toFloatArray());
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                            HostValue.floats(Shape.of(1, 2), 1, 3), v, v, v, v)));
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(
                            HostValue.floats(Shape.of(0, 2)), v, v, v, v)));
                }
        }
        OnnxConformance.checkNativeExport(exported, "native-batch-statistics-domain");
    }

    private void check(List<Tensor> inputs, List<Tensor> outputs, List<HostValue> arguments,
                       List<HostValue> expected) throws Exception {
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
        var nativePath = directory.resolve("norm.synmodel");
        Artifacts.save(nativePath, artifact);
        var nativeModel = Artifacts.load(nativePath);
        var onnxPath = directory.resolve("norm.onnx");
        Onnx.write(onnxPath, nativeModel);
        var reimport = Onnx.read(onnxPath);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(nativeModel, reimport)) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        var actual = session.run(arguments);
                        assertEquals(expected.size(), actual.size(), provider);
                        for (int i = 0; i < actual.size(); i++) {
                            String where = provider + (model == nativeModel ? " native " : " ONNX ") + "output " + i;
                            assertEquals(expected.get(i).descriptor(), actual.get(i).descriptor(), where);
                            if (expected.get(i).descriptor().dataType() == DataType.FLOAT64) {
                                assertArrayEquals(expected.get(i).toDoubleArray(), actual.get(i).toDoubleArray(), 1e-14, where);
                            } else {
                                assertArrayEquals(expected.get(i).toFloatArray(), actual.get(i).toFloatArray(), 1e-6f, where);
                            }
                        }
                    }
                }
            }
        }
    }
}
