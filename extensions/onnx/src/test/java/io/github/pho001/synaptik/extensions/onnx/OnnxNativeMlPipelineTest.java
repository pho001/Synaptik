package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.StringTensorValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.ml.FittedModels;
import io.github.pho001.synaptik.ml.FittedModels.LinearDecision;
import io.github.pho001.synaptik.ml.FittedModels.ScoreTransform;
import io.github.pho001.synaptik.ml.FittedSvm;
import io.github.pho001.synaptik.ml.FittedTrees;
import io.github.pho001.synaptik.ml.FittedValues;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxNativeMlPipelineTest {
    @Test void writesNativeScalerClassifierAsStandardOnnx(@TempDir Path directory) throws Exception {
        var shape = Shape.of(3, 2);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var scaled = FittedModels.scale(input, List.of(1f, -1f), List.of(2f, .5f));
        long first = Long.MIN_VALUE + 3, second = (1L << 54) + 3;
        var prediction = FittedModels.linearClassifier(scaled, List.of(1f, -1f), List.of(), List.of(first, second),
                LinearDecision.BINARY_SIGNED_MARGIN, ScoreTransform.NONE);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(prediction.outputs()).withInputs(List.of(input)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("features"), List.of("label", "scores"));
        var nativeFile = directory.resolve("fitted.synmodel");
        Artifacts.save(nativeFile, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var artifact = Artifacts.loadCurrent(nativeFile);
        var exported = directory.resolve("fitted.onnx");
        Onnx.write(exported, artifact);
        var proto = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph();
        assertTrue(proto.getNodeList().stream().allMatch(node -> node.getDomain().isEmpty()));
        assertEquals(2, proto.getOutputCount());
        var label = proto.getOutput(0).getType().getTensorType();
        var scores = proto.getOutput(1).getType().getTensorType();
        assertEquals(OnnxTensor.INT64.number, label.getElemType());
        assertEquals(OnnxTensor.FLOAT32.number, scores.getElemType());
        assertEquals(1, label.getShape().getDimCount());
        assertEquals(2, scores.getShape().getDimCount());
        var roundTrip = Onnx.read(exported);
        var data = HostValue.floats(shape, 2, 1, 0, -1, 1, -1);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(artifact, roundTrip)) try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var result = session.run(List.of(data));
                    assertEquals(Shape.of(3), result.get(0).descriptor().shape());
                    assertEquals(Shape.of(3, 2), result.get(1).descriptor().shape());
                    assertArrayEquals(new long[]{second, first, first}, result.get(0).toLongArray());
                    assertArrayEquals(new float[]{-1, 1, 2, -2, 0, 0}, result.get(1).toFloatArray(), 0);
                }
            }
        }
        OnnxConformance.checkNativeExport(exported, "scaler-linear-classifier");
    }

    @Test void importsAndExportsBothBinaryClassifierLayoutsFromOneSymbolicFeaturePort(@TempDir Path directory) throws Exception {
        var batch = new DynamicDimension("examples");
        var input = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(batch, new DynamicDimension("features")));
        var weights = List.of(1f, 0f, 1f, .5f);
        var classes = List.of(Long.MIN_VALUE + 3, (1L << 54) + 3);
        var prediction = FittedModels.linearClassifier(input, weights, List.of(), classes,
                LinearDecision.BINARY_BY_WIDTH, ScoreTransform.NONE);
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(prediction.outputs()).withInputs(List.of(input)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("features"), List.of("label", "scores"));
        var nativeFile = directory.resolve("symbolic-fitted.synmodel");
        Artifacts.save(nativeFile, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var artifact = Artifacts.loadCurrent(nativeFile);
        var source = directory.resolve("wire-fitted.onnx");
        var graph = GraphProto.newBuilder().setName("dynamic_linear_classifier")
                .addInput(OnnxExport.valueInfo("features", input.descriptor()))
                .addNode(NodeProto.newBuilder().setDomain("ai.onnx.ml").setOpType("LinearClassifier")
                        .addInput("features").addOutput("label").addOutput("scores")
                        .addAttribute(AttributeProto.newBuilder().setName("classlabels_ints").setType(AttributeType.INTS).addAllInts(classes))
                        .addAttribute(AttributeProto.newBuilder().setName("coefficients").setType(AttributeType.FLOATS).addAllFloats(weights)))
                .addOutput(OnnxExport.valueInfo("label", OnnxTensor.INT64.descriptor(Shape.ofDimensions(batch))))
                .addOutput(OnnxExport.valueInfo("scores", OnnxTensor.FLOAT32.descriptor(Shape.ofDimensions(batch, new StaticDimension(2)))));
        Files.write(source, ModelProto.newBuilder().setIrVersion(9).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(19))
                .addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(1)).build().toByteArray());
        var transported = Onnx.read(source);
        var exported = directory.resolve("symbolic-fitted.onnx");
        Onnx.write(exported, artifact);
        var reimported = Onnx.read(exported);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(artifact, transported, reimported))
                try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    var full = session.run(List.of(HostValue.doubles(Shape.of(1, 2), 16777216, 1)));
                    assertArrayEquals(new long[]{classes.getLast()}, full.getFirst().toLongArray(), provider);
                    assertArrayEquals(new float[]{16777216, 16777216}, full.getLast().toFloatArray(), provider);
                    var compact = session.run(List.of(HostValue.doubles(Shape.of(2, 4), 1, 7, 2, 6, -4, 7, 1, 0)));
                    assertArrayEquals(new long[]{classes.getLast(), classes.getFirst()}, compact.getFirst().toLongArray(), provider);
                    assertArrayEquals(new float[]{-6, 6, 3, -3}, compact.getLast().toFloatArray(), provider);
                    var empty = session.run(List.of(HostValue.doubles(Shape.of(0, 2))));
                    assertEquals(Shape.of(0, 2), empty.getLast().descriptor().shape(), provider);
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(HostValue.doubles(Shape.of(0, 3)))), provider);
                }
        }
        OnnxConformance.checkNativeExport(exported, "native-dynamic-linear-classifier");
    }

    @Test void exportsReboundNativeLabelsWithWideKeysAndUnicodeFallbacks(@TempDir Path directory) throws Exception {
        var words = new Port("words", new ValueType.Text(Shape.ofDimensions(new DynamicDimension("rows"), new StaticDimension(2))));
        long wide = (1L << 56) + 3;
        String key = "猫\0", fallback = "e\u0301\0";
        var table = FittedValues.categoryCodes("old_words", "old_codes", Shape.of(1), List.of(key), List.of(wide), -3);
        var codes = FittedValues.rebindLabels(table, words, "codes");
        var decode = FittedValues.encodeLabels("old_codes", "old_labels", table.outputs().getFirst().type(),
                new FittedValues.NumericLabels(FittedValues.LabelNumber.INT64, List.of(wide)),
                new FittedValues.TextLabels(List.of(key)), new FittedValues.TextLabels(List.of(fallback)),
                FittedModels.FloatingKeyEquality.STORED_BITS);
        var labels = FittedValues.rebindLabels(decode, codes.outputs().getFirst(), "labels");
        var schema = new StateSchema(List.of());
        var root = StructuredOps.region(List.of(words), List.of(), List.of(codes, labels),
                List.of(codes.outputs().getFirst(), labels.outputs().getFirst()));
        var nativeFile = directory.resolve("fitted-labels.synmodel");
        Artifacts.save(nativeFile, new ModelArtifact(ModelProgram.structured(new StructuredGraph(root, schema)),
                StateSnapshot.of(schema, Map.of())));
        var restored = Artifacts.loadCurrent(nativeFile);
        var exported = directory.resolve("fitted-labels.onnx");
        Onnx.write(exported, restored);
        var reimported = Onnx.read(exported);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : List.of(restored, reimported))
                try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                    var actual = session.runValues(List.of(StringTensorValue.of(Shape.of(2, 2), List.of(key, "", "unknown", key))));
                    assertArrayEquals(new long[]{wide, -3, -3, wide}, ((HostValue) actual.getFirst()).toLongArray(), provider);
                    assertEquals(List.of(key, fallback, fallback, key), ((StringTensorValue) actual.getLast()).strings(), provider);
                    var empty = session.runValues(List.of(StringTensorValue.of(Shape.of(0, 2), List.of())));
                    assertEquals(Shape.of(0, 2), ((HostValue) empty.getFirst()).descriptor().shape(), provider);
                    assertEquals(Shape.of(0, 2), ((StringTensorValue) empty.getLast()).shape(), provider);
                }
        }
        OnnxConformance.checkNativeExport(exported, "native-rebound-fitted-labels");
    }

    @Test void writesNativeSupportVectorClassifierWithItsSeparateVoteAndScoreRules(@TempDir Path directory) throws Exception {
        var shape = Shape.of(3, 2);
        var input = Tensor.input(DataType.FLOAT32, shape);
        long first = (1L << 54) + 1, second = 99;
        var parameters = new FittedSvm.Parameters(List.of(1f, -1f), List.of(0f), List.of(1f, 0f, -1f, 0f),
                new FittedSvm.Kernel(FittedSvm.KernelType.LINEAR, 0, 0, 0), ScoreTransform.NONE);
        var prediction = FittedSvm.classify(input, parameters, List.of(1L, 1L), List.of(first, second), List.of(), List.of());
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(prediction.outputs()).withInputs(List.of(input)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of())
                .withPortNames(List.of("features"), List.of("label", "scores"));
        var nativeFile = directory.resolve("support-vectors.synmodel");
        Artifacts.save(nativeFile, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var artifact = Artifacts.loadCurrent(nativeFile);
        var exported = directory.resolve("support-vectors.onnx");
        Onnx.write(exported, artifact);
        var reimported = Onnx.read(exported);
        var inputs = List.of(HostValue.floats(shape, 0, 1, -2, 1, 1, 1));
        for (var provider : List.of("xla", "iree"))
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(artifact, reimported)) try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var result = session.run(inputs);
                    assertArrayEquals(new long[]{second, second, first}, result.getFirst().toLongArray(), provider);
                    assertArrayEquals(new float[]{0, 0, 4, -4, -2, 2}, result.getLast().toFloatArray(), 0, provider);
                }
            }
        OnnxConformance.checkNativeExport(exported, "native-svm");
    }

    @Test void writesNativeMemberTreesWithSymbolicRowsAndExactMissingRouting(@TempDir Path directory) throws Exception {
        var input = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(new DynamicDimension("rows"), new StaticDimension(1)));
        var members = List.of(-0.0, 2.0);
        var prediction = FittedTrees.predict(input, 2, new int[]{0, 1}, List.of(
                new FittedTrees.Branch(~0, ~1, 0, FittedTrees.Comparison.MEMBER, 0, true, members),
                new FittedTrees.Branch(~2, ~3, 0, FittedTrees.Comparison.MEMBER, 0, false, members)),
                List.of(new FittedTrees.Leaf(0, 4), new FittedTrees.Leaf(1, -3),
                        new FittedTrees.Leaf(1, 8), new FittedTrees.Leaf(0, -2)),
                FittedTrees.Aggregate.SUM, ScoreTransform.NONE);
        String fixture = "native-tree-member-routing";
        var models = coldStandardModels(directory, fixture, input, prediction);
        var data = HostValue.doubles(Shape.of(6, 1), 2, 0.0, Math.nextUp(2.0), Double.NaN, Double.POSITIVE_INFINITY, -3);
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : models) try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                var scores = session.run(List.of(data)).getFirst();
                assertEquals(DataType.FLOAT64, scores.descriptor().dataType(), provider);
                assertEquals(Shape.of(6, 2), scores.descriptor().shape(), provider);
                // NaN goes to target 0 in both trees (4 - 2); a nearby nonmember goes to both false leaves.
                assertArrayEquals(new double[]{4, 8, 4, 8, -2, -3, 2, 0, -2, -3, -2, -3},
                        scores.toDoubleArray(), 0, provider);
                var one = session.run(List.of(HostValue.doubles(Shape.of(1, 1), -0.0))).getFirst();
                assertEquals(Shape.of(1, 2), one.descriptor().shape(), provider);
                assertArrayEquals(new double[]{4, 8}, one.toDoubleArray(), 0, provider);
                var empty = session.run(List.of(HostValue.doubles(Shape.of(0, 1)))).getFirst();
                assertEquals(Shape.of(0, 2), empty.descriptor().shape(), provider);
                assertArrayEquals(new double[0], empty.toDoubleArray(), 0, provider);
            }
        }
        OnnxConformance.checkNativeExport(directory.resolve(fixture + ".onnx"), fixture);
    }

    @Test void writesNativeRbfSupportVectorRegression(@TempDir Path directory) throws Exception {
        var shape = Shape.of(4, 2);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var parameters = new FittedSvm.Parameters(List.of(1.5f, -.75f), List.of(.25f), List.of(1f, 0f, -1f, 2f),
                new FittedSvm.Kernel(FittedSvm.KernelType.RBF, .5f, 0, 0), ScoreTransform.NONE);
        var prediction = FittedSvm.regress(input, parameters, 2, FittedSvm.Regression.MARGIN);
        String fixture = "native-svm-rbf-regression";
        var models = coldStandardModels(directory, fixture, input, prediction);
        var data = HostValue.floats(shape, 1, 0, -1, 2, 0, 1, 2, 0);
        // Squared distances to the two supports: (0, 8), (8, 0), (2, 2), (1, 13).
        var expected = new float[]{
                (float) (1.75 - .75 * Math.exp(-4)),
                (float) (1.5 * Math.exp(-4) - .5),
                (float) (.25 + .75 * Math.exp(-1)),
                (float) (.25 + 1.5 * Math.exp(-.5) - .75 * Math.exp(-6.5)),
        };
        for (var provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            for (var model : models) try (var session = Execution.on(runtime).load(model).compileInference()) {
                var scores = session.run(List.of(data)).getFirst();
                assertEquals(DataType.FLOAT32, scores.descriptor().dataType(), provider);
                assertEquals(Shape.of(4, 1), scores.descriptor().shape(), provider);
                assertArrayEquals(expected, scores.toFloatArray(), 1e-6f, provider);
            }
        }
        OnnxConformance.checkNativeExport(directory.resolve(fixture + ".onnx"), fixture);
    }

    private static List<ModelArtifact> coldStandardModels(Path directory, String fixture, Tensor input, Tensor prediction)
            throws IOException {
        var schema = new StateSchema(List.of());
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(prediction)).withInputs(List.of(input)), schema, Map.of(), Map.of());
        var program = new ModelProgram(capture, Optional.empty(), Map.of()).withPortNames(List.of("features"), List.of("scores"));
        var nativeFile = directory.resolve(fixture + ".synmodel");
        Artifacts.save(nativeFile, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var restored = Artifacts.loadCurrent(nativeFile);
        var exported = directory.resolve(fixture + ".onnx");
        Onnx.write(exported, restored);
        var graph = ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph();
        assertTrue(graph.getNodeList().stream().allMatch(node -> node.getDomain().isEmpty()));
        assertEquals(List.of("features"), graph.getInputList().stream().map(port -> port.getName()).toList());
        assertEquals(List.of("scores"), graph.getOutputList().stream().map(port -> port.getName()).toList());
        return List.of(restored, Onnx.read(exported));
    }
}
