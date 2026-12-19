package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.EpochMetrics;
import io.github.pho001.synaptik.execution.run.MetricProgress;
import io.github.pho001.synaptik.execution.run.MetricTotal;
import io.github.pho001.synaptik.execution.run.MonitorState;
import io.github.pho001.synaptik.execution.run.PlateauState;
import io.github.pho001.synaptik.execution.run.ReduceLROnPlateau;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunMetrics;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.execution.run.RunStage;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import io.github.pho001.synaptik.execution.run.ValidationProgress;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.extensions.onnx.OnnxDocument;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.SliceSpec;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import java.util.OptionalLong;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

/** Uses detached graphs and real artifact frames; no native runtime or numerical evaluation. */
class ArtifactInspectionTest {
    private static final TensorDescriptor F64 = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());
    private static final TensorDescriptor I64 = new TensorDescriptor(DataType.INT64, Shape.scalar());
    private static final TensorDescriptor SEQUENCE = new TensorDescriptor(DataType.FLOAT64, Shape.of(3));
    @TempDir Path directory;

    @Test void opensDefaultAndNamedPortModelsAndTrainingSnapshots() throws Exception {
        var original = fullCheckpoint();
        var unnamed = original.model();
        var named = new ModelArtifact(unnamed.program().withPortNames(List.of(), List.of("scores")), unnamed.state());
        for (var model : List.of(unnamed, named)) {
            var path = directory.resolve("model.synmodel");
            Artifacts.save(path, model);
            var checkpoint = new RunCheckpoint(model, original.options(), original.source(), original.progress(),
                    original.metrics(), original.validationSource(), original.configuration());
            var snapshot = directory.resolve("model-run.synmodel");
            RunFiles.save(snapshot, checkpoint);
            for (var file : List.of(path, snapshot)) {
                var document = ArtifactInspection.open(file).document();
                assertEquals(model.program().portNames(), document.model().program().portNames());
                assertTrue(document.signature().contains("No public inputs."));
                assertTrue(document.signature().contains(model.program().outputNames().getFirst() + ": " + F64));
                assertTrue(ModelDetails.signature(document).lines().contains(model.program().outputNames().getFirst() + ": float64[]"));
            }
        }
        var withInput = ModelInspectionFixture.capturedModel();
        var program = withInput.program().withPortNames(List.of("features"), List.of("scores"));
        var path = directory.resolve("prediction.synmodel");
        Artifacts.save(path, new ModelArtifact(program, withInput.state()));
        var loaded = ArtifactInspection.open(path).document();
        assertTrue(ModelDetails.signature(loaded).lines().contains("features: float32[2,3]"));
        assertTrue(loaded.signature().contains("features: " + ModelInspectionFixture.F32));
    }

    @Test void displaysCapturedTrainingSeparatelyFromTheEditableDefinition() throws Exception {
        var empty = new StateSchema(List.of());
        var graph = new Graph(List.of(value(0, F64)), List.of(), List.of(id(0)), List.of(id(0)));
        var inference = stateful(graph, empty, List.of());
        var update = new StatefulTraining.Step(inference, List.of("x"), List.of("step_result"));
        var training = new StatefulTraining(empty, Map.of(),
                List.of(new StatefulTraining.Algorithm("external_update", Optional.empty(), Optional.of(update))));
        var program = new ModelProgram(inference, Optional.empty(), Map.of()).withStatefulTraining(training);
        var path = directory.resolve("captured.synmodel");
        Artifacts.save(path, new ModelArtifact(program, StateSnapshot.of(empty, Map.of())));
        var inspection = ArtifactInspection.open(path).document();
        var inspector = new ModelInspector(inspection, ViewOptions.defaults());
        inspector.tab(ModelInspector.Tab.SUMMARY);
        var frame = inspector.frame(120, 40, "", true).lines().stream().map(Object::toString).toList();
        assertTrue(frame.stream().anyMatch(line -> line.contains("captured training")));
        assertTrue(frame.stream().anyMatch(line -> line.contains("external_update")));
        assertTrue(frame.stream().anyMatch(line -> line.contains("not an editable training definition")));
        assertEquals(List.of("inference", "training/algorithm-0/update"),
                inspection.roots().stream().map(ArtifactInspection.Region::path).toList());
    }

    @Test void nativeInferenceExportDetachesTheTrainingSourceButKeepsWeightsAndMetadata() throws Exception {
        var weighted = ModelInspectionFixture.weightedModel(2);
        var empty = new StateSchema(List.of());
        var input = ((ValueType.Tensor) weighted.program().inputTypes().getFirst()).descriptor();
        var graph = new Graph(List.of(value(0, input), value(1, input)),
                List.of(new GraphNode(new NodeId(0), new GraphOperation.Primitive(new Operation.Add()),
                        List.of(id(0), id(0)), List.of(id(1)))), List.of(id(0)), List.of(id(1)));
        var update = new StatefulTraining.Step(stateful(graph, empty, List.of()), weighted.program().inputNames(), List.of("step_result"));
        var training = new StatefulTraining(weighted.state().schema(), Map.of(),
                List.of(new StatefulTraining.Algorithm("external_update", Optional.empty(), Optional.of(update))));
        var metadata = new ModelMetadata("weighted", "test producer", "1", "example", 2, "model description",
                Map.of("license", "test"), "graph description", Map.of("purpose", "test"));
        var program = weighted.program().withStatefulTraining(training).withMetadata(metadata);
        Path onnx = directory.resolve("training.onnx"), source = directory.resolve("training.synmodel");
        Onnx.write(onnx, new ModelArtifact(program, weighted.state()));
        var embedded = OnnxDocument.open(onnx, false).saveSynaptik(source);
        var token = Artifacts.versionToken(source);

        var opened = ArtifactInspection.open(source);
        Path copy = directory.resolve("training-copy.synmodel"), target = directory.resolve("inference.synmodel");
        opened.document().saveAs(opened.options(), 'm', copy);
        var copyModel = Artifacts.load(copy);
        assertTrue(embedded.sameSource(OnnxDocument.openEmbedded(copy, copyModel).orElseThrow()));
        assertEquals("external_update", copyModel.program().statefulTraining().orElseThrow().algorithms().getFirst().name());

        var saved = opened.document().saveAs(opened.options(), 'i', target, null, Onnx.ExportOptions.DEFAULT);
        assertEquals(List.of("algorithm 'external_update' update"), saved.omittedPhases());
        var projected = Artifacts.load(saved.path());
        assertTrue(projected.program().statefulTraining().isEmpty());
        assertTrue(OnnxDocument.openEmbedded(saved.path(), projected).isEmpty());
        assertEquals(metadata, projected.program().metadata().orElseThrow());
        var originalState = opened.document().model().state();
        var weights = projected.state().schema().entries().getFirst().name();
        assertEquals(-1L, originalState.data(weights).mismatch(projected.state().data(weights)));
        assertEquals(token, Artifacts.versionToken(source));
        assertTrue(embedded.sameSource(OnnxDocument.openEmbedded(source, Artifacts.load(source)).orElseThrow()));
    }

    @Test void structuredTrainingShowsTypedDefaultsAndDoesNotListPrivateStorageAsInputs() throws Exception {
        var empty = new StateSchema(List.of());
        var text = new ValueType.Text(Shape.scalar());
        var fallback = new StructuredGraph.Port("private_literal", text);
        var suffix = new StructuredGraph.Port("suffix", text);
        var label = new StructuredGraph.Port("label", text);
        var stored = Map.<String, StoredValue>of("labels/current", new StoredValue.Text(text, List.of("běh")));
        var phase = new StructuredGraph(new StructuredGraph.Block(List.of(), List.of(
                new StructuredGraph.ValueConstant(fallback, List.of("!"), List.of()),
                new StructuredGraph.Builtin(StructuredGraph.Kind.DEFAULT_INPUT, List.of(fallback.name()), List.of(suffix), 0, false),
                new StructuredGraph.StoredInput(label, "labels/current", text, 1)), List.of(suffix, label)), empty);
        var update = new StatefulTraining.ValueStep(phase, 2, Map.of(), Map.of());
        var training = new StatefulTraining(empty, Map.of(),
                List.of(new StatefulTraining.Algorithm("describe", Optional.empty(), Optional.of(update))), stored);
        var path = directory.resolve("typed-training.synmodel");
        var model = ModelProgram.structured(phase).withStatefulTraining(training);
        Artifacts.save(path, new ModelArtifact(model, StateSnapshot.of(empty, Map.of()), stored));
        var inspection = ArtifactInspection.open(path).document();
        var inspector = new ModelInspector(inspection, ViewOptions.defaults());
        inspector.tab(ModelInspector.Tab.SUMMARY);
        var frame = inspector.frame(120, 55, "", true).lines().stream().map(Object::toString).toList();
        assertTrue(frame.stream().anyMatch(line -> line.contains("Overridable input suffix:") && line.toLowerCase().contains("string")));
        assertTrue(frame.stream().anyMatch(line -> line.contains("Output suffix:")));
        assertTrue(frame.stream().anyMatch(line -> line.contains("Overridable input label:")));
        assertTrue(frame.stream().anyMatch(line -> line.contains("labels/current")));
        assertFalse(frame.stream().anyMatch(line -> line.contains("private_literal")));
    }

    @Test void loadsEveryStateAndCombinesCaseInsensitiveNameDtypeAndRoleFilters() throws Exception {
        var entries = new ArrayList<StateEntry>();
        var raw = new HashMap<String, byte[]>();
        for (int i = 0; i < 340; i++) {
            String name = "Layer/Weight" + String.format(java.util.Locale.ROOT, "%03d", i);
            var entry = new StateEntry(name, i % 2 == 0 ? StateRole.PARAMETER : StateRole.BUFFER,
                    i % 3 == 0 ? I64 : F64);
            entries.add(entry);
            raw.put(name, lane(i));
        }
        var schema = new StateSchema(entries);
        var values = new ArrayList<GraphValue>();
        var ports = new ArrayList<ValueId>();
        var bindings = new ArrayList<StateBinding>();
        for (var entry : schema.entries()) {
            int index = values.size();
            values.add(value(index, entry.descriptor()));
            ports.add(id(index));
            bindings.add(new StateBinding(index, OptionalInt.empty()));
        }
        var graph = new Graph(values, List.of(), ports, List.of(id(0)));
        var model = new ModelArtifact(new ModelProgram(stateful(graph, schema, bindings), Optional.empty(), Map.of()),
                StateSnapshot.of(schema, raw));
        Path path = directory.resolve("large.synmodel");
        Artifacts.save(path, model);
        var inspection = ArtifactInspection.load(path, null);
        Files.delete(path);
        assertNull(inspection.run());
        assertEquals(path.toString(), inspection.title());
        assertEquals(schema.entries().stream().toList(), inspection.states(null, null, null));
        assertEquals("Layer/Weight339", inspection.states("WEIGHT339", null, null).getFirst().name());
        assertEquals(schema.entries().stream().filter(entry -> entry.name().contains("Weight3"))
                        .filter(entry -> entry.descriptor().dataType() == DataType.INT64)
                        .filter(entry -> entry.role() == StateRole.PARAMETER).toList(),
                inspection.states("lAyEr/wEiGhT3", DataType.INT64, StateRole.PARAMETER));
        assertTrue(inspection.states("not present", null, null).isEmpty());
        assertThrows(UnsupportedOperationException.class, () -> inspection.states(null, null, null).clear());
        assertTrue(String.join("\n", inspection.summary()).contains("NN hierarchy metadata is unavailable"));
        assertEquals(1, inspection.roots().size());
        assertTrue(inspection.children(inspection.roots().getFirst()).isEmpty());
        assertTrue(inspection.regionDetails(inspection.roots().getFirst()).stream()
                .anyMatch(line -> line.contains("state input Layer/Weight339")));
    }

    @Test void navigatesLexicalIfWhileAndScanScopesWithoutExpandingNestedGraphs() throws Exception {
        Path path = directory.resolve("control.synmodel");
        Artifacts.save(path, nestedModel());
        var inspection = ArtifactInspection.load(path, null);
        var root = inspection.roots().getFirst();
        assertEquals("inference", root.path());
        var branches = inspection.children(root);
        assertEquals(List.of("inference/node/0/true", "inference/node/0/false"),
                branches.stream().map(ArtifactInspection.Region::path).toList());
        assertEquals(List.of("inference/node/0/true/node/0/condition", "inference/node/0/true/node/0/body"),
                inspection.children(branches.getFirst()).stream().map(ArtifactInspection.Region::path).toList());
        var loopBody = inspection.children(branches.getFirst()).get(1);
        var scanBody = inspection.children(loopBody).getFirst();
        assertEquals("inference/node/0/true/node/0/body/node/0/body", scanBody.path());
        assertTrue(inspection.children(scanBody).isEmpty());
        String rootDetails = String.join("\n", inspection.regionDetails(root));
        assertTrue(rootDetails.contains("node 0 If"));
        assertFalse(rootDetails.contains("node 0 While"));
        assertFalse(rootDetails.contains("9007199254740993"));
        String scan = String.join("\n", inspection.nodeDetails(loopBody, 0));
        assertTrue(scan.contains("carryCount (int): 1"));
        assertTrue(scan.contains("sequenceCount (int): 1"));
        assertTrue(scan.contains("reverse (boolean): true"));
        assertTrue(scan.contains("result[0] %2 TensorDescriptor[dataType=FLOAT64, shape=Shape[]]"));
        String scalar = String.join("\n", inspection.nodeDetails(scanBody, 0));
        assertTrue(scalar.contains("value (INT64): 9007199254740993"));
        assertTrue(scalar.contains("bits=0x0020000000000001"));
        String arithmetic = String.join("\n", inspection.nodeDetails(scanBody, 1));
        assertTrue(arithmetic.contains("operand[0] %0"));
        assertTrue(arithmetic.contains("operand[1] %1"));
        assertTrue(arithmetic.contains("result[0] %3"));
        assertTrue(arithmetic.contains("state input model/weight"));
        assertTrue(inspection.regionDetails(scanBody).stream().anyMatch(line -> line.startsWith("semantic result[0] %3")));
        assertThrows(IllegalArgumentException.class, () -> inspection.nodeDetails(root, -1));
        assertThrows(IllegalArgumentException.class, () -> inspection.nodeDetails(root, 1));
    }

    @Test void preservesTypedRawScalarAndNestedAttributesWithoutMaterializingLargeConstants() throws Exception {
        List<ScalarValue> scalars = List.of(
                ScalarValue.int64(9_007_199_254_740_993L), ScalarValue.int32(Integer.MIN_VALUE),
                ScalarValue.bool(true), ScalarValue.float64(Double.longBitsToDouble(0x7ff0123456789abcL)),
                ScalarValue.float32(-0.0f), ScalarValue.bfloat16Bits((short) 0xff81),
                ScalarValue.float16Bits((short) 0x8001), ScalarValue.float8E4m3Bits((byte) 0xff),
                ScalarValue.float8E5m2Bits((byte) 0x81));
        var values = new ArrayList<GraphValue>();
        var nodes = new ArrayList<GraphNode>();
        var outputs = new ArrayList<ValueId>();
        for (var scalar : scalars) {
            int index = values.size();
            values.add(value(index, new TensorDescriptor(scalar.dataType(), Shape.scalar())));
            nodes.add(primitive(index, new Operation.Full(Shape.scalar(), scalar), List.of(), List.of(id(index))));
            outputs.add(id(index));
        }
        int large = values.size();
        Shape shape = Shape.of(1_000_000_000L);
        values.add(value(large, new TensorDescriptor(DataType.INT64, shape)));
        nodes.add(primitive(large, new Operation.Full(shape, ScalarValue.int64(1)), List.of(), List.of(id(large))));
        values.add(value(large + 1, new TensorDescriptor(DataType.INT64, Shape.of(1))));
        nodes.add(primitive(large + 1, new IndexOperation.Slice(new SliceSpec(
                List.of(999_999_999L), List.of(1L), List.of(0), List.of(-1L))), List.of(id(large)), List.of(id(large + 1))));
        outputs.add(id(large + 1));
        var graph = new Graph(values, nodes, List.of(), outputs);
        var empty = new StateSchema(List.of());
        var model = new ModelArtifact(new ModelProgram(stateful(graph, empty, List.of()), Optional.empty(), Map.of()),
                StateSnapshot.of(empty, Map.of()));
        Path path = directory.resolve("typed.synmodel");
        Artifacts.save(path, model);
        var inspection = ArtifactInspection.load(path, null);
        var root = inspection.roots().getFirst();
        for (int index = 0; index < scalars.size(); index++) {
            String details = String.join("\n", inspection.nodeDetails(root, index));
            assertTrue(details.contains(scalars.get(index).toString()));
            assertTrue(details.contains("value (" + scalars.get(index).dataType() + ")"));
        }
        String slice = String.join("\n", inspection.nodeDetails(root, large + 1));
        assertTrue(slice.contains("attributes.slice.starts[0] (Long): 999999999"));
        assertTrue(slice.contains("attributes.slice.steps[0] (Long): -1"));
        assertTrue(inspection.model().state().schema().entries().isEmpty());
        assertTrue(Files.size(path) < 32_768);
    }

    @Test void readsCompleteResumeMetadataAndExposesAccumulationClearGraph() throws Exception {
        var checkpoint = fullCheckpoint();
        Path path = directory.resolve("saved.synmodel");
        RunFiles.save(path, checkpoint);
        var inspection = ArtifactInspection.load(null, path);
        assertEquals(checkpoint.metrics(), inspection.run().metrics());
        assertEquals(checkpoint.options(), inspection.run().options());
        assertTrue(inspection.model().runSection().isPresent());
        assertEquals(checkpoint.model().program(), inspection.model().program());
        assertEquals(-1, checkpoint.model().state().data("p").mismatch(inspection.model().state().data("p")));
        assertEquals(List.of("inference", "training", "evaluation"),
                inspection.roots().stream().map(ArtifactInspection.Region::path).toList());
        String summary = String.join("\n", inspection.summary());
        assertTrue(summary.contains("NN hierarchy metadata is unavailable"));
        assertTrue(summary.contains("run options.epochs (long): 8"));
        assertTrue(summary.contains("run options.accumulationSteps (int): 4"));
        assertTrue(summary.contains("run options.monitor.metric (String): loss"));
        assertTrue(summary.contains("run options.plateau.factor (double): 0.7"));
        assertTrue(summary.contains("progress.completedBatches (long): 13"));
        assertTrue(summary.contains("metrics.stage (RunStage): TRAINING"));
        assertTrue(summary.contains("metrics.training.totals[0].count (long): 9007199254740993"));
        assertTrue(summary.contains("metrics.validation.position (long): 2"));
        assertTrue(summary.contains("metrics.lastEpoch.epoch (long): 0"));
        assertTrue(summary.contains("metrics.monitor.bestValue (OptionalDouble): 0.25"));
        assertTrue(summary.contains("metrics.learningRate.updates (long): 9007199254740993"));
        assertTrue(summary.contains("metrics.learningRate.factor (double): 0.5"));
        assertTrue(summary.contains("metrics.plateau.reductions (long): 1"));
        assertTrue(summary.contains("metrics.accumulation.pendingBatches (long): 2"));
        assertTrue(summary.contains("training source.identity (String): training-content-sha"));
        assertTrue(summary.contains("training source.position (long): 3"));
        assertTrue(summary.contains("validation source.identity (String): validation-content-sha"));
        assertTrue(summary.contains("not stored training/validation data content"));
        var clear = inspection.children(inspection.roots().get(1)).stream()
                .filter(region -> region.path().equals("training/accumulation-clear")).findFirst().orElseThrow();
        assertFalse(clear.graph().nodes().isEmpty());
        assertTrue(String.join("\n", inspection.nodeDetails(clear, 0)).contains("Full"));
        assertTrue(String.join("\n", inspection.regionDetails(clear)).contains("state update training/accumulation/"));
        assertEquals(checkpoint.metrics(), ArtifactInspection.load(path, null).run().metrics());
    }

    @Test void requiresExactlyOneNativeContainerAndDoesNotGuessItsFormat() throws Exception {
        assertThrows(IllegalArgumentException.class, () -> ArtifactInspection.load(null, null));
        var path = directory.resolve("model");
        Artifacts.save(path, nestedModel());
        assertThrows(IllegalArgumentException.class, () -> ArtifactInspection.load(path, path));
        assertThrows(IOException.class, () -> ArtifactInspection.load(null, path));
    }

    private static ModelArtifact nestedModel() {
        var step = new Graph(List.of(value(0, F64), value(1, F64), value(2, I64), value(3, F64)), List.of(
                primitive(0, new Operation.Full(Shape.scalar(), ScalarValue.int64(9_007_199_254_740_993L)), List.of(), List.of(id(2))),
                primitive(1, new Operation.Add(), List.of(id(0), id(1)), List.of(id(3)))),
                List.of(id(0), id(1)), List.of(id(3)));
        var scan = new GraphOperation.Scan(region(step), 1, 1, 0, 0, true, false, 0, List.of(), Optional.empty());
        var body = new Graph(List.of(value(0, F64), value(1, SEQUENCE), value(2, F64)),
                List.of(new GraphNode(new NodeId(0), scan, List.of(id(0), id(1)), List.of(id(2)))),
                List.of(id(0), id(1)), List.of(id(2)));
        var condition = new Graph(List.of(value(0, F64), value(1, SEQUENCE), value(2, BOOL)),
                List.of(primitive(0, new Operation.Full(Shape.scalar(), ScalarValue.bool(false)), List.of(), List.of(id(2)))),
                List.of(id(0), id(1)), List.of(id(2)));
        var loop = new GraphOperation.While(region(condition), region(body), 1);
        var whenTrue = new Graph(List.of(value(0, F64), value(1, SEQUENCE), value(2, F64)),
                List.of(new GraphNode(new NodeId(0), loop, List.of(id(0), id(1)), List.of(id(2)))),
                List.of(id(0), id(1)), List.of(id(2)));
        var whenFalse = new Graph(List.of(value(0, F64), value(1, SEQUENCE)), List.of(), List.of(id(0), id(1)), List.of(id(0)));
        var conditional = new GraphOperation.If(region(whenTrue), region(whenFalse));
        var graph = new Graph(List.of(value(0, BOOL), value(1, F64), value(2, SEQUENCE), value(3, F64)),
                List.of(new GraphNode(new NodeId(0), conditional, List.of(id(0), id(1), id(2)), List.of(id(3)))),
                List.of(id(0), id(1), id(2)), List.of(id(3)));
        var schema = new StateSchema(List.of(new StateEntry("model/weight", StateRole.PARAMETER, F64)));
        var inference = stateful(graph, schema, List.of(new StateBinding(1, OptionalInt.empty())));
        return new ModelArtifact(new ModelProgram(inference, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of("model/weight", lane(Double.doubleToRawLongBits(2)))));
    }

    private static RunCheckpoint fullCheckpoint() {
        Tensor parameter = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, F64)));
        var optimizer = new Sgd(.1);
        var loss = parameter.mul(parameter);
        var request = new TrainingRequest(loss, List.of(), schema, Map.of("p", parameter), List.of("p"))
                .withMetrics(Map.of("loss", MetricValue.mean(loss))).withGradientAccumulation()
                .withLearningRate(LearningRateSchedule.warmupCosine(2, 10));
        var step = TrainingStep.capture(request, optimizer);
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(parameter)).withInputs(List.of(parameter)),
                schema, Map.of("p", parameter), Map.of());
        var initial = step.initialState(StateSnapshot.of(schema, Map.of("p", lane(Double.doubleToRawLongBits(2)))));
        var raw = new HashMap<String, byte[]>();
        for (var entry : initial.schema().entries()) raw.put(entry.name(), initial.data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
        raw.put(LearningRateState.stepState(optimizer), lane(9_007_199_254_740_993L));
        raw.put(LearningRateState.FACTOR_STATE, lane(Double.doubleToRawLongBits(.5)));
        raw.put(AccumulationState.PENDING_STATE, lane(2));
        var evaluationGraph = new Graph(List.of(value(0, F64), value(1, I64)), List.of(), List.of(id(0), id(1)), List.of(id(0), id(1)));
        var evaluation = new EvaluationProgram(stateful(evaluationGraph, new StateSchema(List.of()), List.of()), List.of("loss"));
        var model = new ModelArtifact(new ModelProgram(inference, Optional.of(step), Map.of(), Optional.of(evaluation)),
                StateSnapshot.of(initial.schema(), raw));
        var totals = new MetricProgress(3, List.of(new MetricTotal("loss", 15, 9_007_199_254_740_993L)));
        var validationTotals = new MetricProgress(2, List.of(new MetricTotal("loss", .5, 2)));
        var history = new MonitorState(0, OptionalDouble.of(.25), OptionalLong.of(0), 0);
        var epochSummary = new EpochMetrics(0, totals, Optional.of(validationTotals), OptionalDouble.of(1.25));
        var metrics = new RunMetrics(RunStage.TRAINING, totals,
                Optional.of(new ValidationProgress(2, 2, 4, 4, 991, validationTotals)),
                Optional.of(epochSummary),
                Optional.of(history), Optional.of(LearningRateState.from(model.state(), optimizer)),
                Optional.of(new PlateauState(history, 1)), Optional.of(AccumulationState.from(model.state(), optimizer)), java.util.List.of(io.github.pho001.synaptik.execution.run.LossPoint.from(epochSummary)));
        return new RunCheckpoint(model, new RunOptions(8).accumulationSteps(4)
                .monitor(ValidationMonitor.minimize("loss").patience(7))
                .reduceOnPlateau(ReduceLROnPlateau.minimize("loss").factor(.7).minRate(.001)),
                new BatchSourceState("training-v1", "training-content-sha", 1, 3, new byte[]{1, 2, 3}),
                new RunProgress(13, 71, 999, OptionalDouble.of(1.25), 4.25, 3), metrics,
                Optional.of(new BatchSourceState("validation-v1", "validation-content-sha", 0, 2, new byte[]{9, 8, 7})));
    }

    private static StatefulGraph stateful(Graph graph, StateSchema schema, List<StateBinding> bindings) {
        return new StatefulGraph(new CapturedGraph(graph, graph.outputs(), List.of()), schema, bindings, graph.outputs().size());
    }

    private static GraphRegion region(Graph graph) { return new GraphRegion(graph, graph.outputs(), List.of()); }
    private static GraphValue value(int index, TensorDescriptor descriptor) { return new GraphValue(id(index), descriptor); }
    private static ValueId id(int index) { return new ValueId(index); }
    private static GraphNode primitive(int index, Operation operation, List<ValueId> inputs, List<ValueId> outputs) {
        return new GraphNode(new NodeId(index), new GraphOperation.Primitive(operation), inputs, outputs);
    }
    private static byte[] lane(long bits) { return ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putLong(bits).array(); }
}
