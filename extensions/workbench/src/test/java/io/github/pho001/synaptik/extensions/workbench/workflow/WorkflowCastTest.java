package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.*;

class WorkflowCastTest {
    @ParameterizedTest(name = "Nested workflow ports on {0}")
    @MethodSource("io.github.pho001.synaptik.runtime.Runtimes#providers")
    void nestedCallsResolveNamedPortsPerCallerBeforeAndAfterExecution(String provider, @TempDir Path directory) throws Exception {
        var folder = Files.createDirectory(directory.resolve("nested"));
        var leaf = new Workflow();
        var other = leaf.add(WorkflowCatalog.WORKFLOW_INPUT, 0, 0, Map.of("name", "Other"));
        var audio = leaf.add(WorkflowCatalog.WORKFLOW_INPUT, 0, 80, Map.of("name", "Audio"));
        var cast = leaf.add(WorkflowCatalog.CAST, 150, 0, Map.of("dtype", "FLOAT32"));
        var converted = leaf.add(WorkflowCatalog.WORKFLOW_OUTPUT, 300, 0, Map.of("name", "Converted"));
        var original = leaf.add(WorkflowCatalog.WORKFLOW_OUTPUT, 300, 80, Map.of("name", "Original"));
        leaf.connect(other.id(), "value", cast.id(), 0);
        leaf.connect(cast.id(), "value", converted.id(), 0);
        leaf.connect(audio.id(), "value", original.id(), 0);
        Workflow.write(folder.resolve("leaf.json"), leaf.snapshot());

        var middle = new Workflow();
        var input = middle.add(WorkflowCatalog.WORKFLOW_INPUT, 0, 0);
        var doubleInput = middle.add(WorkflowCatalog.CAST, 75, 80, Map.of("dtype", "FLOAT64"));
        var nested = middle.add(WorkflowCatalog.SUBWORKFLOW, 150, 0, Map.of("inputName", "Audio", "inputName2", "Other",
                "outputName", "Original", "outputName2", "Converted")).withFile("leaf.json");
        middle.update(nested);
        var pass = middle.add(WorkflowCatalog.WORKFLOW_OUTPUT, 300, 0);
        var single = middle.add(WorkflowCatalog.WORKFLOW_OUTPUT, 300, 80, Map.of("name", "Single"));
        middle.connect(input.id(), "value", nested.id(), 0);
        middle.connect(input.id(), "value", doubleInput.id(), 0);
        middle.connect(doubleInput.id(), "value", nested.id(), 1);
        middle.connect(nested.id(), "value", pass.id(), 0);
        middle.connect(nested.id(), "value2", single.id(), 0);
        Workflow.write(folder.resolve("middle.json"), middle.snapshot());

        var root = new Workflow();
        var wav = root.add(WorkflowCatalog.WAV, 0, 0);
        var upstream = root.add(WorkflowCatalog.CAST, 150, 0, Map.of("dtype", "FLOAT32"));
        var first = root.add(WorkflowCatalog.SUBWORKFLOW, 300, 0, Map.of("outputName2", "Single")).withFile("nested/middle.json");
        var second = root.add(WorkflowCatalog.SUBWORKFLOW, 300, 80).withFile(first.file());
        root.update(first);
        root.update(second);
        var gain = root.add(WorkflowCatalog.GAIN, 450, 0);
        root.connect(wav.id(), upstream.id(), 0);
        root.connect(wav.id(), first.id(), 0);
        root.connect(upstream.id(), "value", second.id(), 0);
        root.connect(first.id(), "value2", gain.id(), 0);
        var predicted = new WorkflowDTypes(root, Map.of(), directory);
        assertEquals("FLOAT64", predicted.outputName(first.id(), "value"));
        assertEquals("FLOAT32", predicted.outputName(first.id(), "value2"));
        assertEquals("FLOAT32", predicted.outputName(second.id(), "value"));
        assertEquals("FLOAT32", predicted.outputName(gain.id(), "signal"));
        var samples = new WorkflowSignal.Samples(Set.of(), 44100, 2, new double[]{0, .25, -.5, 1});
        try (var _ = Runtimes.setBackend(RuntimeConfiguration.cpu(provider))) {
            var results = WorkflowRun.evaluate(root.snapshot(), directory, Map.of(wav.id(), WorkflowRun.stream(samples)));
            var actual = new WorkflowDTypes(root, results, directory);
            for (var block : List.of(first, second, gain)) {
                assertNull(results.get(block.id()).error());
                for (var port : block.kind().outputs)
                    assertEquals(predicted.outputName(block.id(), port.id()), actual.outputName(block.id(), port.id()));
            }
            var signal = results.get(gain.id()).samples().signal();
            assertEquals(2, signal.channels());
            assertEquals(44100f, signal.sampleRate());
            assertArrayEquals(new float[]{0, .25f, -.5f, 1}, signal.hostSamples().toFloatArray());
        }
    }

    @Test void recursiveMissingAndAmbiguousSubworkflowOutputsHaveUnknownType(@TempDir Path directory) throws Exception {
        var graph = new Workflow();
        var call = graph.add(WorkflowCatalog.SUBWORKFLOW, 0, 0).withFile("child.json");
        graph.update(call);
        var out = graph.add(WorkflowCatalog.WORKFLOW_OUTPUT, 150, 0);
        graph.connect(call.id(), "value", out.id(), 0);
        assertEquals("?", new WorkflowDTypes(graph, Map.of(), directory).outputName(call.id(), "value"));
        Workflow.write(directory.resolve(call.file()), graph.snapshot());
        assertEquals("?", new WorkflowDTypes(graph, Map.of(), directory).outputName(call.id(), "value"));
        var generator = graph.add(WorkflowCatalog.GENERATOR, 0, 80);
        graph.connect(generator.id(), out.id(), 0);
        graph.add(WorkflowCatalog.WORKFLOW_OUTPUT, 150, 80);
        Workflow.write(directory.resolve(call.file()), graph.snapshot());
        assertEquals("?", new WorkflowDTypes(graph, Map.of(), directory).outputName(call.id(), "value"));
    }

    @Test void catalogAndWiringInferTypesAfterReconnectionAndReload(@TempDir Path directory) throws Exception {
        var workflow = new Workflow();
        var source = workflow.add(WorkflowCatalog.WAV, 0, 0, Map.of("channels", "Mono"));
        var tensor = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 100);
        var table = workflow.add(WorkflowCatalog.CSV_INPUT, 0, 200);
        var cast = workflow.add(WorkflowCatalog.CAST, 150, 0, Map.of("dtype", "FLOAT16"));
        var keep = workflow.add(WorkflowCatalog.CAST, 300, 0);
        var param = cast.kind().parameters.getFirst();
        assertEquals("Data/Tensors", cast.kind().category);
        assertEquals("Zachovat", param.choices().getFirst().label());
        assertEquals(param.defaultValue(), keep.parameters().get("dtype"));
        assertEquals(Arrays.stream(DataType.values()).map(Enum::name).toList(),
                param.choices().stream().skip(1).map(WorkflowCatalog.Choice::id).toList());
        assertEquals("?", new WorkflowDTypes(workflow, Map.of()).inputName(cast.id(), 0));
        workflow.connect(cast.id(), "value", keep.id(), 0);
        workflow.connect(source.id(), cast.id(), 0);
        assertEquals(Workflow.Type.MONO, workflow.outputType(keep.id(), "value"));
        assertEquals("FLOAT64", new WorkflowDTypes(workflow, Map.of()).inputName(cast.id(), 0));
        workflow.connect(tensor.id(), "tensor", cast.id(), 0);
        assertThrows(IllegalArgumentException.class, () -> workflow.connect(table.id(), "table", cast.id(), 0));
        var saved = directory.resolve("cast.workflow.json");
        Workflow.write(saved, workflow.snapshot());
        var loaded = Workflow.read(saved);
        assertEquals(Workflow.Type.TENSOR, loaded.outputType(keep.id(), "value"));
        assertEquals("FLOAT32", new WorkflowDTypes(loaded, Map.of()).inputName(cast.id(), 0));
        assertEquals("FLOAT16", new WorkflowDTypes(loaded, Map.of()).inputName(keep.id(), 0));
        var gain = loaded.add(WorkflowCatalog.GAIN, 450, 0);
        assertThrows(IllegalArgumentException.class, () -> loaded.connect(keep.id(), "value", gain.id(), 0));
    }

    @ParameterizedTest
    @MethodSource("io.github.pho001.synaptik.runtime.Runtimes#providers")
    void stereoSignalKeepsTimeGridAndPrecisionThroughGain(String provider, @TempDir Path directory) {
        var workflow = new Workflow();
        var wav = workflow.add(WorkflowCatalog.WAV, 0, 0);
        var keep = workflow.add(WorkflowCatalog.CAST, 150, 0);
        var cast = workflow.add(WorkflowCatalog.CAST, 300, 0, Map.of("dtype", "FLOAT32"));
        var gain = workflow.add(WorkflowCatalog.GAIN, 450, 0, Map.of("gainDb", "6.020599913279624"));
        workflow.connect(wav.id(), keep.id(), 0);
        workflow.connect(keep.id(), "value", cast.id(), 0);
        workflow.connect(cast.id(), "value", gain.id(), 0);
        var shape = Shape.of(2, 2);
        var samples = new WorkflowSignal.Samples(Set.of(directory.resolve("stereo.wav")), 44100,
                HostValue.doubles(shape, 1.00000001, -.125, .5, -.75));
        var original = WorkflowRun.stream(samples);
        try (var _ = Runtimes.setBackend(RuntimeConfiguration.cpu(provider))) {
            var results = WorkflowRun.evaluate(workflow.snapshot(), directory, Map.of(wav.id(), original));
            assertSame(original.value(), results.get(keep.id()).value());
            for (var stage : List.of(cast, gain)) {
                var result = results.get(stage.id());
                assertNull(result.error());
                var signal = result.samples().signal();
                assertEquals(new TensorDescriptor(DataType.FLOAT32, shape), signal.hostSamples().descriptor());
                assertEquals(samples.sampleRate(), signal.sampleRate());
                assertEquals(2, signal.channels());
                assertEquals(samples.sources(), signal.sources());
            }
            assertArrayEquals(new float[]{1, -.125f, .5f, -.75f}, results.get(cast.id()).samples().signal().hostSamples().toFloatArray());
            assertArrayEquals(new float[]{2, -.25f, 1, -1.5f}, results.get(gain.id()).samples().signal().hostSamples().toFloatArray());
        }
    }

    @ParameterizedTest
    @MethodSource("io.github.pho001.synaptik.runtime.Runtimes#providers")
    void tensorCastsReadTheNamedPortAndKeepMetadata(String provider, @TempDir Path directory) {
        var workflow = new Workflow();
        var batch = workflow.add(WorkflowCatalog.DATASET_BATCH, 0, 0);
        var casts = new EnumMap<DataType, Workflow.Block>(DataType.class);
        for (var target : DataType.values()) {
            var cast = workflow.add(WorkflowCatalog.CAST, 150, 80 * casts.size(), Map.of("dtype", target.name()));
            workflow.connect(batch.id(), "targets", cast.id(), 0);
            casts.put(target, cast);
        }
        var shape = Shape.of(1, 3);
        var features = new WorkflowValue.TensorValue(HostValue.floats(shape, 3, 4, 5));
        var targets = new WorkflowValue.TensorValue(HostValue.ints(shape, -2, 0, 1), List.of("word"), List.of("class"));
        var node = new WorkflowRun.Node(features, null, List.of(), null, Map.of("features", features, "targets", targets));
        var cached = Map.of(batch.id(), node);
        var firstCast = casts.get(DataType.FLOAT32);
        assertEquals("?", new WorkflowDTypes(workflow, Map.of()).inputName(firstCast.id(), 0));
        assertEquals("INT32", new WorkflowDTypes(workflow, cached).inputName(firstCast.id(), 0));
        try (var _ = Runtimes.setBackend(RuntimeConfiguration.cpu(provider))) {
            var results = WorkflowRun.evaluate(workflow.snapshot(), directory, cached);
            for (var entry : casts.entrySet()) {
                var type = entry.getKey();
                var result = results.get(entry.getValue().id());
                if (provider.equals("iree") && (type == DataType.FLOAT8_E4M3 || type == DataType.FLOAT8_E5M2)) {
                    assertNull(result.value());
                    assertNotNull(result.error());
                    assertTrue(result.error().contains("INT32 → " + type + " on iree"), result.error());
                    continue;
                }
                assertNull(result.error(), () -> type + ": " + result.error());
                var value = (WorkflowValue.TensorValue) result.value();
                if (type == DataType.INT32) assertSame(targets, value);
                assertEquals(new TensorDescriptor(type, shape), value.tensor().descriptor());
                assertEquals(targets.words(), value.words());
                assertEquals(targets.labels(), value.labels());
                assertArrayEquals(new double[]{type == DataType.BOOL ? 1 : -2, 0, 1}, WorkflowSignal.amplitudes(value.tensor()));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("io.github.pho001.synaptik.runtime.Runtimes#providers")
    void keepPreservesLogicalFormatWhileExplicitCastRemovesIt(String provider, @TempDir Path directory) {
        var workflow = new Workflow();
        var source = workflow.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var keep = workflow.add(WorkflowCatalog.CAST, 150, 0);
        var cast = workflow.add(WorkflowCatalog.CAST, 300, 0, Map.of("dtype", "INT32"));
        workflow.connect(source.id(), "tensor", keep.id(), 0);
        workflow.connect(keep.id(), "value", cast.id(), 0);
        var shape = Shape.of(2);
        var narrow = HostValue.copyOf(new TensorDescriptor(NarrowInteger.INT8, shape), HostValue.ints(shape, -100, 2).data());
        var value = new WorkflowValue.TensorValue(narrow);
        var cached = Map.of(source.id(), new WorkflowRun.Node(value, null, List.of(), null));
        assertEquals("INT8", new WorkflowDTypes(workflow, cached).inputName(cast.id(), 0));
        try (var _ = Runtimes.setBackend(RuntimeConfiguration.cpu(provider))) {
            var results = WorkflowRun.evaluate(workflow.snapshot(), directory, cached);
            assertSame(value, results.get(keep.id()).value());
            var result = results.get(cast.id());
            assertNull(result.error());
            var converted = ((WorkflowValue.TensorValue) result.value()).tensor();
            assertEquals(new TensorDescriptor(DataType.INT32, shape), converted.descriptor());
            assertArrayEquals(new int[]{-100, 2}, converted.toIntArray());
        }
    }
}
