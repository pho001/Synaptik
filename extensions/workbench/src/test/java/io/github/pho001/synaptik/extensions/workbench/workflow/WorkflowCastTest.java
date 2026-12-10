package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.Shape;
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
