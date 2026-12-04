package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class OnnxExternalExportTest {
    @TempDir Path directory;

    @Test void legacyDefaultAndExplicitEmbeddedKeepSmallWeightsInTheGraph() throws Exception {
        var artifact = weights(nativeFloats(0x7fc01234, 0x80000000));
        var legacy = directory.resolve("legacy.onnx");
        var embedded = directory.resolve("embedded.onnx");
        Onnx.write(legacy, artifact);
        Onnx.write(embedded, artifact, Onnx.WeightStorage.EMBEDDED);

        assertEquals(Set.of(legacy, embedded), files());
        assertArrayEquals(Files.readAllBytes(legacy), Files.readAllBytes(embedded));
        var weight = proto(legacy).getGraph().getInitializer(0);
        assertEquals(TensorProto.DataLocation.DEFAULT, weight.getDataLocation());
        assertEquals(0, weight.getExternalDataCount());
        assertArrayEquals(floats(ByteOrder.LITTLE_ENDIAN, 0x7fc01234, 0x80000000), weight.getRawData().toByteArray());
        assertWeights(artifact, Onnx.read(legacy));
    }

    @Test void writesOneSidecarWithLittleEndianSlicesAndWholeFileChecksum() throws Exception {
        var artifact = weights(nativeFloats(0x7fc01234, 0x80000000), new byte[0], nativeFloats(0x40400000));
        var graph = directory.resolve("with spaces.onnx");
        Onnx.write(graph, artifact, Onnx.WeightStorage.EXTERNAL);

        var initializers = proto(graph).getGraph().getInitializerList();
        assertEquals(3, initializers.size());
        var sidecar = directory.resolve(externalInfo(initializers.getFirst()).get("location"));
        assertEquals(directory, sidecar.getParent());
        assertTrue(sidecar.getFileName().toString().endsWith(".bin"));
        assertEquals(Set.of(graph, sidecar), files());
        var payload = Files.readAllBytes(sidecar);
        assertArrayEquals(floats(ByteOrder.LITTLE_ENDIAN, 0x7fc01234, 0x80000000, 0x40400000), payload);
        String checksum = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-1").digest(payload));
        assertEquals(Map.of("location", sidecar.getFileName().toString(), "offset", "0", "length", "8", "checksum", checksum),
                externalInfo(initializers.get(0)));
        assertEquals(TensorProto.DataLocation.DEFAULT, initializers.get(1).getDataLocation());
        assertTrue(initializers.get(1).getRawData().isEmpty());
        assertEquals(0, initializers.get(1).getExternalDataCount());
        assertEquals(Map.of("location", sidecar.getFileName().toString(), "offset", "8", "length", "4", "checksum", checksum),
                externalInfo(initializers.get(2)));
        assertWeights(artifact, Onnx.read(graph));

        var relocated = Files.createDirectory(directory.resolve("relocated"));
        Files.move(sidecar, relocated.resolve(sidecar.getFileName()));
        assertWeights(artifact, Onnx.read(Files.move(graph, relocated.resolve("renamed.onnx"))));
    }

    @Test void forcedExternalModeDoesNotCreateASidecarForEmptyStateValues() throws Exception {
        var graph = directory.resolve("empty.onnx");
        var artifact = weights(new byte[0]);
        Onnx.write(graph, artifact, Onnx.WeightStorage.EXTERNAL);
        assertEquals(Set.of(graph), files());
        assertWeights(artifact, Onnx.read(graph));
    }

    @Test void autoUsesExternalWhenRawBytesFitButTheProtobufDoesNot() throws Exception {
        int firstLength = Onnx.MAX_BYTES - Float.BYTES;
        var first = ByteBuffer.allocate(firstLength).order(ByteOrder.nativeOrder())
                .putInt(0, 0x7fc01234).putInt(firstLength - Float.BYTES, 0x80000000).array();
        var artifact = weights(first, nativeFloats(0x40400000));
        var graph = directory.resolve("auto.onnx");
        Onnx.write(graph, artifact);

        var initializers = proto(graph).getGraph().getInitializerList();
        var second = externalInfo(initializers.get(1));
        var sidecar = directory.resolve(second.get("location"));
        assertEquals(Integer.toString(firstLength), second.get("offset"));
        assertEquals("4", second.get("length"));
        assertEquals(second.get("location"), externalInfo(initializers.getFirst()).get("location"));
        assertEquals(Onnx.MAX_BYTES, Files.size(sidecar));
        assertWeights(artifact, Onnx.read(graph));

        var old = Files.readAllBytes(graph);
        var failure = assertThrows(IOException.class, () -> Onnx.write(graph, artifact, Onnx.WeightStorage.EMBEDDED));
        assertTrue(failure.getMessage().contains("16 MiB"), failure::getMessage);
        assertArrayEquals(old, Files.readAllBytes(graph));
        assertEquals(Set.of(graph, sidecar), files());
    }

    @Test void createOnlyCollisionDiscardsTheUncommittedPairWithoutChangingTheOldPair() throws Exception {
        var graph = directory.resolve("new.onnx");
        var original = weights(nativeFloats(0x3f800000));
        Onnx.writeNew(graph, original, Onnx.WeightStorage.EXTERNAL);
        var sidecar = sidecar(proto(graph));
        byte[] oldGraph = Files.readAllBytes(graph), oldData = Files.readAllBytes(sidecar);

        assertThrows(FileAlreadyExistsException.class,
                () -> Onnx.writeNew(graph, weights(nativeFloats(0x40000000)), Onnx.WeightStorage.EXTERNAL));
        assertEquals(Set.of(graph, sidecar), files());
        assertArrayEquals(oldGraph, Files.readAllBytes(graph));
        assertArrayEquals(oldData, Files.readAllBytes(sidecar));
    }

    @Test void replacementKeepsTheOldSidecarReadableThroughAnAlreadyOpenedGraph() throws Exception {
        var graph = directory.resolve("live.onnx");
        Onnx.write(graph, weights(nativeFloats(0x3f800000)), Onnx.WeightStorage.EXTERNAL);
        var previousSidecar = sidecar(proto(graph));
        var graphOpened = new CountDownLatch(1);
        var replaced = new CountDownLatch(1);
        try (var reader = Executors.newSingleThreadExecutor()) {
            var oldPayload = reader.submit(() -> {
                try (var input = Files.newInputStream(graph)) {
                    graphOpened.countDown();
                    assertTrue(replaced.await(5, TimeUnit.SECONDS));
                    return Files.readAllBytes(sidecar(ModelProto.parseFrom(input)));
                }
            });
            try {
                assertTrue(graphOpened.await(5, TimeUnit.SECONDS));
                var replacement = weights(nativeFloats(0x40000000));
                Onnx.write(graph, replacement, Onnx.WeightStorage.EXTERNAL);
                var newSidecar = sidecar(proto(graph));
                assertNotEquals(previousSidecar, newSidecar);
                assertEquals(Set.of(graph, previousSidecar, newSidecar), files());
                assertWeights(replacement, Onnx.read(graph));
            } finally {
                replaced.countDown();
            }
            assertArrayEquals(floats(ByteOrder.LITTLE_ENDIAN, 0x3f800000), oldPayload.get(5, TimeUnit.SECONDS));
        }
    }

    @Test void refusesToReplaceASymlinkAndLeavesItsDestinationUntouched() throws Exception {
        var graph = directory.resolve("original.onnx");
        Onnx.write(graph, weights(nativeFloats(0x3f800000)), Onnx.WeightStorage.EXTERNAL);
        var original = Files.readAllBytes(graph);
        var sidecar = sidecar(proto(graph));
        var alias = directory.resolve("alias.onnx");
        Files.createSymbolicLink(alias, graph.getFileName());

        assertThrows(IOException.class,
                () -> Onnx.write(alias, weights(nativeFloats(0x40000000)), Onnx.WeightStorage.EXTERNAL));
        assertTrue(Files.isSymbolicLink(alias));
        assertArrayEquals(original, Files.readAllBytes(graph));
        assertEquals(Set.of(graph, sidecar, alias), files());
    }

    private static ModelArtifact weights(byte[]... values) {
        var entries = new ArrayList<StateEntry>();
        var inputs = new LinkedHashMap<String, Tensor>();
        var data = new LinkedHashMap<String, byte[]>();
        for (int i = 0; i < values.length; i++) {
            String name = "weight_" + i;
            var input = Tensor.input(DataType.FLOAT32, Shape.of(values[i].length / Float.BYTES));
            entries.add(new StateEntry(name, StateRole.BUFFER, input.descriptor()));
            inputs.put(name, input);
            data.put(name, values[i]);
        }
        var schema = new StateSchema(entries);
        var ports = List.copyOf(inputs.values());
        var graph = StateCapture.capture(CaptureRequest.forward(ports).withInputs(ports), schema, inputs, Map.of());
        return new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, data));
    }

    private static void assertWeights(ModelArtifact expected, ModelArtifact actual) {
        assertEquals(expected.program().outputNames(), actual.program().outputNames());
        var original = expected.state().schema().entries();
        var imported = actual.state().schema().entries();
        assertEquals(original.size(), imported.size());
        for (int i = 0; i < original.size(); i++) {
            assertEquals(original.get(i).descriptor(), imported.get(i).descriptor());
            assertEquals(-1L, expected.state().data(original.get(i).name()).mismatch(actual.state().data(imported.get(i).name())));
        }
    }

    private static ModelProto proto(Path graph) throws IOException {
        try (var input = Files.newInputStream(graph)) {
            return ModelProto.parseFrom(input);
        }
    }

    private Path sidecar(ModelProto model) {
        return directory.resolve(externalInfo(model.getGraph().getInitializer(0)).get("location"));
    }

    private Set<Path> files() throws IOException {
        try (var files = Files.list(directory)) {
            return files.collect(Collectors.toSet());
        }
    }

    private static Map<String, String> externalInfo(TensorProto initializer) {
        assertEquals(TensorProto.DataLocation.EXTERNAL, initializer.getDataLocation());
        assertFalse(initializer.hasRawData());
        return initializer.getExternalDataList().stream()
                .collect(Collectors.toMap(StringStringEntryProto::getKey, StringStringEntryProto::getValue));
    }

    private static byte[] nativeFloats(int... bits) { return floats(ByteOrder.nativeOrder(), bits); }

    private static byte[] floats(ByteOrder order, int... bits) {
        var bytes = ByteBuffer.allocate(bits.length * Float.BYTES).order(order);
        for (int lane : bits) bytes.putInt(lane);
        return bytes.array();
    }
}
