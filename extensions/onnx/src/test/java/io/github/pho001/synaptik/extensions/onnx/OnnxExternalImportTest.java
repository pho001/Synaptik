package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import com.google.protobuf.UnknownFieldSet;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.FileSystems;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.SecureDirectoryStream;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class OnnxExternalImportTest {
    @TempDir Path directory;

    @Test void externalAffineWeightsRetainNamesRolesAndValuesAfterOriginalFilesAreGone() throws Exception {
        assumeSecureStreams();
        var data = directory.resolve("weights.bin");
        Files.write(data, words(0x40000000, 0x40400000));
        var graph = GraphProto.newBuilder().setName("external")
                .addInput(port("x", OnnxTensor.FLOAT32, 1, 1))
                .addInitializer(external("/weights/W", OnnxTensor.FLOAT32, "weights.bin", 1, 1)
                        .addExternalData(entry("length", "4")))
                .addInitializer(external("offset", OnnxTensor.FLOAT32, "weights.bin")
                        .addExternalData(entry("offset", "4")).addExternalData(entry("length", "4")))
                .addNode(node("Gemm", "y", "x", "/weights/W", "offset").setName("affine"))
                .addOutput(port("y", OnnxTensor.FLOAT32, 1, 1));
        var file = write(directory.resolve("model.onnx"), graph);
        var path = directory.resolve("b.synmodel");
        Artifacts.save(path, Onnx.read(file));
        Files.delete(data);
        Files.delete(file);
        var saved = Artifacts.load(path);
        var revision = ModelRevision.open(saved);
        var root = revision.definition();
        var affine = root.children().getFirst();
        var weight = affine.stateUses().getFirst();
        var bias = affine.stateUses().getLast();
        assertEquals("weight", weight.role());
        assertEquals("/weights/W", affine.attributes().get("stateName/weight"));
        assertEquals("bias", bias.role());
        assertEquals("offset", affine.attributes().get("stateName/bias"));
        var edited = revision.withUseName(affine.useId().orElseThrow(), "rescaled").build(true).artifact();
        assertStateBits(edited, 0, 0x40000000);
        assertStateBits(edited, 1, 0x40400000);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(edited).compileInference()) {
            assertEquals(11, session.run(List.of(HostValue.floats(Shape.of(1, 1), 4))).getFirst().toFloatArray()[0]);
        }
    }

    @Test void readsOverlappingSlicesAndOnnxDefaultsAndDetachesTheState() throws Exception {
        assumeSecureStreams();
        String location = "data/čísla.bin";
        byte[] bytes = words(0x3f800000, 0x80000000, 0x7fc12345);
        Files.write(Files.createDirectory(directory.resolve("data")).resolve("čísla.bin"), bytes);
        var checksum = entry("checksum", sha1(bytes));
        var graph = GraphProto.newBuilder().setName("shared_slices");
        graph.addInitializer(external("first", OnnxTensor.FLOAT32, location, 2)
                        .addExternalData(entry("length", "8")).addExternalData(checksum))
                .addInitializer(external("second", OnnxTensor.FLOAT32, location, 2)
                        .addExternalData(entry("offset", "4")).addExternalData(checksum))
                .addInitializer(external("third", OnnxTensor.FLOAT32, location, 1)
                        .addExternalData(entry("offset", "8")).addExternalData(entry("length", "4")).addExternalData(checksum))
                .addOutput(port("first", OnnxTensor.FLOAT32, 2))
                .addOutput(port("second", OnnxTensor.FLOAT32, 2))
                .addOutput(port("third", OnnxTensor.FLOAT32, 1));

        var path = write(directory.resolve("model.onnx"), graph);
        var nativePath = directory.resolve("portable.synmodel");
        Artifacts.save(nativePath, Onnx.read(path));
        Files.delete(directory.resolve(location));
        assertThrows(IOException.class, () -> Onnx.read(path));
        Files.delete(path);

        var artifact = Artifacts.load(nativePath);
        assertEquals(List.of("first", "second", "third"), artifact.program().outputNames());
        assertEquals(3, artifact.state().schema().entries().size());
        assertStateBits(artifact, 0, 0x3f800000, 0x80000000);
        assertStateBits(artifact, 1, 0x80000000, 0x7fc12345);
        assertStateBits(artifact, 2, 0x7fc12345);
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(artifact).compileInference()) {
                var outputs = session.run(List.of());
                assertEquals(3, outputs.size());
                assertArrayEquals(new float[]{1f, -0f}, outputs.get(0).toFloatArray(), backend);
                assertArrayEquals(new float[]{-0f, Float.NaN}, outputs.get(1).toFloatArray(), backend);
                assertArrayEquals(new float[]{Float.NaN}, outputs.get(2).toFloatArray(), backend);
            }
        }
    }

    @Test void verifiesTheEntireFileBeforeReadingASlice() throws Exception {
        assumeSecureStreams();
        byte[] original = words(0x3f800000, 0x40000000);
        Files.write(directory.resolve("data.bin"), words(0x3f800000, 0x40400000));
        var weight = external("weight", OnnxTensor.FLOAT32, "data.bin", 1)
                .addExternalData(entry("length", "4")).addExternalData(entry("checksum", sha1(original)));
        reject(weight, "data.bin", "SHA-1 checksum mismatch");
    }

    @Test void rejectsChecksumScansOverTheLimitWithoutReadingASparseFile() throws Exception {
        assumeSecureStreams();
        try (var sidecar = FileChannel.open(directory.resolve("sparse.bin"), StandardOpenOption.CREATE_NEW,
                StandardOpenOption.SPARSE, StandardOpenOption.WRITE)) {
            sidecar.position(Onnx.MAX_TOTAL_WEIGHT_BYTES).write(ByteBuffer.wrap(new byte[]{0}));
        }
        var weight = external("weight", OnnxTensor.FLOAT32, "sparse.bin", 1)
                .addExternalData(entry("length", "4")).addExternalData(entry("checksum", "0".repeat(40)));
        reject(weight, "sparse.bin", "SHA-1 checksum scan exceeds the 1 GiB sidecar limit");
    }

    @Test void rejectsInvalidRangesAndMissingSidecars() throws Exception {
        assumeSecureStreams();
        Files.write(directory.resolve("data.bin"), words(1, 2));
        var weight = external("weight", OnnxTensor.FLOAT32, "data.bin", 1);
        reject(weight, "data.bin", "do not match the tensor descriptor");
        reject(weight.clone().addExternalData(entry("length", "8")), "data.bin", "length does not match");
        for (String offset : List.of("5", "9223372036854775807")) {
            reject(weight.clone().addExternalData(entry("offset", offset)).addExternalData(entry("length", "4")),
                    "data.bin", "range exceeds the sidecar size");
        }
        for (String offset : List.of("+4", "-1", "9223372036854775808")) {
            reject(weight.clone().addExternalData(entry("offset", offset)), "data.bin", "invalid nonnegative decimal offset");
        }
        reject(external("weight", OnnxTensor.FLOAT32, "missing.bin", 1), "missing.bin");
        Files.createDirectory(directory.resolve("not-a-file"));
        reject(external("weight", OnnxTensor.FLOAT32, "not-a-file", 1), "not-a-file", "not a regular file");
    }

    @Test void rejectsDuplicateUnknownAndContradictoryPayloads() throws Exception {
        var weight = external("weight", OnnxTensor.FLOAT32, "data.bin", 1);
        reject(weight.clone().addExternalData(entry("location", "other.bin")), "data.bin", "duplicate external_data key location");
        for (String key : List.of("basepath", "unknown"))
            reject(weight.clone().addExternalData(entry(key, "other.bin")), "data.bin", "unsupported external_data key " + key);
        reject(weight.clone().addExternalData(entry("checksum", "x".repeat(40))), "data.bin", "invalid SHA-1 checksum");
        reject(weight.clone().clearExternalData(), "missing location");
        reject(weight.clone().setRawData(ByteString.EMPTY), "data.bin", "contradict external data");
        reject(weight.clone().addFloatData(1), "data.bin", "contradict external data");
        var field = UnknownFieldSet.Field.newBuilder().addVarint(1).build();
        reject(weight.clone().setUnknownFields(UnknownFieldSet.newBuilder().addField(99, field).build()),
                "data.bin", "contradict external data");
        reject(weight.clone().clearDataLocation(), "External or segmented initializers are unsupported");
    }

    @Test void rejectsAbsoluteAndTraversalLocations() throws Exception {
        var outside = Files.write(directory.resolve("outside.bin"), words(1));
        var modelFile = Files.createDirectory(directory.resolve("models")).resolve("model.onnx");
        for (String location : List.of(outside.toString(), "C:/outside.bin", "../outside.bin", "nested/../../outside.bin", "./data.bin")) {
            var failure = assertThrows(IOException.class, () -> Onnx.read(write(modelFile,
                    single(external("weight", OnnxTensor.FLOAT32, location, 1)))));
            assertTrue(failure.getMessage().contains("weight (" + location + ")"), failure::getMessage);
            assertTrue(failure.getMessage().contains("location must"), failure::getMessage);
        }
    }

    @Test void rejectsSymlinkFilesAndIntermediateDirectories() throws Exception {
        assumeSecureStreams();
        var outside = Files.createDirectory(directory.resolve("outside"));
        var weights = Files.write(outside.resolve("real.bin"), words(1));
        var modelDir = Files.createDirectory(directory.resolve("models"));
        Files.createSymbolicLink(modelDir.resolve("file-link"), weights);
        Files.createSymbolicLink(modelDir.resolve("dir-link"), outside);
        for (String location : List.of("file-link", "dir-link/real.bin")) {
            var failure = assertThrows(IOException.class, () -> Onnx.read(write(modelDir.resolve("model.onnx"),
                    single(external("weight", OnnxTensor.FLOAT32, location, 1)))));
            assertTrue(failure.getMessage().contains("weight (" + location + ")"), failure::getMessage);
        }
    }

    @Test void embeddedModelsStillWorkOnFilesystemsWithoutSecureStreams() throws Exception {
        try (var zip = FileSystems.newFileSystem(directory.resolve("filesystem.zip"), Map.of("create", "true"))) {
            var model = zip.getPath("/model.onnx");
            var weight = external("weight", OnnxTensor.FLOAT32, "data.bin", 1);
            var embedded = weight.clone().clearDataLocation().clearExternalData().addFloatData(3);
            var artifact = Onnx.read(write(model, single(embedded)));
            assertStateBits(artifact, 0, Float.floatToRawIntBits(3));
            Files.write(zip.getPath("/data.bin"), words(1));
            var failure = assertThrows(IOException.class, () -> Onnx.read(write(model, single(weight))));
            assertTrue(failure.getMessage().contains("secure directory streams are unavailable"), failure::getMessage);
        }
    }

    @Test void modelAndSidecarUseTheSamePinnedDirectory() throws Exception {
        assumeSecureStreams();
        var modelDir = Files.createDirectory(directory.resolve("models")).toRealPath();
        var file = Files.write(modelDir.resolve("model.onnx"), new byte[]{17});
        Files.write(modelDir.resolve("data.bin"), words(19));
        try (var external = new OnnxExternalData(modelDir); var channel = external.openModel(file.getFileName())) {
            Files.move(modelDir, directory.resolve("original"));
            Files.write(Files.createDirectory(modelDir).resolve("data.bin"), words(23));
            var modelByte = ByteBuffer.allocate(1);
            assertEquals(1, channel.read(modelByte));
            assertEquals(17, modelByte.get(0));
            var tensor = external("weight", OnnxTensor.FLOAT32, "data.bin", 1).build();
            var data = external.slice(tensor, Integer.BYTES).read(OnnxTensor.FLOAT32, Integer.BYTES);
            assertEquals(19, ByteBuffer.wrap(data).order(ByteOrder.nativeOrder()).getInt());
        }
    }

    @Test void capturesBranchInitializersAndTensorAttributesAndFoldsExternalShapeMetadata() throws Exception {
        assumeSecureStreams();
        Files.write(directory.resolve("branch.bin"), words(0x3f800000, 0x40000000, 0x40400000, 0x40800000));
        var metadata = ByteBuffer.allocate(10).order(ByteOrder.LITTLE_ENDIAN).putLong(2).putShort((short) 0x8000).array();
        Files.write(directory.resolve("meta.bin"), metadata);
        var thenBranch = GraphProto.newBuilder().setName("yes")
                .addInitializer(external("bias", OnnxTensor.FLOAT32, "branch.bin", 2).addExternalData(entry("length", "8")))
                .addNode(node("Add", "biased", "x", "bias")).addOutput(port("biased", OnnxTensor.FLOAT32, 2));
        var elseBranch = GraphProto.newBuilder().setName("no")
                .addNode(node("Constant", "fallback").setName("fallback_constant")
                        .addAttribute(value(external("", OnnxTensor.FLOAT32, "branch.bin", 2).addExternalData(entry("offset", "8")))))
                .addOutput(port("fallback", OnnxTensor.FLOAT32, 2));
        var graph = GraphProto.newBuilder().setName("external_branches")
                .addInput(port("condition", OnnxTensor.BOOL)).addInput(port("x", OnnxTensor.FLOAT32, 2))
                .addInitializer(external("dims", OnnxTensor.INT64, "meta.bin", 1).addExternalData(entry("length", "8")))
                .addNode(node("If", "picked", "condition").setName("pick_branch")
                        .addAttribute(branch("then_branch", thenBranch)).addAttribute(branch("else_branch", elseBranch)))
                .addNode(node("ConstantOfShape", "filled", "dims")
                        .addAttribute(value(external("", OnnxTensor.FLOAT16, "meta.bin", 1).addExternalData(entry("offset", "8")))))
                .addOutput(port("picked", OnnxTensor.FLOAT32, 2)).addOutput(port("filled", OnnxTensor.FLOAT16, 2));
        var path = write(directory.resolve("model.onnx"), graph);
        var artifact = Onnx.read(path);
        assertEquals(2, artifact.state().schema().entries().size());
        assertStateBits(artifact, 0, 0x3f800000, 0x40000000);
        assertStateBits(artifact, 1, 0x40400000, 0x40800000);
        Files.delete(directory.resolve("branch.bin"));
        var failure = assertThrows(IOException.class, () -> Onnx.read(path));
        assertTrue(failure.getMessage().contains("pick_branch") && failure.getMessage().contains("then_branch"), failure::getMessage);
        assertTrue(failure.getMessage().contains("bias (branch.bin)"), failure::getMessage);
        Files.delete(directory.resolve("meta.bin"));

        var shape = Shape.of(2);
        var input = HostValue.floats(shape, 10, 20);
        var predicate = OnnxTensor.BOOL.descriptor(Shape.scalar());
        var fillType = OnnxTensor.FLOAT16.descriptor(shape);
        var fillBits = ByteBuffer.allocate(2 * Short.BYTES).order(ByteOrder.nativeOrder())
                .putShort((short) 0x8000).putShort((short) 0x8000).array();
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(artifact).compileInference()) {
                for (boolean then : new boolean[]{true, false}) {
                    var outputs = session.run(List.of(HostValue.copyOf(predicate, new byte[]{(byte) (then ? 1 : 0)}), input));
                    assertArrayEquals(then ? new float[]{11, 22} : new float[]{3, 4}, outputs.getFirst().toFloatArray(), backend);
                    assertEquals(fillType, outputs.get(1).descriptor(), backend);
                    assertArrayEquals(fillBits, outputs.get(1).toByteArray(), backend);
                }
            }
        }
    }

    @Test void readsSplitMetadataBeyondTheGenericShapeVectorLimit() throws Exception {
        assumeSecureStreams();
        int count = 33;
        var raw = ByteBuffer.allocate(count * Long.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < count; i++) raw.putLong(1);
        Files.write(directory.resolve("lengths.bin"), raw.array());
        var graph = GraphProto.newBuilder().setName("split").addInput(port("x", OnnxTensor.FLOAT32, count))
                .addInitializer(external("lengths", OnnxTensor.INT64, "lengths.bin", count));
        var split = NodeProto.newBuilder().setOpType("Split").addInput("x").addInput("lengths");
        for (int i = 0; i < count; i++) {
            split.addOutput("out" + i);
            graph.addOutput(port("out" + i, OnnxTensor.FLOAT32, 1));
        }
        var artifact = Onnx.read(write(directory.resolve("model.onnx"), graph.addNode(split)));
        assertEquals(count, artifact.program().outputNames().size());
        assertTrue(artifact.state().schema().entries().isEmpty());
    }

    @Test void rejectsOversizedMetadataBeforeAccessingItsSidecar() throws Exception {
        var graph = GraphProto.newBuilder().setName("oversized_top_k").addInput(port("x", OnnxTensor.FLOAT32, 2))
                .addInitializer(external("k", OnnxTensor.INT64, "not-present.bin", 3_000_000))
                .addNode(node("TopK", "values", "x", "k").addOutput("indices"))
                .addOutput(port("values", OnnxTensor.FLOAT32, 1)).addOutput(port("indices", OnnxTensor.INT64, 1));
        var path = write(directory.resolve("model.onnx"), graph);
        var failure = assertThrows(IOException.class, () -> Onnx.read(path));
        assertTrue(failure.getMessage().contains("TopK requires a constant rank-one integer parameter: k"), failure::getMessage);
    }

    @Test void rejectsWeightAndAggregateLimitsBeforeAccessingTheirSidecar() throws Exception {
        long lanes = Onnx.MAX_WEIGHT_BYTES / Float.BYTES;
        var graph = GraphProto.newBuilder().setName("sum_limits").addInput(port("x", OnnxTensor.FLOAT32, 1))
                .addNode(node("Identity", "y", "x")).addOutput(port("y", OnnxTensor.FLOAT32, 1));
        var weight = external("oversized", OnnxTensor.FLOAT32, "not-present.bin", lanes + 1);
        var path = directory.resolve("model.onnx");
        var failure = assertThrows(IOException.class, () -> Onnx.read(write(path, graph.clone().addInitializer(weight))));
        assertTrue(failure.getMessage().contains("256 MiB weight limit: oversized"), failure::getMessage);
        for (int i = 0; i < 5; i++) graph.addInitializer(external("slice" + i, OnnxTensor.FLOAT32, "not-present.bin", lanes));
        failure = assertThrows(IOException.class, () -> Onnx.read(write(path, graph)));
        assertTrue(failure.getMessage().contains("1 GiB aggregate weight limit at tensor: slice4"), failure::getMessage);
    }

    @Test void rejectsOversizedProtobufAndDensePortsAsSeparateLimits() throws Exception {
        var largeProtobuf = directory.resolve("too-large.onnx");
        try (var channel = FileChannel.open(largeProtobuf, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE)) {
            channel.position(Onnx.MAX_BYTES).write(ByteBuffer.wrap(new byte[]{0}));
        }
        var protobufFailure = assertThrows(IOException.class, () -> Onnx.read(largeProtobuf));
        assertTrue(protobufFailure.getMessage().contains("ONNX protobuf exceeds the 16 MiB limit"), protobufFailure::getMessage);
        assertTrue(protobufFailure.getMessage().contains("too-large.onnx"), protobufFailure::getMessage);

        long tooManyLanes = (Integer.MAX_VALUE - 8L) / Float.BYTES + 1;
        var graph = GraphProto.newBuilder().setName("dense_port_limit")
                .addInput(port("x", OnnxTensor.FLOAT32, tooManyLanes))
                .addOutput(port("y", OnnxTensor.FLOAT32, tooManyLanes))
                .addNode(node("Identity", "y", "x"));
        var denseFailure = assertThrows(IOException.class, () -> Onnx.read(write(directory.resolve("port.onnx"), graph)));
        assertTrue(denseFailure.getMessage().contains("Known tensor extents exceed the dense value limit"), denseFailure::getMessage);
    }

    private void assumeSecureStreams() throws IOException {
        try (var root = Files.newDirectoryStream(directory.toRealPath().getRoot())) {
            assumeTrue(root instanceof SecureDirectoryStream<?>);
        }
    }

    private void reject(TensorProto.Builder tensor, String... text) {
        var failure = assertThrows(IOException.class, () -> Onnx.read(write(directory.resolve("model.onnx"), single(tensor))));
        assertTrue(failure.getMessage().contains("weight"), failure::getMessage);
        var diagnosed = assertThrows(IOException.class,
                () -> Onnx.readWithBatchDiagnostics(directory.resolve("model.onnx"), false));
        assertEquals(failure.getMessage(), diagnosed.getMessage());
        for (String part : text) assertTrue(failure.getMessage().contains(part), failure::getMessage);
    }

    private static void assertStateBits(ModelArtifact artifact, int index, int... bits) {
        var entry = artifact.state().schema().entries().get(index);
        var data = artifact.state().data(entry.name());
        assertEquals((long) bits.length * Integer.BYTES, data.byteSize());
        for (int i = 0; i < bits.length; i++) assertEquals(bits[i], data.getAtIndex(ValueLayout.JAVA_INT_UNALIGNED, i));
    }

    private static GraphProto.Builder single(TensorProto.Builder tensor) {
        return GraphProto.newBuilder().setName("single").addInitializer(tensor)
                .addOutput(port(tensor.getName(), OnnxTensor.FLOAT32, 1));
    }

    private static Path write(Path path, GraphProto.Builder graph) throws IOException {
        return Files.write(path, ModelProto.newBuilder().setIrVersion(8)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).setGraph(graph).build().toByteArray());
    }

    private static TensorProto.Builder external(String name, OnnxTensor dtype, String location, long... dimensions) {
        var tensor = TensorProto.newBuilder().setName(name).setDataType(dtype.number)
                .setDataLocation(TensorProto.DataLocation.EXTERNAL).addExternalData(entry("location", location));
        for (long dimension : dimensions) tensor.addDims(dimension);
        return tensor;
    }

    private static StringStringEntryProto.Builder entry(String key, String value) {
        return StringStringEntryProto.newBuilder().setKey(key).setValue(value);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor dtype, long... dimensions) {
        var port = ValueInfoProto.newBuilder().setName(name);
        var shape = port.getTypeBuilder().getTensorTypeBuilder().setElemType(dtype.number).getShapeBuilder();
        for (long dimension : dimensions) shape.addDimBuilder().setDimValue(dimension);
        return port;
    }

    private static NodeProto.Builder node(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(output).addAllInput(List.of(inputs));
    }

    private static AttributeProto.Builder value(TensorProto.Builder tensor) {
        return AttributeProto.newBuilder().setName("value").setType(AttributeProto.AttributeType.TENSOR).setT(tensor);
    }

    private static AttributeProto.Builder branch(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.GRAPH).setG(graph);
    }

    private static byte[] words(int... words) {
        var data = ByteBuffer.allocate(words.length * Integer.BYTES).order(ByteOrder.LITTLE_ENDIAN);
        for (int word : words) data.putInt(word);
        return data.array();
    }

    private static String sha1(byte[] data) throws Exception {
        return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-1").digest(data));
    }
}
