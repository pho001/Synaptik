package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.IndexOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static io.github.pho001.synaptik.extensions.onnx.OnnxQuantizedTest.node;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxTensorScatterTypesTest {
    @Test void circularWritesPreserveLogicalLanesAcrossArtifactAndOnnxRoundTrips(@TempDir Path dir) throws Exception {
        // The odd sequence length crosses nibble boundaries when wrapped; the middle two
        // cache lanes must survive unchanged, including NaN payloads or signed zeros.
        var cases = List.of(
                new Lanes(OnnxTensor.FLOAT8E5M2, new long[]{0, 0x7c, 0x7d, 0x80, 1}, new long[]{0xff, 0x80, 0x7e}),
                new Lanes(OnnxTensor.FLOAT8E4M3FN, new long[]{0, 1, 0xff, 0x80, 0x7e}, new long[]{0x7f, 0x80, 0}),
                new Lanes(OnnxTensor.FLOAT8E4M3FNUZ, new long[]{0, 1, 0x80, 0x7f, 2}, new long[]{0xff, 0x80, 0}),
                new Lanes(OnnxTensor.FLOAT8E5M2FNUZ, new long[]{0, 1, 0x80, 0xff, 2}, new long[]{0x7f, 0x80, 0}),
                new Lanes(OnnxTensor.FLOAT8E8M0, new long[]{0, 1, 0xff, 0xfe, 0x7f}, new long[]{0xff, 0, 0xfe}),
                new Lanes(OnnxTensor.FLOAT4E2M1, new long[]{0, 1, 8, 7, 13}, new long[]{15, 8, 0}),
                new Lanes(OnnxTensor.INT4, new long[]{-1, 2, -8, 7, 0}, new long[]{-7, -3, 6}),
                new Lanes(OnnxTensor.UINT4, new long[]{1, 2, 15, 8, 0}, new long[]{14, 9, 7}),
                new Lanes(OnnxTensor.UINT32, new long[]{1, 2, 0xffff_ffffL, 0x8000_0000L, 0},
                        new long[]{0xffff_fffeL, 0x8000_0001L, 7}),
                new Lanes(OnnxTensor.UINT64, new long[]{1, 2, -1, Long.MIN_VALUE, 0},
                        new long[]{-2, Long.MIN_VALUE + 1, 7}));
        var starts = HostValue.longs(Shape.of(1), -1);
        var inputs = new ArrayList<HostValue>();
        var expected = new ArrayList<HostValue>();
        var graph = GraphProto.newBuilder().setName("typed_tensor_scatter")
                .addInput(OnnxExport.valueInfo("starts", OnnxTensor.INT64.descriptor(Shape.of(1))));
        inputs.add(starts);
        for (var lanes : cases) {
            var name = lanes.format().name();
            var cache = value(lanes.format(), lanes.cache());
            var update = value(lanes.format(), lanes.update());
            inputs.add(cache);
            inputs.add(update);
            expected.add(value(lanes.format(), new long[]{lanes.update()[1], lanes.update()[2],
                    lanes.cache()[2], lanes.cache()[3], lanes.update()[0]}));
            graph.addInput(OnnxExport.valueInfo(name + "_cache", lanes.format().descriptor(Shape.of(1, 1, 5))))
                    .addInput(OnnxExport.valueInfo(name + "_update", lanes.format().descriptor(Shape.of(1, 1, 3))))
                    .addOutput(OnnxExport.valueInfo(name, lanes.format().descriptor(Shape.of(1, 1, 5))))
                    .addNode(node("TensorScatter", name, name + "_cache", name + "_update", "starts")
                            .addAttribute(OnnxExport.integer("axis", -1))
                            .addAttribute(AttributeProto.newBuilder().setName("mode")
                                    .setType(AttributeProto.AttributeType.STRING).setS(ByteString.copyFromUtf8("circular"))));
        }
        var source = dir.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(12).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(24)).build().toByteArray());
        var imported = Onnx.read(source);
        var saved = dir.resolve("model.synmodel");
        Artifacts.save(saved, imported);
        var reloaded = Artifacts.loadCurrent(saved);
        var exported = dir.resolve("roundtrip.onnx");
        Onnx.write(exported, reloaded);
        var proto = ModelProto.parseFrom(Files.readAllBytes(exported));
        assertTrue(proto.getOpsetImportList().stream().anyMatch(set -> set.getDomain().isEmpty() && set.getVersion() >= 26));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(imported, reloaded, Onnx.read(exported))) {
                    try (var session = Execution.on(runtime).load(model).compileInference()) {
                        var result = session.run(inputs);
                        assertEquals(expected.size(), result.size());
                        for (int i = 0; i < expected.size(); i++) {
                            assertEquals(expected.get(i).type(), result.get(i).type(), cases.get(i).format().name());
                            assertArrayEquals(expected.get(i).toByteArray(), result.get(i).toByteArray(), cases.get(i).format().name());
                        }
                    }
                }
            }
        }
    }

    @Test void nativeCacheUpdatePreservesLogicalBitsAcrossExtremeStarts(@TempDir Path dir) throws Exception {
        var baseShape = Shape.of(2, 1, 5);
        var updateShape = Shape.of(2, 1, 3);
        var starts = Tensor.input(DataType.INT64, Shape.of(2));
        var inputs = new ArrayList<>(List.of(starts));
        var inputNames = new ArrayList<>(List.of("starts"));
        var args = new ArrayList<HostValue>();
        var outputs = new ArrayList<Tensor>();
        var formats = List.of(OnnxTensor.FLOAT8E5M2, OnnxTensor.FLOAT6E2M3);
        int[][] baseCodes = {{0, 1, 0x7d, 0x80, 0, 3, 0x7f, 0x80, 0, 6}, {0, 1, 32, 63, 2, 5, 32, 0, 62, 6}};
        int[][] patchCodes = {{0x80, 0xff, 5, 7, 0xfe, 0x80}, {32, 17, 0, 7, 41, 32}};
        for (int i = 0; i < formats.size(); i++) {
            var base = Tensor.input(formats.get(i).descriptor(baseShape));
            var patch = Tensor.input(formats.get(i).descriptor(updateShape));
            inputs.add(base);
            inputs.add(patch);
            inputNames.add("base" + i);
            inputNames.add("patch" + i);
            args.add(HostValue.copyOf(base.descriptor(), MemorySegment.ofArray(baseCodes[i])));
            args.add(HostValue.copyOf(patch.descriptor(), MemorySegment.ofArray(patchCodes[i])));
            outputs.add(IndexOps.updateCache(base, patch, Optional.of(starts), -1, true));
            outputs.add(IndexOps.updateCache(base, patch, Optional.empty(), -1, false));
        }
        var state = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), state, Map.of(), Map.of());
        var model = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(inputNames, List.of("wrapped0", "prefix0", "wrapped1", "prefix1")), StateSnapshot.of(state, Map.of()));
        var saved = dir.resolve("native-cache.synmodel");
        Artifacts.save(saved, model);
        var cold = Artifacts.loadCurrent(saved);
        var wire = dir.resolve("native-cache.onnx");
        Onnx.write(wire, cold);
        var restored = Onnx.read(wire);
        for (var backend : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            for (var artifact : List.of(cold, restored)) try (var session = Execution.on(runtime).load(artifact).compileInference()) {
                for (long[] at : new long[][]{{Long.MIN_VALUE, Long.MAX_VALUE - 1}, {-1, 3}}) {
                    var feed = new ArrayList<HostValue>(1 + args.size());
                    feed.add(HostValue.longs(Shape.of(2), at));
                    feed.addAll(args);
                    var results = session.run(feed);
                    for (int i = 0; i < formats.size(); i++) {
                        var wrapped = baseCodes[i].clone();
                        var prefix = baseCodes[i].clone();
                        for (int batch = 0; batch < 2; batch++) {
                            int start = Math.floorMod(at[batch], 5);
                            for (int shift = 0; shift < 3; shift++) {
                                wrapped[batch * 5 + (start + shift) % 5] = patchCodes[i][batch * 3 + shift];
                                prefix[batch * 5 + shift] = patchCodes[i][batch * 3 + shift];
                            }
                        }
                        assertEquals(formats.get(i).descriptor(baseShape), results.get(2 * i).descriptor());
                        assertEquals(formats.get(i).descriptor(baseShape), results.get(2 * i + 1).descriptor());
                        assertArrayEquals(wrapped, results.get(2 * i).toIntArray(), backend);
                        assertArrayEquals(prefix, results.get(2 * i + 1).toIntArray(), backend);
                    }
                }
            }
        }
        OnnxConformance.checkNativeExport(wire, "native-encoded-cache-update");
    }

    private static HostValue value(OnnxTensor format, long[] lanes) {
        var descriptor = format.descriptor(Shape.of(1, 1, lanes.length));
        return HostValue.copyOf(descriptor, format.type == DataType.INT64 ? MemorySegment.ofArray(lanes)
                : MemorySegment.ofArray(Arrays.stream(lanes).mapToInt(Math::toIntExact).toArray()));
    }

    private record Lanes(OnnxTensor format, long[] cache, long[] update) {}
}
