package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import com.google.protobuf.CodedInputStream;
import com.google.protobuf.Message;
import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;

/** Editable ONNX source carried with a native artifact that can execute independently. */
final class EmbeddedOnnx {
    private static final String KEY = "io.github.pho001.synaptik.workbench.onnx.v1.";
    private static final ArtifactLimits LIMITS = ArtifactLimits.defaults();
    private static final int CHUNK_CHARS = LIMITS.maxStringBytes();
    private static final int MAX_BYTES = Math.min(Onnx.MAX_BYTES, (int) (LIMITS.maxTotalStringBytes() / 4 * 3));

    private EmbeddedOnnx() {}

    static ModelArtifact attach(ModelArtifact nativeModel, ModelProto wire) throws IOException {
        int size = wire.getSerializedSize();
        if (size > MAX_BYTES) throw tooLarge();
        var metadata = nativeModel.program().metadata().orElseGet(() -> new ModelMetadata(
                wire.getGraph().getName(), "", "", "", 0, "", Map.of(), "", Map.of()));
        var properties = new LinkedHashMap<>(metadata.properties());
        properties.keySet().removeIf(EmbeddedOnnx::isContainerProperty);
        var source = Base64.getEncoder().encodeToString(wire.toByteArray());
        properties.put(KEY + "size", Integer.toString(size));
        for (int start = 0, index = 0; start < source.length(); start += CHUNK_CHARS, index++) {
            properties.put(KEY + index, source.substring(start, Math.min(start + CHUNK_CHARS, source.length())));
        }
        var description = new ModelMetadata(metadata.graphName(), metadata.producerName(), metadata.producerVersion(),
                metadata.sourceDomain(), metadata.sourceVersion(), metadata.document(), properties,
                metadata.graphDocument(), metadata.graphProperties());
        return new ModelArtifact(nativeModel.program().withMetadata(description), nativeModel.state(), nativeModel.storedValues());
    }

    static Optional<ModelProto> read(ModelArtifact artifact) throws IOException {
        var properties = artifact.program().metadata().map(ModelMetadata::properties).orElseGet(Map::of);
        var length = properties.get(KEY + "size");
        if (length == null) return Optional.empty();
        try {
            int size = Integer.parseInt(length);
            if (size <= 0 || size > MAX_BYTES) throw new IOException("Invalid embedded ONNX source size.");
            int encodedLength = 4 * Math.ceilDiv(size, 3);
            var encoded = new StringBuilder(encodedLength);
            for (int remaining = encodedLength, i = 0; remaining > 0; remaining -= CHUNK_CHARS, i++) {
                var part = properties.get(KEY + i);
                if (part == null || part.length() != Math.min(CHUNK_CHARS, remaining))
                    throw new IOException("Incomplete embedded ONNX source.");
                encoded.append(part);
            }
            var bytes = Base64.getDecoder().decode(encoded.toString());
            if (bytes.length != size) throw new IOException("The embedded ONNX source size is inconsistent.");
            var input = CodedInputStream.newInstance(bytes);
            input.setSizeLimit(MAX_BYTES);
            input.setRecursionLimit(32);
            return Optional.of(ModelProto.parseFrom(input));
        } catch (IllegalArgumentException error) {
            throw new IOException("Invalid embedded ONNX source.", error);
        }
    }

    static boolean isContainerProperty(String key) { return key.startsWith(KEY); }

    static ModelProto inlineWeights(ModelProto original, OnnxExternalData external) throws IOException {
        int size = original.getSerializedSize();
        if (size > MAX_BYTES) throw tooLarge();
        var wire = original.toBuilder();
        inline(wire, external, new int[]{MAX_BYTES - size});
        var result = wire.build();
        if (result.getSerializedSize() > MAX_BYTES) throw tooLarge();
        return result;
    }

    private static void inline(Message.Builder message, OnnxExternalData external, int[] remaining) throws IOException {
        if (message instanceof TensorProto.Builder tensor && tensor.getDataLocation() == TensorProto.DataLocation.EXTERNAL) {
            var source = tensor.build();
            var shape = Shape.of(source.getDimsList().stream().mapToLong(Long::longValue).toArray());
            int bytes;
            if (source.getDataType() == OnnxValueTypes.COMPLEX64 || source.getDataType() == OnnxValueTypes.COMPLEX128) {
                int width = source.getDataType() == OnnxValueTypes.COMPLEX64 ? 2 * Float.BYTES : 2 * Double.BYTES;
                bytes = Math.toIntExact(Math.multiplyExact(shape.elementCount(), width));
            } else {
                var format = OnnxTensor.of(source.getDataType());
                bytes = format.wireBytes(Onnx.tensorBytes(format.descriptor(shape)));
            }
            if (bytes > remaining[0]) throw tooLarge();
            remaining[0] -= bytes;
            tensor.clearExternalData().clearDataLocation().setRawData(ByteString.copyFrom(external.slice(source, bytes).rawData()));
            return;
        }
        for (var field : message.getAllFields().keySet()) {
            if (field.getJavaType() != com.google.protobuf.Descriptors.FieldDescriptor.JavaType.MESSAGE) continue;
            if (field.isRepeated()) {
                for (int i = 0; i < message.getRepeatedFieldCount(field); i++)
                    inline(message.getRepeatedFieldBuilder(field, i), external, remaining);
            } else inline(message.getFieldBuilder(field), external, remaining);
        }
    }

    static void verify(ModelArtifact stored, ModelArtifact embedded) throws IOException {
        if (Artifacts.programFingerprint(stored.program()).equals(Artifacts.programFingerprint(embedded.program()))
                && stored.program().inputNames().equals(embedded.program().inputNames())
                && stored.program().outputNames().equals(embedded.program().outputNames())
                && stored.program().inputDefaults().equals(embedded.program().inputDefaults())
                && stored.state().schema().equals(embedded.state().schema()) && stored.storedValues().equals(embedded.storedValues())) {
            for (var entry : stored.state().schema().entries()) {
                var name = entry.name();
                if (stored.state().data(name).mismatch(embedded.state().data(name)) != -1)
                    throw new IOException("The embedded ONNX source differs from the saved model state for " + name + ".");
            }
            return;
        }
        throw new IOException("The embedded ONNX source differs from the saved model graph.");
    }

    private static IOException tooLarge() {
        return new IOException("The editable ONNX source exceeds the .synmodel metadata budget. Save as .onnx to preserve it.");
    }
}
