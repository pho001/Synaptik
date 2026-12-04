package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;

import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** ONNX extension operators for transporting floating cotangents through maps. */
final class OnnxMapAdjointOps {
    static final String DOMAIN = "io.github.pho001.synaptik";
    static final int VERSION = 1;

    private OnnxMapAdjointOps() {}

    static boolean matches(NodeProto node) {
        return DOMAIN.equals(node.getDomain()) && switch (node.getOpType()) {
            case "MapPack", "MapProjectionIndices", "MapUnpackGradient" -> true;
            default -> false;
        };
    }

    static ValueOperation read(NodeProto node, long opset, List<ValueType> inputs, Map<String, ValueType> declared) {
        require(matches(node) && opset == VERSION, "Unsupported Synaptik map adjoint operator or opset");
        int arity = node.getOpType().equals("MapUnpackGradient") ? 2 : 1;
        require(inputs.size() == arity && node.getInputCount() == arity && node.getInputList().stream().noneMatch(String::isEmpty)
                        && inputs.getFirst() instanceof ValueType.Associative,
                node.getOpType() + " requires a map and the expected number of inputs");
        require(node.getOutputCount() == 1 && !node.getOutput(0).isEmpty(), node.getOpType() + " requires one named output");
        var map = (ValueType.Associative) inputs.getFirst();
        var input = node.getInput(0);
        var output = node.getOutput(0);
        var step = switch (node.getOpType()) {
            case "MapPack" -> {
                OnnxMl.attributes(node.getOpType(), node, Map.of());
                yield CollectionAdjoints.packMap(input, map, output);
            }
            case "MapProjectionIndices" -> {
                var attrs = OnnxMl.attributes(node.getOpType(), node, Map.of("projection", AttributeType.STRINGS,
                        "indices", AttributeType.INTS));
                var projection = attrs.get("projection");
                require(projection != null && projection.getStringsCount() != 0, "MapProjectionIndices requires a projection");
                require(projection.getStringsList().stream().allMatch(ByteString::isValidUtf8), "Invalid UTF-8 in map projection");
                var text = projection.getStringsList().stream().map(ByteString::toStringUtf8).toList();
                var numbers = attrs.get("indices");
                var ints = numbers == null ? List.<Long>of() : numbers.getIntsList();
                yield CollectionAdjoints.projectionIndices(input, map, output, ints, text);
            }
            case "MapUnpackGradient" -> {
                OnnxMl.attributes(node.getOpType(), node, Map.of());
                require(inputs.get(1) instanceof ValueType.Tensor, "MapUnpackGradient requires a dense cotangent tensor");
                yield CollectionAdjoints.unpackMap(input, map, node.getInput(1), (ValueType.Tensor) inputs.get(1), output);
            }
            default -> throw new AssertionError(node.getOpType());
        };
        var annotation = declared.get(output);
        require(annotation == null || step.outputs().getFirst().type().accepts(annotation),
                node.getOpType() + " output annotation differs from inferred type: " + output);
        return step;
    }

    static NodeProto.Builder write(ValueOperation step, List<String> inputs, List<String> outputs) {
        var name = switch (step.kind()) {
            case MAP_PACK -> "MapPack";
            case MAP_PROJECTION_INDICES -> "MapProjectionIndices";
            case MAP_UNPACK_GRADIENT -> "MapUnpackGradient";
            default -> throw new IllegalArgumentException("Not a map adjoint: " + step.kind());
        };
        var node = NodeProto.newBuilder().setDomain(DOMAIN).setOpType(name).addAllInput(inputs).addAllOutput(outputs);
        if (step.kind() == ValueKind.MAP_PROJECTION_INDICES) {
            var projection = AttributeProto.newBuilder().setName("projection").setType(AttributeType.STRINGS);
            for (var word : step.text()) projection.addStrings(ByteString.copyFromUtf8(word));
            node.addAttribute(projection);
            if (!step.integers().isEmpty()) node.addAttribute(AttributeProto.newBuilder().setName("indices")
                    .setType(AttributeType.INTS).addAllInts(step.integers()));
        }
        return node;
    }
}
