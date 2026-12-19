package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.CollectionAdjoints;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxMapAdjointOps.DOMAIN;
import static io.github.pho001.synaptik.extensions.onnx.OnnxMapAdjointOps.VERSION;

/** ONNX extension operators for dense sequence data, layout metadata and cotangents. */
final class OnnxSequenceAdjointOps {
    private OnnxSequenceAdjointOps() {}

    static boolean matches(NodeProto node) {
        return DOMAIN.equals(node.getDomain()) && switch (node.getOpType()) {
            case "SequencePack", "SequenceAddresses", "SequenceUnpackGradient", "SequenceLayout" -> true;
            default -> false;
        };
    }

    static ValueOperation read(NodeProto node, long opset, List<ValueType> inputs, Map<String, ValueType> declared) {
        require(matches(node) && opset == VERSION, "Unsupported Synaptik sequence adjoint operator or opset");
        String name = node.getOpType();
        int arity = name.equals("SequencePack") || name.equals("SequenceLayout") ? 1 : 2;
        require(inputs.size() == arity && node.getInputCount() == arity && node.getInputList().stream().noneMatch(String::isEmpty)
                        && inputs.getFirst() instanceof ValueType.Sequence,
                name + " requires a sequence and the expected number of inputs");
        int resultArity = name.equals("SequenceLayout") ? 3 : 1;
        require(node.getOutputCount() == resultArity && node.getOutputList().stream().noneMatch(String::isEmpty),
                name + " requires " + resultArity + " named outputs");
        require(node.getAttributeCount() == 0, name + " does not accept attributes");
        var sequence = (ValueType.Sequence) inputs.getFirst();
        require(sequence.element() instanceof ValueType.Tensor, name + " requires a sequence of dense tensors");
        String input = node.getInput(0), output = node.getOutput(0);
        var annotation = declared.get(output);
        var step = switch (name) {
            case "SequencePack" -> CollectionAdjoints.packSequence(input, sequence, output);
            case "SequenceLayout" -> CollectionAdjoints.sequenceLayout(input, sequence, node.getOutputList());
            case "SequenceAddresses" -> {
                require(inputs.get(1) != null, "SequenceAddresses requires a scalar INT64 offset");
                yield CollectionAdjoints.sequenceAddresses(input, sequence, new Port(node.getInput(1), inputs.get(1)), output);
            }
            case "SequenceUnpackGradient" -> {
                require(inputs.get(1) instanceof ValueType.Tensor, "SequenceUnpackGradient requires a dense cotangent tensor");
                var shape = annotation instanceof ValueType.Sequence annotated && annotated.element() instanceof ValueType.Tensor tensor
                        ? tensor.descriptor().shape() : Shape.unranked();
                yield CollectionAdjoints.unpackSequence(input, sequence, node.getInput(1), (ValueType.Tensor) inputs.get(1), output, shape);
            }
            default -> throw new AssertionError(name);
        };
        for (var port : step.outputs()) {
            var annotated = declared.get(port.name());
            require(annotated == null || port.type().accepts(annotated),
                    name + " output annotation differs from inferred type: " + port.name());
        }
        return step;
    }

    static NodeProto.Builder write(ValueOperation step, List<String> inputs, List<String> outputs) {
        var name = switch (step.kind()) {
            case SEQUENCE_PACK -> "SequencePack";
            case SEQUENCE_ADDRESSES -> "SequenceAddresses";
            case SEQUENCE_UNPACK_GRADIENT -> "SequenceUnpackGradient";
            case SEQUENCE_LAYOUT -> "SequenceLayout";
            default -> throw new IllegalArgumentException("Not a sequence adjoint: " + step.kind());
        };
        return NodeProto.newBuilder().setDomain(DOMAIN).setOpType(name).addAllInput(inputs).addAllOutput(outputs);
    }
}
