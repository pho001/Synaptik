package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueUpdateOps;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.PadMode;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Consumer;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** ONNX slicing, padding and updates for host-only string and complex tensors. */
final class OnnxNativeUpdates {
    private static final int SPLIT_EQUAL = 0, SPLIT_INPUT = 1, SPLIT_COUNT = 2, SPLIT_ATTRIBUTE = 3;
    private static final int PAD_VALUE = 1, PAD_AXES = 2;

    private OnnxNativeUpdates() {}

    static boolean possible(NodeProto node) { return kind(node) != null; }

    static boolean matches(NodeProto node, long opset, List<ValueType> inputs) {
        var kind = kind(node);
        if (kind == null) return false;
        int data = kind == ValueKind.VALUE_ONE_HOT ? 2 : 0;
        return inputs.size() > data && (inputs.get(data) instanceof ValueType.Text || inputs.get(data) instanceof ValueType.Complex);
    }

    static ValueOperation read(NodeProto node, long opset, List<ValueType> inputs, Map<String, ValueType> annotations) {
        var kind = kind(node);
        String operation = node.getOpType();
        require(matches(node, opset, inputs), operation + " requires string or complex data");
        int earliest = operation.equals("Scatter") ? 9 : earliest(kind);
        require(opset >= earliest, operation + " requires opset " + earliest + " for native string or complex tensors");
        int n = inputs.size();
        int outputs = node.getOutputCount();
        require(outputs >= 1 && (kind == ValueKind.VALUE_SPLIT || outputs == 1)
                        && node.getOutputList().stream().noneMatch(String::isEmpty),
                operation + " has invalid output arity or an unnamed output");
        var result = switch (kind) {
            case VALUE_SPLIT -> {
                require(n <= (opset < 13 ? 1 : 2), "Split has invalid input arity");
                var attrs = attributes(node, opset < 13 ? Map.of("axis", AttributeType.INT, "split", AttributeType.INTS)
                        : opset >= 18 ? Map.of("axis", AttributeType.INT, "num_outputs", AttributeType.INT)
                        : Map.of("axis", AttributeType.INT));
                var data = input(node, inputs, 0);
                long axis = integer(attrs, "axis", 0);
                var lengths = attrs.get("split");
                var count = attrs.get("num_outputs");
                var names = node.getOutputList();
                if (lengths != null) yield ValueUpdateOps.split(data, lengths.getIntsList(), axis, names);
                if (present(inputs, 1)) {
                    require(count == null, "Split cannot specify both lengths and num_outputs");
                    yield ValueUpdateOps.split(data, input(node, inputs, 1), axis, names);
                }
                require(opset < 18 || count != null && count.getI() == outputs, "Split num_outputs must match the named outputs");
                yield ValueUpdateOps.split(data, axis, opset >= 18, names);
            }
            case VALUE_PAD -> {
                require(n >= 2 && n <= (opset >= 18 ? 4 : 3) && present(inputs, 1), "Pad requires data and pads inputs");
                var attrs = attributes(node, Map.of("mode", AttributeType.STRING));
                var mode = switch (string(attrs, "mode", "constant")) {
                    case "constant" -> PadMode.CONSTANT;
                    case "edge" -> PadMode.EDGE;
                    case "reflect" -> PadMode.REFLECT;
                    case "wrap" -> {
                        require(opset >= 19, "Pad wrap mode requires opset 19");
                        yield PadMode.WRAP;
                    }
                    default -> throw new IllegalArgumentException("Unsupported Pad mode");
                };
                yield ValueUpdateOps.pad(input(node, inputs, 0), input(node, inputs, 1),
                        optionalInput(node, inputs, 2), optionalInput(node, inputs, 3), mode, node.getOutput(0));
            }
            case VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND -> {
                boolean elements = kind == ValueKind.VALUE_SCATTER_ELEMENTS;
                require(n == 3 && present(inputs, 1) && present(inputs, 2), operation + " requires data, indices and updates");
                boolean reductions = opset >= 16 && !operation.equals("Scatter");
                var schema = elements ? reductions ? Map.of("axis", AttributeType.INT, "reduction", AttributeType.STRING)
                        : Map.of("axis", AttributeType.INT)
                        : reductions ? Map.of("reduction", AttributeType.STRING) : Map.<String, AttributeType>of();
                var attrs = attributes(node, schema);
                String token = string(attrs, "reduction", "none");
                var reduction = switch (token) {
                    case "none" -> ScatterReduction.NONE;
                    case "add" -> ScatterReduction.ADD;
                    case "mul" -> ScatterReduction.MUL;
                    case "min", "max" -> {
                        require(opset >= 18, operation + " reduction '" + token + "' requires opset 18");
                        yield token.equals("min") ? ScatterReduction.MIN : ScatterReduction.MAX;
                    }
                    default -> throw new IllegalArgumentException("Unsupported " + operation + " reduction: " + token);
                };
                var data = input(node, inputs, 0);
                var indices = input(node, inputs, 1);
                var updates = input(node, inputs, 2);
                yield elements ? ValueUpdateOps.scatterElements(data, indices, updates, integer(attrs, "axis", 0), reduction, node.getOutput(0))
                        : ValueUpdateOps.scatterND(data, indices, updates, reduction, node.getOutput(0));
            }
            case VALUE_TRILU -> {
                require(n <= 2, "Trilu has invalid input arity");
                var attrs = attributes(node, Map.of("upper", AttributeType.INT));
                long upper = integer(attrs, "upper", 1);
                require(upper == 0 || upper == 1, "Trilu upper must be 0 or 1");
                yield ValueUpdateOps.triangular(input(node, inputs, 0), optionalInput(node, inputs, 1), upper == 1, node.getOutput(0));
            }
            case VALUE_ONE_HOT -> {
                require(n == 3 && present(inputs, 0) && present(inputs, 1), "OneHot requires indices, depth and values");
                var attrs = attributes(node, Map.of("axis", AttributeType.INT));
                yield ValueUpdateOps.oneHot(input(node, inputs, 0), input(node, inputs, 1), input(node, inputs, 2),
                        integer(attrs, "axis", -1), node.getOutput(0));
            }
            default -> throw new IllegalArgumentException("Not a native ONNX update: " + operation);
        };
        List<Port> declared = null;
        for (int i = 0; i < outputs; i++) {
            var inferred = result.outputs().get(i);
            var type = annotations.get(inferred.name());
            if (type == null) continue;
            require(inferred.type().accepts(type), operation + " output annotation differs from inferred type: " + inferred.name());
            if (declared == null) declared = new ArrayList<>(result.outputs());
            declared.set(i, new Port(inferred.name(), type));
        }
        return declared == null ? result : new ValueOperation(kind, result.inputs(), declared, result.integers(), result.text());
    }

    static int minimumOpset(ValueOperation step) {
        return switch (step.kind()) {
            case VALUE_SPLIT -> step.integers().get(1) == SPLIT_INPUT || step.integers().get(1) == SPLIT_ATTRIBUTE ? 13 : 18;
            case VALUE_PAD -> step.text().getFirst().equals("wrap") ? 19
                    : (step.integers().getFirst() & PAD_AXES) != 0 ? 18 : 13;
            case VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND -> switch (step.text().getFirst()) {
                case "none" -> 11;
                case "min", "max" -> 18;
                default -> 16;
            };
            default -> earliest(step.kind());
        };
    }

    static NodeProto.Builder write(ValueOperation step, List<String> inputs, List<String> outputs,
                                   Supplier<String> fresh, Consumer<TensorProto> initializer) {
        var node = NodeProto.newBuilder().addAllOutput(outputs);
        var parameters = step.integers();
        if (step.kind() == ValueKind.VALUE_PAD) {
            node.addInput(inputs.getFirst()).addInput(inputs.get(1));
            long mask = parameters.getFirst();
            if ((mask & PAD_VALUE) != 0) node.addInput(inputs.get(2));
            if ((mask & PAD_AXES) != 0) {
                if ((mask & PAD_VALUE) == 0) node.addInput("");
                node.addInput(inputs.getLast());
            }
        } else {
            node.addAllInput(inputs);
        }
        String operation = switch (step.kind()) {
            case VALUE_SPLIT -> {
                node.addAttribute(OnnxExport.integer("axis", parameters.getFirst()));
                int form = Math.toIntExact(parameters.get(1));
                if (form == SPLIT_EQUAL || form == SPLIT_COUNT) {
                    node.addAttribute(OnnxExport.integer("num_outputs", outputs.size()));
                } else if (form == SPLIT_ATTRIBUTE) {
                    var name = fresh.get();
                    var lengths = parameters.subList(2, parameters.size());
                    initializer.accept(TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number)
                            .addDims(lengths.size()).addAllInt64Data(lengths).build());
                    node.addInput(name);
                }
                yield "Split";
            }
            case VALUE_PAD -> {
                node.addAttribute(stringAttribute("mode", step.text().getFirst()));
                yield "Pad";
            }
            case VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND -> {
                boolean elements = step.kind() == ValueKind.VALUE_SCATTER_ELEMENTS;
                if (elements) node.addAttribute(OnnxExport.integer("axis", parameters.getFirst()));
                var reduction = step.text().getFirst();
                if (!reduction.equals("none")) node.addAttribute(stringAttribute("reduction", reduction));
                yield elements ? "ScatterElements" : "ScatterND";
            }
            case VALUE_TRILU -> {
                node.addAttribute(OnnxExport.integer("upper", parameters.getFirst()));
                yield "Trilu";
            }
            case VALUE_ONE_HOT -> {
                node.addAttribute(OnnxExport.integer("axis", parameters.getFirst()));
                yield "OneHot";
            }
            default -> throw new IllegalArgumentException("Not a native ONNX update: " + step.kind());
        };
        return node.setOpType(operation);
    }

    private static ValueKind kind(NodeProto node) {
        if (!node.getDomain().isEmpty() && !node.getDomain().equals("ai.onnx")) return null;
        return switch (node.getOpType()) {
            case "Split" -> ValueKind.VALUE_SPLIT;
            case "Pad" -> ValueKind.VALUE_PAD;
            case "Scatter", "ScatterElements" -> ValueKind.VALUE_SCATTER_ELEMENTS;
            case "ScatterND" -> ValueKind.VALUE_SCATTER_ND;
            case "Trilu" -> ValueKind.VALUE_TRILU;
            case "OneHot" -> ValueKind.VALUE_ONE_HOT;
            default -> null;
        };
    }

    private static int earliest(ValueKind kind) {
        return switch (kind) {
            case VALUE_SPLIT -> 2;
            case VALUE_SCATTER_ELEMENTS, VALUE_SCATTER_ND, VALUE_ONE_HOT -> 11;
            case VALUE_PAD -> 13;
            case VALUE_TRILU -> 14;
            default -> throw new IllegalArgumentException("Not a native ONNX update: " + kind);
        };
    }

    private static Port input(NodeProto node, List<ValueType> inputs, int position) {
        return new Port(node.getInput(position), inputs.get(position));
    }

    private static Optional<Port> optionalInput(NodeProto node, List<ValueType> inputs, int position) {
        return present(inputs, position) ? Optional.of(input(node, inputs, position)) : Optional.empty();
    }

    private static boolean present(List<ValueType> inputs, int i) { return i < inputs.size() && inputs.get(i) != null; }

    private static Map<String, AttributeProto> attributes(NodeProto node, Map<String, AttributeType> schema) {
        return OnnxMl.attributes(node.getOpType(), node, schema);
    }

    private static long integer(Map<String, AttributeProto> attrs, String name, long fallback) {
        var attr = attrs.get(name);
        return attr == null ? fallback : attr.getI();
    }

    private static String string(Map<String, AttributeProto> attrs, String name, String fallback) {
        var attr = attrs.get(name);
        return attr == null ? fallback : attr.getS().toStringUtf8();
    }

    private static AttributeProto.Builder stringAttribute(String name, String value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.STRING).setS(ByteString.copyFromUtf8(value));
    }
}
