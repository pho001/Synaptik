package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.StructuredOps;
import io.github.pho001.synaptik.artifact.ValueImageOps;
import io.github.pho001.synaptik.artifact.ValueLayoutOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueUpdateOps;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.Consumer;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** Standard-schema layout operators over complex and string tensors, without provider lowering. */
final class OnnxComplexOps {
    private static final int MAX_RANK = 32;

    private OnnxComplexOps() {}

    static boolean possible(NodeProto node) { return kind(node) != null; }

    static boolean matches(NodeProto node, long opset, List<ValueType> inputs) {
        var kind = kind(node);
        return kind != null && (kind == ValueKind.VALUE_WHERE
                ? inputs.size() > 1 && nativeType(inputs.get(1)) || inputs.size() > 2 && nativeType(inputs.get(2))
                : !inputs.isEmpty() && nativeType(inputs.getFirst()));
    }

    static ValueOperation read(NodeProto node, long opset, List<ValueType> inputs, Map<String, ValueType> annotations) {
        var kind = kind(node);
        String operation = node.getOpType();
        require(kind != null, "Not a native layout operator: " + operation);
        require(node.getOutputCount() == 1 && !node.getOutput(0).isEmpty(), operation + " requires one named output");
        require(opset >= earliest(kind), operation + " does not admit complex or string tensors before opset " + earliest(kind));
        int min = switch (kind) {
            case VALUE_WHERE -> 3;
            case COMPLEX_COL2IM -> 3;
            case VALUE_RESHAPE, VALUE_GATHER, VALUE_EXPAND, VALUE_CENTER_CROP_PAD, VALUE_TENSOR_SCATTER -> 2;
            case VALUE_UNSQUEEZE -> opset >= 13 ? 2 : 1;
            default -> 1;
        };
        int max = switch (kind) {
            case VALUE_TENSOR_SCATTER -> 3;
            case VALUE_CONCAT -> Integer.MAX_VALUE;
            case VALUE_SQUEEZE -> opset >= 13 ? 2 : 1;
            default -> min;
        };
        require(inputs.size() >= min && inputs.size() <= max, operation + " input arity differs");
        for (int i = 0; i < inputs.size(); i++) {
            require(i >= min || inputs.get(i) != null, operation + " missing required input");
        }
        var attrs = new Attributes(node);
        var output = node.getOutput(0);
        var declared = annotations.get(output);
        var typed = readLayout(kind, node, opset, inputs, attrs, declared);
        attrs.done();
        if (declared == null) return typed;
        require(typed.outputs().getFirst().type().accepts(declared), operation + " output annotation differs from inferred type");
        return new ValueOperation(kind, typed.inputs(), List.of(new Port(output, declared)), typed.integers(), typed.text());
    }

    private static ValueOperation readLayout(ValueKind kind, NodeProto node, long opset, List<ValueType> inputs, Attributes attrs, ValueType declared) {
        var data = new Port(node.getInput(0), inputs.getFirst());
        var name = node.getOutput(0);
        return switch (kind) {
            case VALUE_TRANSPOSE -> ValueLayoutOps.transpose(data, Optional.ofNullable(attrs.vector("perm")), name);
            case VALUE_RESHAPE -> {
                long allowZero = opset >= 14 ? attrs.integer("allowzero", 0L) : 0;
                require(allowZero == 0 || allowZero == 1, "Reshape allowzero must be 0 or 1");
                yield ValueLayoutOps.reshape(data, new Port(node.getInput(1), inputs.get(1)), allowZero == 0, name);
            }
            case VALUE_FLATTEN -> {
                long axis = attrs.integer("axis", 1L);
                require(opset >= 11 || axis >= 0, "Negative Flatten axis requires opset 11");
                yield ValueLayoutOps.flatten(data, axis, name);
            }
            case VALUE_EXPAND -> ValueLayoutOps.expand(data, new Port(node.getInput(1), inputs.get(1)), name);
            case VALUE_WHERE -> ValueLayoutOps.select(data, new Port(node.getInput(1), inputs.get(1)),
                    new Port(node.getInput(2), inputs.get(2)), name);
            case VALUE_CONCAT -> {
                long axis = attrs.integer("axis", null);
                require(opset >= 11 || axis >= 0, "Negative Concat axis requires opset 11");
                var operands = new ArrayList<Port>(inputs.size());
                for (int i = 0; i < inputs.size(); i++) operands.add(new Port(node.getInput(i), inputs.get(i)));
                yield ValueLayoutOps.concatenate(operands, axis, name);
            }
            case VALUE_GATHER -> ValueLayoutOps.gather(data, new Port(node.getInput(1), inputs.get(1)), attrs.integer("axis", 0L), name);
            case VALUE_SHAPE -> ValueLayoutOps.shapeOf(data, opset >= 15 ? attrs.integer("start", 0L) : 0,
                    opset >= 15 ? attrs.integer("end", Long.MAX_VALUE) : Long.MAX_VALUE, name);
            case VALUE_SIZE -> ValueLayoutOps.size(data, name);
            case VALUE_NONZERO -> ValueLayoutOps.nonZero(data, name);
            case VALUE_SQUEEZE, VALUE_UNSQUEEZE -> {
                boolean insert = kind == ValueKind.VALUE_UNSQUEEZE;
                if (opset < 13) {
                    var axes = attrs.vector("axes");
                    require(!insert || axes != null, "Unsqueeze requires axes");
                    if (axes == null) yield ValueLayoutOps.squeeze(data, name);
                    require(opset >= 11 || axes.stream().allMatch(axis -> axis >= 0),
                            "Negative " + node.getOpType() + " axes require opset 11");
                    yield insert ? ValueLayoutOps.unsqueeze(data, axes, name) : ValueLayoutOps.squeeze(data, axes, name);
                }
                if (inputs.size() == 1 || inputs.get(1) == null) yield ValueLayoutOps.squeeze(data, name);
                var axes = new Port(node.getInput(1), inputs.get(1));
                yield insert ? ValueLayoutOps.unsqueeze(data, axes, name) : ValueLayoutOps.squeeze(data, axes, name);
            }
            case VALUE_CENTER_CROP_PAD -> StructuredOps.centerCropPad(data, new Port(node.getInput(1), inputs.get(1)),
                    Optional.ofNullable(attrs.vector("axes")), name);
            case VALUE_TENSOR_SCATTER -> {
                String mode = attrs.text("mode", "linear");
                require(mode.equals("linear") || mode.equals("circular"), "Unsupported TensorScatter mode: " + mode);
                var starts = inputs.size() == 3 && inputs.get(2) != null
                        ? Optional.of(new Port(node.getInput(2), inputs.get(2))) : Optional.<Port>empty();
                yield ValueUpdateOps.updateCache(data, new Port(node.getInput(1), inputs.get(1)), starts,
                        attrs.integer("axis", -2L), mode.equals("circular"), name);
            }
            case COMPLEX_COL2IM -> {
                var image = new Port(node.getInput(1), inputs.get(1));
                var block = new Port(node.getInput(2), inputs.get(2));
                var pads = attrs.vector("pads", 2 * (MAX_RANK - 2));
                var strides = attrs.vector("strides");
                var dilations = attrs.vector("dilations");
                int spatial = vectorLength(image.type(), "Col2Im image_shape");
                if (spatial < 0) spatial = vectorLength(block.type(), "Col2Im block_shape");
                if (spatial < 0 && declared instanceof ValueType.Complex c && c.shape().isRanked()) spatial = c.shape().rank() - 2;
                if (spatial < 0) spatial = strides != null ? strides.size() : dilations != null ? dilations.size() : pads != null ? pads.size() / 2 : -1;
                require(spatial >= 2 && spatial <= MAX_RANK - 2, "Col2Im requires a known spatial rank of at least two");
                yield ValueImageOps.foldColumns(data, image, block, pads == null ? Collections.nCopies(2 * spatial, 0L) : pads,
                        strides == null ? Collections.nCopies(spatial, 1L) : strides,
                        dilations == null ? Collections.nCopies(spatial, 1L) : dilations, name);
            }
            default -> throw new IllegalArgumentException("Not an ONNX layout: " + node.getOpType());
        };
    }

    static NodeProto.Builder write(ValueOperation step, List<String> inputs, List<String> outputs) {
        return write(step, inputs, outputs, null, null);
    }

    static NodeProto.Builder write(ValueOperation step, List<String> inputs, List<String> outputs,
                                   Supplier<String> fresh, Consumer<TensorProto> initializer) {
        var node = NodeProto.newBuilder().addAllInput(inputs).addAllOutput(outputs);
        var parameters = step.integers();
        String operation = switch (step.kind()) {
            case VALUE_TRANSPOSE -> {
                if (!parameters.isEmpty()) node.addAttribute(AttributeProto.newBuilder().setName("perm")
                        .setType(AttributeType.INTS).addAllInts(parameters.subList(1, parameters.size())));
                yield "Transpose";
            }
            case VALUE_WHERE -> "Where";
            case VALUE_RESHAPE -> {
                if (parameters.getFirst() != 0) node.addAttribute(OnnxExport.integer("allowzero", parameters.getFirst()));
                yield "Reshape";
            }
            case VALUE_CONCAT -> {
                node.addAttribute(OnnxExport.integer("axis", parameters.getFirst()));
                yield "Concat";
            }
            case VALUE_SHAPE -> {
                if (parameters.getFirst() != 0) node.addAttribute(OnnxExport.integer("start", parameters.getFirst()));
                if (parameters.get(1) != Long.MAX_VALUE) node.addAttribute(OnnxExport.integer("end", parameters.get(1)));
                yield "Shape";
            }
            case VALUE_SIZE -> "Size";
            case VALUE_NONZERO -> "NonZero";
            case VALUE_GATHER -> {
                node.addAttribute(OnnxExport.integer("axis", parameters.getFirst()));
                yield "Gather";
            }
            case VALUE_FLATTEN -> {
                node.addAttribute(OnnxExport.integer("axis", parameters.getFirst()));
                yield "Flatten";
            }
            case VALUE_EXPAND -> "Expand";
            case VALUE_SQUEEZE, VALUE_UNSQUEEZE -> {
                if (!parameters.isEmpty()) {
                    require(fresh != null && initializer != null, "Export of legacy axes requires an initializer destination");
                    var name = fresh.get();
                    var axes = parameters.subList(1, parameters.size());
                    initializer.accept(TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number)
                            .addDims(axes.size()).addAllInt64Data(axes).build());
                    node.addInput(name);
                }
                yield step.kind() == ValueKind.VALUE_SQUEEZE ? "Squeeze" : "Unsqueeze";
            }
            case VALUE_CENTER_CROP_PAD -> {
                if (!parameters.isEmpty()) node.addAttribute(AttributeProto.newBuilder().setName("axes")
                        .setType(AttributeType.INTS).addAllInts(parameters.subList(1, parameters.size())));
                yield "CenterCropPad";
            }
            case VALUE_TENSOR_SCATTER -> {
                node.addAttribute(OnnxExport.integer("axis", parameters.getFirst()));
                if (parameters.get(1) != 0) node.addAttribute(AttributeProto.newBuilder().setName("mode")
                        .setType(AttributeType.STRING).setS(com.google.protobuf.ByteString.copyFromUtf8("circular")));
                yield "TensorScatter";
            }
            case COMPLEX_COL2IM -> {
                int rank = parameters.size() / 4;
                geometryAttribute(node, "pads", parameters.subList(0, 2 * rank), 0);
                geometryAttribute(node, "strides", parameters.subList(2 * rank, 3 * rank), 1);
                geometryAttribute(node, "dilations", parameters.subList(3 * rank, 4 * rank), 1);
                yield "Col2Im";
            }
            default -> throw new IllegalArgumentException("Not a native layout operator: " + step.kind());
        };
        return node.setOpType(operation);
    }

    private static void geometryAttribute(NodeProto.Builder node, String name, List<Long> values, long fallback) {
        if (values.stream().allMatch(value -> value == fallback)) return;
        node.addAttribute(AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS).addAllInts(values));
    }

    static int minimumOpset(ValueOperation step) {
        var parameters = step.integers();
        return switch (step.kind()) {
            case VALUE_RESHAPE -> parameters.getFirst() != 0 ? 14 : 5;
            case VALUE_SHAPE -> parameters.getFirst() != 0 || parameters.get(1) != Long.MAX_VALUE ? 15 : 1;
            case VALUE_CONCAT, VALUE_FLATTEN -> parameters.getFirst() < 0 ? 11 : earliest(step.kind());
            case VALUE_SQUEEZE, VALUE_UNSQUEEZE -> 13;
            default -> earliest(step.kind());
        };
    }

    private static int earliest(ValueKind kind) {
        return switch (kind) {
            case VALUE_TRANSPOSE, VALUE_SHAPE, VALUE_SIZE, VALUE_GATHER, VALUE_SQUEEZE, VALUE_UNSQUEEZE -> 1;
            case VALUE_CONCAT -> 4;
            case VALUE_RESHAPE -> 5;
            case VALUE_EXPAND -> 8;
            case VALUE_WHERE, VALUE_NONZERO, VALUE_FLATTEN -> 9;
            case VALUE_CENTER_CROP_PAD, COMPLEX_COL2IM -> 18;
            case VALUE_TENSOR_SCATTER -> 24;
            default -> throw new IllegalArgumentException("Not a native layout operator: " + kind);
        };
    }

    private static ValueKind kind(NodeProto node) {
        if (!node.getDomain().isEmpty() && !node.getDomain().equals("ai.onnx")) return null;
        return switch (node.getOpType()) {
            case "Transpose" -> ValueKind.VALUE_TRANSPOSE;
            case "Where" -> ValueKind.VALUE_WHERE;
            case "Reshape" -> ValueKind.VALUE_RESHAPE;
            case "Concat" -> ValueKind.VALUE_CONCAT;
            case "Shape" -> ValueKind.VALUE_SHAPE;
            case "Size" -> ValueKind.VALUE_SIZE;
            case "NonZero" -> ValueKind.VALUE_NONZERO;
            case "Gather" -> ValueKind.VALUE_GATHER;
            case "Flatten" -> ValueKind.VALUE_FLATTEN;
            case "Expand" -> ValueKind.VALUE_EXPAND;
            case "Squeeze" -> ValueKind.VALUE_SQUEEZE;
            case "Unsqueeze" -> ValueKind.VALUE_UNSQUEEZE;
            case "CenterCropPad" -> ValueKind.VALUE_CENTER_CROP_PAD;
            case "TensorScatter" -> ValueKind.VALUE_TENSOR_SCATTER;
            case "Col2Im" -> ValueKind.COMPLEX_COL2IM;
            default -> null;
        };
    }

    static boolean nativeType(ValueType type) {
        return type instanceof ValueType.Text || type instanceof ValueType.Complex;
    }

    static Shape control(ValueType input, DataType expected, boolean int32, String operation) {
        if (input instanceof ValueType.Tensor value) {
            var descriptor = value.descriptor();
            if (!descriptor.hasLogicalFormat() && (descriptor.dataType() == expected
                    || int32 && descriptor.dataType() == DataType.INT32)) return descriptor.shape();
        }
        throw new IllegalArgumentException(operation + " requires " + (int32 ? "INT32 or " : "") + expected);
    }

    private static int vectorLength(ValueType input, String operation) {
        var shape = control(input, DataType.INT64, false, operation);
        if (!shape.isRanked()) return -1;
        require(shape.rank() == 1, operation + " must be rank one");
        if (!(shape.dimension(0) instanceof StaticDimension known)) return -1;
        require(known.size() <= MAX_RANK, operation + " length exceeds the maximum tensor rank " + MAX_RANK);
        return (int) known.size();
    }

    static Shape unknown(int rank) {
        require(rank >= 0 && rank <= MAX_RANK, "Unsupported output tensor rank: " + rank);
        var dims = new Dimension[rank];
        Arrays.fill(dims, OnnxValueTypes.unknown());
        return Shape.ofDimensions(dims);
    }

    static final class Attributes {
        private final Map<String, AttributeProto> attributes = new HashMap<>();

        Attributes(NodeProto node) {
            for (var attr : node.getAttributeList()) {
                require(!attr.getName().isEmpty() && !attr.hasRefAttrName() && attr.getUnknownFields().asMap().isEmpty()
                                && attributes.putIfAbsent(attr.getName(), attr) == null,
                        "Invalid " + node.getOpType() + " attribute: " + attr.getName());
            }
        }

        long integer(String name, Long fallback) {
            var attr = attributes.remove(name);
            if (attr == null) {
                require(fallback != null, "Missing " + name + " attribute");
                return fallback;
            }
            require(attr.getType() == AttributeType.INT && attr.hasI(), "Expected INT attribute " + name);
            return attr.getI();
        }

        String text(String name, String fallback) {
            var attr = attributes.remove(name);
            if (attr == null) {
                require(fallback != null, "Missing " + name + " attribute");
                return fallback;
            }
            require(attr.getType() == AttributeType.STRING && attr.hasS(), "Expected STRING attribute " + name);
            return OnnxValueLiterals.text(attr.getS());
        }

        List<Long> vector(String name) {
            return vector(name, MAX_RANK);
        }

        List<Long> vector(String name, int limit) {
            var attr = attributes.remove(name);
            if (attr == null) return null;
            require(attr.getType() == AttributeType.INTS, "Expected INTS attribute " + name);
            require(attr.getIntsCount() <= limit, name + " has more than " + limit + " entries");
            if (name.equals("axes")) {
                var axes = new HashSet<Long>();
                for (long value : attr.getIntsList()) require(axes.add(value), "Axes must be unique");
            }
            return attr.getIntsList();
        }

        void done() { require(attributes.isEmpty(), "Unexpected layout attributes: " + attributes.keySet()); }
    }
}
