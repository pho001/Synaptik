package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueImageOps;
import io.github.pho001.synaptik.artifact.ValueIndexingOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.image.Image.ChannelPacking;

import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.function.Consumer;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** Standard ONNX indexing for data that stays in the structured host domain. */
final class OnnxNativeIndexing {
    private OnnxNativeIndexing() {}

    static boolean possible(NodeProto node) { return kind(node) != null; }

    static boolean matches(NodeProto node, long opset, List<ValueType> inputs) {
        return possible(node) && !inputs.isEmpty()
                && (inputs.getFirst() instanceof ValueType.Text || inputs.getFirst() instanceof ValueType.Complex);
    }

    static ValueOperation read(NodeProto node, long opset, List<ValueType> inputs, Map<String, ValueType> annotations) {
        var kind = kind(node);
        String op = node.getOpType();
        require(kind != null, "Not a native indexing operator: " + op);
        require(opset >= earliest(kind), op + " does not admit string or complex tensors before opset " + earliest(kind));
        require(node.getOutputCount() == 1 && !node.getOutput(0).isEmpty(), op + " requires one named output");
        boolean modernSlice = kind == ValueKind.VALUE_SLICE && opset >= 10;
        int min = switch (kind) {
            case VALUE_SLICE -> modernSlice ? 3 : 1;
            case VALUE_DEPTH_TO_SPACE, VALUE_SPACE_TO_DEPTH -> 1;
            default -> 2;
        };
        require(inputs.size() >= min && inputs.size() <= (modernSlice ? 5 : min), op + " input arity differs");
        for (int i = 0; i < min; i++) require(inputs.get(i) != null, op + " missing required input");
        var attrs = new OnnxComplexOps.Attributes(node);
        var data = port(node, inputs, 0);
        String output = node.getOutput(0);
        var operation = switch (kind) {
            case VALUE_SLICE -> {
                if (modernSlice) yield ValueIndexingOps.slice(data, port(node, inputs, 1), port(node, inputs, 2),
                        optionalPort(node, inputs, 3), optionalPort(node, inputs, 4), output);
                var starts = attrs.vector("starts");
                var ends = attrs.vector("ends");
                require(starts != null && ends != null, "Slice requires starts and ends attributes");
                yield ValueIndexingOps.slice(data, starts, ends, Optional.ofNullable(attrs.vector("axes")), output);
            }
            case VALUE_GATHER_ELEMENTS -> ValueIndexingOps.gatherElements(data, port(node, inputs, 1), attrs.integer("axis", 0L), output);
            case VALUE_GATHER_ND -> ValueIndexingOps.gatherND(data, port(node, inputs, 1),
                    opset >= 12 ? attrs.integer("batch_dims", 0L) : 0, output);
            case VALUE_TILE -> ValueIndexingOps.tile(data, port(node, inputs, 1), output);
            case VALUE_COMPRESS -> {
                var axis = node.getAttributeList().stream().anyMatch(attr -> attr.getName().equals("axis"))
                        ? OptionalLong.of(attrs.integer("axis", null)) : OptionalLong.empty();
                yield ValueIndexingOps.compress(data, port(node, inputs, 1), axis, output);
            }
            case VALUE_REVERSE_SEQUENCE -> {
                long batch = attrs.integer("batch_axis", 1L);
                long time = attrs.integer("time_axis", 0L);
                require(batch == 0 || batch == 1, "ReverseSequence batch_axis must be 0 or 1");
                require(time == 0 || time == 1, "ReverseSequence time_axis must be 0 or 1");
                yield ValueIndexingOps.reverseSequence(data, port(node, inputs, 1), (int) batch, (int) time, output);
            }
            case VALUE_DEPTH_TO_SPACE, VALUE_SPACE_TO_DEPTH -> {
                boolean toSpace = kind == ValueKind.VALUE_DEPTH_TO_SPACE;
                long block = attrs.integer("blocksize", null);
                require(block > 0, op + " blocksize must be positive");
                String mode = opset >= (toSpace ? 11 : 28) ? attrs.text("mode", "DCR") : "DCR";
                require(mode.equals("DCR") || mode.equals("CRD"), op + " mode must be DCR or CRD");
                var order = mode.equals("CRD") ? ChannelPacking.CHANNEL_FIRST : ChannelPacking.BLOCK_FIRST;
                yield toSpace ? ValueImageOps.depthToSpace(data, block, order, output)
                        : ValueImageOps.spaceToDepth(data, block, order, output);
            }
            default -> throw new IllegalArgumentException("Not a native indexing operator: " + op);
        };
        attrs.done();
        var declared = annotations.get(output);
        if (declared == null) return operation;
        require(operation.outputs().getFirst().type().accepts(declared), op + " output annotation differs from inferred type");
        return new ValueOperation(kind, operation.inputs(), List.of(new Port(output, declared)), operation.integers(), operation.text());
    }

    private static Port port(NodeProto node, List<ValueType> inputs, int position) {
        return new Port(node.getInput(position), inputs.get(position));
    }

    private static Optional<Port> optionalPort(NodeProto node, List<ValueType> inputs, int position) {
        return position < inputs.size() && inputs.get(position) != null ? Optional.of(port(node, inputs, position)) : Optional.empty();
    }

    static int minimumOpset(ValueOperation step) {
        return switch (step.kind()) {
            case VALUE_SLICE -> 10; // Legacy attributes are emitted as constant input tensors.
            case VALUE_GATHER_ND -> step.integers().getFirst() == 0 ? 11 : 12;
            case VALUE_DEPTH_TO_SPACE -> step.integers().get(1) == 0 ? 1 : 11;
            case VALUE_SPACE_TO_DEPTH -> step.integers().get(1) == 0 ? 1 : 28;
            default -> earliest(step.kind());
        };
    }

    static NodeProto.Builder write(ValueOperation step, List<String> inputs, List<String> outputs,
                                   Supplier<String> fresh, Consumer<TensorProto> initializer) {
        var p = step.integers();
        var node = NodeProto.newBuilder().addAllOutput(outputs);
        if (step.kind() == ValueKind.VALUE_SLICE && inputs.size() > 1 && p.getFirst() == 2) {
            node.addAllInput(inputs.subList(0, 3)).addInput("").addInput(inputs.getLast());
        } else node.addAllInput(inputs);
        String op = switch (step.kind()) {
            case VALUE_SLICE -> {
                if (inputs.size() == 1) {
                    require(fresh != null && initializer != null, "Export of legacy Slice requires an initializer destination");
                    int count = Math.toIntExact(p.getFirst());
                    int vectors = p.size() > 1 + 2 * count ? 3 : 2;
                    for (int i = 0; i < vectors; i++) {
                        int start = 1 + i * count;
                        String name = fresh.get();
                        initializer.accept(TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.INT64.number)
                                .addDims(count).addAllInt64Data(p.subList(start, start + count)).build());
                        node.addInput(name);
                    }
                }
                yield "Slice";
            }
            case VALUE_GATHER_ELEMENTS -> {
                node.addAttribute(OnnxExport.integer("axis", p.getFirst()));
                yield "GatherElements";
            }
            case VALUE_GATHER_ND -> {
                if (p.getFirst() != 0) node.addAttribute(OnnxExport.integer("batch_dims", p.getFirst()));
                yield "GatherND";
            }
            case VALUE_TILE -> "Tile";
            case VALUE_COMPRESS -> {
                if (!p.isEmpty()) node.addAttribute(OnnxExport.integer("axis", p.getFirst()));
                yield "Compress";
            }
            case VALUE_REVERSE_SEQUENCE -> {
                node.addAttribute(OnnxExport.integer("batch_axis", p.getFirst()));
                node.addAttribute(OnnxExport.integer("time_axis", p.get(1)));
                yield "ReverseSequence";
            }
            case VALUE_DEPTH_TO_SPACE, VALUE_SPACE_TO_DEPTH -> {
                node.addAttribute(OnnxExport.integer("blocksize", p.getFirst()));
                if (p.get(1) == 1) node.addAttribute(AttributeProto.newBuilder().setName("mode")
                        .setType(AttributeType.STRING).setS(ByteString.copyFromUtf8("CRD")));
                yield step.kind() == ValueKind.VALUE_DEPTH_TO_SPACE ? "DepthToSpace" : "SpaceToDepth";
            }
            default -> throw new IllegalArgumentException("Not a native indexing operator: " + step.kind());
        };
        return node.setOpType(op);
    }

    static void emitPacking(ValueOperation step, String input, List<String> outputs, Supplier<String> fresh,
                            Consumer<TensorProto> initializer, Consumer<NodeProto.Builder> sink) {
        long block = step.integers().getFirst();
        if (block != 1) {
            // A reshaper can accept a wrong quotient when another extent is zero. Keep the
            // divisibility check on a live data edge independently of the number of pixels.
            boolean unpack = step.kind() == ValueKind.VALUE_DEPTH_TO_SPACE;
            String selector = fresh.get(), divisor = fresh.get(), zero = fresh.get();
            var axes = unpack ? List.of(1L) : List.of(2L, 3L);
            initializer.accept(TensorProto.newBuilder().setName(selector).setDataType(OnnxTensor.INT64.number)
                    .addDims(axes.size()).addAllInt64Data(axes).build());
            initializer.accept(TensorProto.newBuilder().setName(divisor).setDataType(OnnxTensor.INT64.number)
                    .addInt64Data(unpack ? Math.multiplyExact(block, block) : block).build());
            initializer.accept(TensorProto.newBuilder().setName(zero).setDataType(OnnxTensor.INT64.number).addDims(1).addInt64Data(0).build());
            String shape = prefix("Shape", fresh, sink, input);
            String extents = prefix("Gather", fresh, sink, shape, selector);
            String remainders = prefix("Mod", fresh, sink, extents, divisor);
            String remainder = fresh.get();
            sink.accept(prefixNode("ReduceMax", remainder, remainders).addAttribute(OnnxExport.integer("keepdims", 0)));
            String checkedShape = prefix("Add", fresh, sink, shape, prefix("Gather", fresh, sink, zero, remainder));
            String checkedInput = fresh.get();
            sink.accept(prefixNode("Reshape", checkedInput, input, checkedShape).addAttribute(OnnxExport.integer("allowzero", 1)));
            input = checkedInput;
        }
        sink.accept(write(step, List.of(input), outputs, fresh, initializer));
    }

    private static String prefix(String operation, Supplier<String> fresh, Consumer<NodeProto.Builder> sink, String... operands) {
        var output = fresh.get();
        sink.accept(prefixNode(operation, output, operands));
        return output;
    }

    private static NodeProto.Builder prefixNode(String operation, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(operation).addAllInput(List.of(inputs)).addOutput(output);
    }

    private static ValueKind kind(NodeProto node) {
        if (!node.getDomain().isEmpty() && !node.getDomain().equals("ai.onnx")) return null;
        return switch (node.getOpType()) {
            case "Slice" -> ValueKind.VALUE_SLICE;
            case "GatherElements" -> ValueKind.VALUE_GATHER_ELEMENTS;
            case "GatherND" -> ValueKind.VALUE_GATHER_ND;
            case "Tile" -> ValueKind.VALUE_TILE;
            case "Compress" -> ValueKind.VALUE_COMPRESS;
            case "ReverseSequence" -> ValueKind.VALUE_REVERSE_SEQUENCE;
            case "DepthToSpace" -> ValueKind.VALUE_DEPTH_TO_SPACE;
            case "SpaceToDepth" -> ValueKind.VALUE_SPACE_TO_DEPTH;
            default -> null;
        };
    }

    private static int earliest(ValueKind kind) {
        return switch (kind) {
            case VALUE_SLICE, VALUE_DEPTH_TO_SPACE, VALUE_SPACE_TO_DEPTH -> 1;
            case VALUE_TILE -> 6;
            case VALUE_COMPRESS -> 9;
            case VALUE_REVERSE_SEQUENCE -> 10;
            case VALUE_GATHER_ELEMENTS, VALUE_GATHER_ND -> 11;
            default -> throw new IllegalArgumentException("Not a native indexing operator: " + kind);
        };
    }
}
