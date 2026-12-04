package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.AttentionOps;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.FlexAttentionOptions;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.function.BiPredicate;
import java.util.function.Consumer;
import java.util.function.Function;
import java.util.function.UnaryOperator;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxFlexAttention {
    private static final StateSchema STATELESS = new StateSchema(List.of());

    @FunctionalInterface
    interface Modifier<T> {
        T apply(String phase, GraphProto graph, T input);
    }

    private OnnxFlexAttention() {}

    static boolean needsScope(NodeProto node) {
        return node.getDomain().equals("ai.onnx.preview") && node.getOpType().equals("FlexAttention")
                && OnnxImport.subgraphs(node).stream().anyMatch(OnnxGraphAnnotations::requiresScope);
    }

    static Definition decode(NodeProto node, long opset) {
        require(opset == 1 && node.getOpType().equals("FlexAttention"),
                "Unsupported ai.onnx.preview operator or opset: " + node.getOpType() + "@" + opset);
        var attrs = new HashMap<String, AttributeProto>();
        for (var attr : node.getAttributeList()) {
            int field = switch (attr.getName()) {
                case "scale" -> attr.getType() == AttributeType.FLOAT && attr.hasF() ? AttributeProto.F_FIELD_NUMBER : 0;
                case "softmax_precision" -> attr.getType() == AttributeType.INT && attr.hasI() ? AttributeProto.I_FIELD_NUMBER : 0;
                case "score_mod", "prob_mod" -> attr.getType() == AttributeType.GRAPH && attr.hasG() ? AttributeProto.G_FIELD_NUMBER : 0;
                default -> 0;
            };
            require(field != 0 && attrs.putIfAbsent(attr.getName(), attr) == null && attr.getUnknownFields().asMap().isEmpty()
                            && attr.getAllFields().keySet().stream().allMatch(key -> key.getNumber() == field || switch (key.getNumber()) {
                                case AttributeProto.TYPE_FIELD_NUMBER, AttributeProto.NAME_FIELD_NUMBER, AttributeProto.DOC_STRING_FIELD_NUMBER -> true;
                                default -> false;
                            }), "Invalid or duplicate FlexAttention attribute: " + attr.getName());
        }
        var precision = attrs.get("softmax_precision");
        var scale = Optional.ofNullable(attrs.get("scale")).map(value -> ScalarValue.float32(value.getF()));
        var type = precision == null ? Optional.<DataType>empty() : Optional.of(OnnxTensor.of(Math.toIntExact(precision.getI())).type);
        return new Definition(scale, type, attrs.get("score_mod"), attrs.get("prob_mod"));
    }

    record Definition(Optional<ScalarValue> scale, Optional<DataType> precision, AttributeProto score, AttributeProto probability) {
        PlainPlan plainPlan() {
            return score == null && probability == null
                    ? new PlainPlan(new FlexAttentionOptions(scale, precision, Optional.empty(), Optional.empty()))
                    : null;
        }

        Tensor read(List<Tensor> inputs, Modifier<Tensor> modifier, BiPredicate<Dimension, Dimension> sameExtent) {
            var options = new FlexAttentionOptions(scale, precision, bind(score, modifier), bind(probability, modifier));
            return apply(inputs, options, sameExtent);
        }

        ScopedPlan scopedPlan() { return new ScopedPlan(scale, precision, score != null, probability != null); }
    }

    record ScopedPlan(Optional<ScalarValue> scale, Optional<DataType> precision, boolean score, boolean probability) {
        /** Recreates the native cuts, including the default scale and head grouping, at the supplied point. */
        Step lower(List<Port> inputs, String result, boolean annotated, Function<String, String> fresh,
                   Consumer<Step> append, BiFunction<String, Port, Port> modifier) {
            var leaves = new IdentityHashMap<Tensor, Port>();
            var operands = inputs.stream().map(port -> formal(port, leaves)).toList();
            BiFunction<String, Tensor, Tensor> bind = (phase, input) -> {
                try {
                    var before = fragment(input, leaves, fresh.apply(phase + "_input"));
                    append.accept(before);
                    return formal(modifier.apply(phase, before.outputs().getFirst()), leaves);
                } catch (IllegalArgumentException | IllegalStateException failure) {
                    throw new IllegalArgumentException(phase + ": " + failure.getMessage(), failure);
                }
            };
            var options = new FlexAttentionOptions(scale, precision,
                    score ? Optional.of(input -> bind.apply("score_mod", input)) : Optional.empty(),
                    probability ? Optional.of(input -> bind.apply("prob_mod", input)) : Optional.empty());
            var output = apply(operands, options, Dimension::equals);
            // Keep the enclosing node's description on its own output anchor.
            if (!annotated) return fragment(output, leaves, result);
            var before = fragment(output, leaves, fresh.apply("result"));
            append.accept(before);
            return identity(before.outputs().getFirst(), result);
        }
    }

    record PlainPlan(FlexAttentionOptions options) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, OnnxImport.Regions regions) {
            return List.of(apply(inputs, options, regions::dimensionsMatch));
        }
    }

    static Tensor apply(List<Tensor> inputs, FlexAttentionOptions options, BiPredicate<Dimension, Dimension> sameExtent) {
        require(inputs.size() == 3 && inputs.getFirst() != null && inputs.get(1) != null && inputs.get(2) != null,
                "FlexAttention requires Q, K and V");
        return AttentionOps.flexAttention(inputs.getFirst(), inputs.get(1), inputs.get(2), options, sameExtent);
    }

    record PhasePorts(DeclaredPort input, DeclaredPort output) {
        static PhasePorts read(GraphProto graph) {
            require(graph.getInputCount() == 1 && graph.getOutputCount() == 1,
                    "FlexAttention modifier needs one input and one output");
            return new PhasePorts(DeclaredPort.read(graph.getInput(0)), DeclaredPort.read(graph.getOutput(0)));
        }

        void check(Port input, Port output) {
            var symbols = new HashMap<String, Dimension>();
            this.input.check(input.type(), symbols);
            this.output.check(output.type(), symbols);
            require(output.type().equals(input.type()),
                    "FlexAttention modifier must preserve the phase tensor's element type and extents");
        }
    }

    static Builtin identity(Port source, String target) {
        return new Builtin(Kind.IDENTITY, List.of(source.name()), List.of(new Port(target, source.type())), 0, false);
    }

    record DeclaredPort(String name, Optional<DeclaredTensor> tensor) {
        static DeclaredPort read(ValueInfoProto declaration) {
            String name = declaration.getName();
            if (!declaration.hasType()) return new DeclaredPort(name, Optional.empty());
            require(declaration.getType().hasTensorType(), "FlexAttention modifier port " + name + " has the wrong element type");
            var tensor = declaration.getType().getTensorType();
            var shape = tensor.hasShape() ? Optional.of(tensor.getShape().getDimList().stream()
                    .map(axis -> new DeclaredAxis(axis.hasDimValue() ? axis.getDimValue() : null, axis.getDimParam())).toList())
                    : Optional.<List<DeclaredAxis>>empty();
            return new DeclaredPort(name, Optional.of(new DeclaredTensor(tensor.getElemType(), shape)));
        }

        void check(ValueType actual, Map<String, Dimension> symbols) {
            if (tensor.isEmpty()) return;
            String port = "FlexAttention modifier port " + name;
            var expected = tensor.orElseThrow();
            require(actual instanceof ValueType.Tensor dense && expected.elementType() == OnnxTensor.of(dense.descriptor()).number,
                    port + " has the wrong element type");
            if (expected.shape().isEmpty()) return;
            var shape = ((ValueType.Tensor) actual).descriptor().shape();
            var axes = expected.shape().orElseThrow();
            require(shape.isRanked() && shape.rank() == axes.size(), port + " has the wrong rank");
            for (int axis = 0; axis < shape.rank(); axis++) {
                var dimension = shape.dimension(axis);
                var declared = axes.get(axis);
                if (declared.extent() != null) {
                    require(dimension instanceof StaticDimension extent && extent.size() == declared.extent(),
                            port + " cannot prove its declared extent at axis " + axis);
                } else if (!declared.symbol().isEmpty()) {
                    var previous = symbols.putIfAbsent(declared.symbol(), dimension);
                    require(previous == null || previous.equals(dimension),
                            port + " cannot prove its repeated dimension at axis " + axis);
                }
            }
        }
    }

    private record DeclaredTensor(int elementType, Optional<List<DeclaredAxis>> shape) {}
    private record DeclaredAxis(Long extent, String symbol) {}

    private static Tensor formal(Port port, Map<Tensor, Port> leaves) {
        require(port.type() instanceof ValueType.Tensor, "FlexAttention requires dense tensor operands");
        var tensor = Tensor.input(((ValueType.Tensor) port.type()).descriptor());
        leaves.put(tensor, port);
        return tensor;
    }

    private static Kernel fragment(Tensor output, Map<Tensor, Port> leaves, String name) {
        var inputs = new ArrayList<Tensor>();
        collect(output, Collections.newSetFromMap(new IdentityHashMap<>()), inputs);
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(inputs), STATELESS, Map.of(), Map.of());
        var ports = inputs.stream().map(input -> leaves.get(input).name()).toList();
        return new Kernel(ports, List.of(new Port(name, new ValueType.Tensor(output.descriptor()))), graph, Map.of(), Map.of());
    }

    private static void collect(Tensor tensor, Set<Tensor> seen, List<Tensor> leaves) {
        if (!seen.add(tensor)) return;
        var provenance = tensor.provenance();
        if (provenance.isEmpty()) leaves.add(tensor);
        else for (var input : provenance.orElseThrow().producer().inputs()) collect(input, seen, leaves);
    }

    private static Optional<UnaryOperator<Tensor>> bind(AttributeProto attribute, Modifier<Tensor> modifier) {
        return attribute == null ? Optional.empty() : Optional.of(input -> modifier.apply(attribute.getName(), attribute.getG(), input));
    }
}
