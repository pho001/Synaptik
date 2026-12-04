package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.function.ToIntFunction;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxGradient {
    private OnnxGradient() {}

    static boolean matches(NodeProto node) {
        return node.getDomain().equals("ai.onnx.preview.training") && node.getOpType().equals("Gradient");
    }

    static boolean hasReplacement(Map<NodeProto, OnnxLocalFunctions.Node> semantics) {
        for (var entry : semantics.entrySet()) {
            var node = entry.getKey();
            if (matches(node) && replaces(signature(node, entry.getValue().opset()), node)) return true;
        }
        return false;
    }

    static boolean replaces(Signature signature, NodeProto node) {
        int index = 0;
        for (var name : signature.xs()) if (!name.equals(node.getInput(index++))) return true;
        for (var name : signature.zs()) if (!name.equals(node.getInput(index++))) return true;
        return false;
    }

    static AttributeProto resolveNames(AttributeProto attr, Function<String, String> resolve) {
        if (attr.getName().equals("y") && attr.hasS()) {
            String name = decode(attr.getS());
            String updated = resolve.apply(name);
            return updated.equals(name) ? attr : attr.toBuilder().setS(ByteString.copyFromUtf8(updated)).build();
        }
        if (!attr.getName().equals("xs") && !attr.getName().equals("zs")) return attr;
        AttributeProto.Builder builder = null;
        for (int j = 0; j < attr.getStringsCount(); j++) {
            String name = decode(attr.getStrings(j));
            String updated = resolve.apply(name);
            if (!updated.equals(name)) {
                if (builder == null) builder = attr.toBuilder();
                builder.setStrings(j, ByteString.copyFromUtf8(updated));
            }
        }
        return builder == null ? attr : builder.build();
    }

    static void addReferences(NodeProto node, Set<String> target) {
        for (var attr : node.getAttributeList()) {
            switch (attr.getName()) {
                case "xs", "zs" -> attr.getStringsList().forEach(name -> target.add(decode(name)));
                case "y" -> { if (attr.hasS()) target.add(decode(attr.getS())); }
                default -> { }
            }
        }
    }

    record Signature(List<String> xs, List<String> zs, String target) {}

    static Signature signature(NodeProto node, long opset) {
        require(opset == 1, "Unsupported Gradient opset: " + opset);
        List<ByteString> xs = null, zs = List.of();
        String y = null;
        var attributes = new HashSet<String>();
        for (var attr : node.getAttributeList()) {
            boolean list = attr.getName().equals("xs") || attr.getName().equals("zs");
            require((list ? attr.getType() == AttributeType.STRINGS
                            : attr.getName().equals("y") && attr.getType() == AttributeType.STRING && attr.hasS())
                            && attributes.add(attr.getName()) && attr.getUnknownFields().asMap().isEmpty()
                            && attr.getAllFields().keySet().stream().allMatch(field -> switch (field.getNumber()) {
                                case AttributeProto.TYPE_FIELD_NUMBER, AttributeProto.NAME_FIELD_NUMBER, AttributeProto.DOC_STRING_FIELD_NUMBER -> true;
                                default -> field.getNumber() == (list ? AttributeProto.STRINGS_FIELD_NUMBER : AttributeProto.S_FIELD_NUMBER);
                            }), "Invalid or duplicate Gradient attribute: " + attr.getName());
            switch (attr.getName()) {
                case "xs" -> xs = attr.getStringsList();
                case "zs" -> zs = attr.getStringsList();
                case "y" -> y = decode(attr.getS());
                default -> throw new AssertionError(attr.getName());
            }
        }
        require(xs != null && !xs.isEmpty() && y != null && node.getOutputCount() == xs.size()
                        && node.getInputCount() == xs.size() + zs.size() && node.getInputList().stream().noneMatch(String::isEmpty),
                "Gradient inputs and outputs must match xs, zs, and y");
        return new Signature(xs.stream().map(OnnxGradient::decode).toList(),
                zs.stream().map(OnnxGradient::decode).toList(), y);
    }

    static OnnxImport.NativeInvocation prepare(NodeProto node, long opset, ToIntFunction<String> outputRank) {
        var signature = signature(node, opset);
        var inputs = new ArrayList<>(node.getInputList());
        inputs.addAll(signature.xs());
        inputs.addAll(signature.zs());
        inputs.add(signature.target());
        var targets = new ArrayList<Integer>(signature.xs().size());
        for (int i = 0; i < signature.xs().size(); i++) if (!node.getOutput(i).isEmpty()) targets.add(i);
        var ranks = targets.stream().mapToInt(i -> outputRank.applyAsInt(node.getOutput(i))).toArray();
        return new OnnxImport.NativeInvocation(List.copyOf(inputs), node.getOutputList(),
                new Plan(node.getInputCount(), node.getOutputCount(), List.copyOf(targets), ranks));
    }

    private record Plan(int coordinates, int outputs, List<Integer> targets, int[] ranks) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var original = operands.subList(coordinates, coordinates * 2);
            for (int i = 0; i < outputs; i++) {
                var descriptor = original.get(i).descriptor();
                require(descriptor.dataType().isFloating() && !descriptor.hasLogicalFormat(),
                        "Gradient differentiated input must be floating");
            }
            var target = operands.getLast();
            require(target.descriptor().dataType().isFloating() && !target.descriptor().hasLogicalFormat(),
                    "Gradient requires a floating target y");
            List<Tensor> result;
            try {
                result = Autograd.jacobianAt(target, original, operands.subList(0, coordinates), targets,
                        regions.initializerLeaves(), regions.inheritedRng(), slot -> ranks[slot], regions::runtimeShape);
            } catch (UnsupportedOperationException failure) {
                throw new IllegalArgumentException("Gradient cannot differentiate its native computation: " + failure.getMessage(), failure);
            }
            var ordered = new Tensor[outputs];
            for (int i = 0; i < targets.size(); i++) ordered[targets.get(i)] = result.get(i);
            return Arrays.asList(ordered);
        }
    }

    private static String decode(ByteString name) {
        require(!name.isEmpty() && name.isValidUtf8(), "Gradient value names must be nonempty UTF-8");
        return name.toStringUtf8();
    }
}
