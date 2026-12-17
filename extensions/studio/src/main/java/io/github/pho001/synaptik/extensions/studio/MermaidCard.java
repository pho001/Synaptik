package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.state.StateRole;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

/** Presentation of detached graph metadata; no tracing, inference or state readback. */
record MermaidCard(String header, List<String> body, Kind kind) {
    enum Kind { LAYER, ACTIVATION, POOL, NORMALIZATION, SHAPE, TENSOR, CONTROL, IO }
    private static final int LIMIT = 48;
    private static final Pattern ATTRIBUTE = Pattern.compile("(\\w+)=([^,\\[\\]]+)");

    MermaidCard {
        header = clean(header, LIMIT);
        body = body.stream().map(line -> clean(line, LIMIT)).toList();
    }
    int width() { return Math.max(header.length(), body.stream().mapToInt(String::length).max().orElse(0)) + 4; }
    int height() { return body.isEmpty() ? 3 : body.size() + 4; }

    static MermaidCard of(int id, MermaidDiagram.Node node) {
        String title;
        Kind category;
        var body = new ArrayList<String>();
        switch (node.target()) {
            case MermaidDiagram.Block block -> {
                var structure = block.structure();
                title = structure.layer().kind();
                category = kind(title);
                String localName = structure.layer().name().substring(structure.layer().name().lastIndexOf('/') + 1);
                if (!localName.equalsIgnoreCase(title)) title += " · " + localName;
                if (!block.caption().isEmpty()) body.add(block.caption());
                RecurrentInfo.of(structure).ifPresent(info -> body.add(info.cardLine()));
                var attributes = new LinkedHashMap<>(structure.attributes());
                String kind = structure.layer().kind().toLowerCase(Locale.ROOT);
                int kernelRank = switch (kind) { case "conv1d" -> 3; case "conv2d" -> 4; case "conv3d" -> 5; default -> -1; };
                var weights = block.state().stream().filter(entry -> entry.role() == StateRole.PARAMETER)
                        .map(entry -> entry.descriptor()).filter(value -> value.shape().rank() == kernelRank).toList();
                if (weights.size() == 1) {
                    var shape = weights.getFirst().shape();
                    attributes.put("kernel", java.util.stream.IntStream.range(2, shape.rank())
                            .mapToObj(axis -> dimension(shape.dimension(axis))).collect(java.util.stream.Collectors.joining("x")));
                }
                String parameters = parameters(attributes);
                if (!parameters.isEmpty()) body.add(parameters);
                boolean repeated = structure.layer().kind().equals("Repeat");
                boolean grouped = repeated || StandardLayerDiagrams.compound(structure);
                long weightCount = block.state().stream().filter(state -> state.role() == StateRole.PARAMETER).count();
                if (grouped && weightCount > 0) body.add(weightCount + " weight tensors  [Enter]");
                for (var state : block.state()) {
                    if (grouped || state.role() != StateRole.PARAMETER) continue;
                    String name = state.name();
                    String prefix = structure.layer().name() + "/";
                    if (name.startsWith(prefix)) name = name.substring(prefix.length());
                    String label = switch (name) { case "weight", "weights" -> "Weights"; case "bias" -> "Bias"; default -> name; };
                    String descriptor = tensor(state.descriptor());
                    if (label.length() + descriptor.length() + 2 <= LIMIT) body.add(label + ": " + descriptor);
                    else { body.add(label); body.add(descriptor); }
                }
                if (ModelBuilderDraft.isRepeatGroup(structure)) {
                    var layers = structure.children().getFirst().children();
                    String labels = layers.stream().limit(4).map(layer -> layer.layer().kind())
                            .collect(java.util.stream.Collectors.joining(" → "));
                    body.add(labels + (layers.size() > 4 ? " → …" : "") + "  [g]");
                } else if (!structure.children().isEmpty() && !LayerDiagrams.terminal(structure))
                    body.add(repeated ? "repeat body  [g]" : structure.children().size() + " child layers  [g]");
                else if (LayerDiagrams.supports(structure)) body.add("internal operations  [g]");
            }
            case MermaidDiagram.Operation value -> {
                var op = value.region().graph().nodes().get(value.nodeIndex());
                title = op.operation() instanceof GraphOperation.Primitive primitive
                        ? primitive.operation().getClass().getSimpleName() : op.operation().getClass().getSimpleName();
                category = kind(title);
                body.add((node.label().startsWith("External operation") ? "external op " : "op ") + value.nodeIndex());
                RecurrentInfo.of(value.region(), value.nodeIndex()).ifPresent(info -> body.add(info.cardLine()));
                if (op.operation() instanceof GraphOperation.Primitive primitive) {
                    String parameters = parameters(Map.of("configuration", primitive.operation().toString()));
                    if (!parameters.isEmpty()) body.add(parameters);
                    if (LayerDiagrams.supports(value.region(), value.nodeIndex())) body.add("internal operations  [g]");
                } else body.add(op.inputs().size() + " inputs / " + op.outputs().size() + " outputs  [g]");
            }
            case MermaidDiagram.Computation value -> {
                title = value.kind() + " · " + value.name();
                category = switch (value.kind()) {
                    case "Input", "Output" -> Kind.IO;
                    case "Parameter" -> Kind.TENSOR;
                    default -> kind(value.kind());
                };
                body.add(value.equation());
                if (!value.shape().isEmpty()) body.add("shape " + value.shape());
                if (value.detail().filter(LayerDiagrams::supports).isPresent()) body.add("internal operations  [g]");
            }
            case MermaidDiagram.Port port -> {
                title = (port.stateName().isPresent() ? "Tensor " : port.role().startsWith("region input") ? "Input "
                        : port.role().startsWith("region output") ? "Output " : "Value ") + "%" + port.value().value();
                category = port.stateName().isPresent() ? Kind.TENSOR : Kind.IO;
                body.add(tensor(port.region().graph().value(port.value()).descriptor()));
                port.stateName().ifPresent(body::add);
            }
            case MermaidDiagram.State value -> {
                title = "Tensor"; category = Kind.TENSOR;
                body.add(value.name());
            }
            case MermaidDiagram.Boundary value -> {
                title = node.label().replace("Scope inputs", "Inputs").replace("Scope outputs", "Outputs");
                category = node.shape() == MermaidDiagram.Shape.DECISION ? Kind.CONTROL : Kind.IO;
                for (int port = 0; port < value.descriptors().size(); port++)
                    body.add((value.descriptors().size() > 1 ? port + ": " : "") + tensor(value.descriptors().get(port)));
            }
        }
        return new MermaidCard("N" + id + ": " + title, body, category);
    }

    private static Kind kind(String type) {
        String name = type.toLowerCase(Locale.ROOT);
        if (name.equals("if") || name.contains("conditional") || name.contains("while") || name.contains("scan")
                || name.contains("repeat")) return Kind.CONTROL;
        if (name.contains("relu") || name.contains("gelu") || name.contains("sigmoid") || name.contains("tanh")
                || name.contains("softmax") || name.contains("silu") || name.contains("activation")) return Kind.ACTIVATION;
        if (name.contains("pool")) return Kind.POOL;
        if (name.contains("norm")) return Kind.NORMALIZATION;
        if (name.contains("reshape") || name.contains("flatten") || name.contains("transpose") || name.contains("broadcast")
                || name.contains("slice") || name.contains("concat") || name.contains("select")) return Kind.SHAPE;
        if (name.contains("constant") || name.contains("embedding")) return Kind.TENSOR;
        return Kind.LAYER;
    }

    private static String parameters(Map<String, String> attributes) {
        var fields = new LinkedHashMap<String, String>();
        var matcher = ATTRIBUTE.matcher(attributes.getOrDefault("configuration", ""));
        while (matcher.find()) fields.put(matcher.group(1), matcher.group(2).trim());
        // Explicit attributes take precedence over their serialized configuration representation.
        attributes.entrySet().stream().filter(entry -> !entry.getKey().equals("configuration"))
                .sorted(Map.Entry.comparingByKey()).forEach(entry -> fields.put(entry.getKey(), entry.getValue()));
        var parts = new ArrayList<String>();
        for (String family : List.of("kernel", "stride", "padding", "dilation")) {
            var values = fields.entrySet().stream().filter(entry -> entry.getKey().startsWith(family))
                    .map(Map.Entry::getValue).toList();
            if (!values.isEmpty() && !(family.equals("dilation") && values.stream().allMatch("1"::equals))
                    && !(family.equals("padding") && values.stream().allMatch("0"::equals))) parts.add((family.equals("padding") ? "pad" : family) + " " + String.join("x", values));
        }
        for (String key : List.of("heads", "hiddenSize", "axis", "index", "probability", "rate", "epsilon", "groups", "count", "sequenceAxis", "reverse"))
            if (fields.containsKey(key) && !(key.equals("groups") && fields.get(key).equals("1"))) parts.add(key + " " + fields.get(key));
        return clean(String.join(" · ", parts), LIMIT);
    }

    private static String dimension(Dimension value) {
        String text = Shape.ofDimensions(value).toString();
        return text.substring("Shape[".length(), text.length() - 1);
    }

    static String tensor(TensorDescriptor value) {
        String type = switch (value.dataType()) {
            case FLOAT64 -> "f64"; case FLOAT32 -> "f32"; case FLOAT16 -> "f16"; case BFLOAT16 -> "bf16";
            case INT64 -> "i64"; case INT32 -> "i32"; case BOOL -> "bool";
            default -> value.dataType().name().toLowerCase(Locale.ROOT);
        };
        return clean(type + value.shape().toString().substring("Shape".length()).replace(", ", ","), LIMIT);
    }
    private static String tensors(List<TensorDescriptor> values) {
        if (values.isEmpty()) return "";
        return tensor(values.getFirst()) + (values.size() > 1 ? " +" + (values.size() - 1) + " ports" : "");
    }

    /** Only actual IR ports and explicitly described NN value routes supply shape labels. */
    static String edgeLabel(MermaidDiagram diagram, MermaidDiagram.Edge edge) {
        if (edge.dotted()) return "ref";
        if (edge.feedback()) return "next step";
        var from = diagram.nodes().get(edge.from()).target();
        var to = diagram.nodes().get(edge.to()).target();
        if (from instanceof MermaidDiagram.Port port) return tensor(port.region().graph().value(port.value()).descriptor());
        if (to instanceof MermaidDiagram.Port port) return tensor(port.region().graph().value(port.value()).descriptor());
        String route = edge.label();
        if (!(route.equals("primary value") || route.equals("result") || route.equals("identity")
                || route.equals("block result") || route.equals("sum") || route.equals("true results")
                || route.equals("false results") || route.equals("selected results") || route.startsWith("tuple, step "))) return "";
        List<TensorDescriptor> values = from instanceof MermaidDiagram.Block block ? block.structure().layer().outputs()
                : from instanceof MermaidDiagram.Boundary boundary ? boundary.descriptors() : List.of();
        if (route.equals("primary value") && !values.isEmpty()) return tensor(values.getFirst());
        return tensors(values);
    }

    static String clean(String value, int limit) {
        var text = new StringBuilder();
        value.codePoints().limit(limit).forEach(cp ->
                text.append(cp >= 32 && cp <= 126 || cp == '·' || cp == '×' || cp == '→' || cp == '…' ? (char) cp : '?'));
        if (value.codePointCount(0, value.length()) > limit) text.replace(limit - 1, limit, "…");
        return text.toString();
    }
}
