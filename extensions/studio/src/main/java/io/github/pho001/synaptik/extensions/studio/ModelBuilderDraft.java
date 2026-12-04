package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.IntUnaryOperator;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/** Presentation edits on the detached model definition. Framework preflight admits the result. */
final class ModelBuilderDraft {
    record Source(String reference, String label) {}
    record Insertion(int index, TensorDescriptor input, String source, int destination, String attribute, String label) {}
    private static final String REPEAT_GROUP = "studio.repeat-group";

    private ModelBuilderDraft() {}

    static ModelStructure at(ModelStructure root, List<Integer> path) {
        for (int index : path) root = root.children().get(index);
        return root;
    }

    static ModelStructure replace(ModelStructure root, List<Integer> path, ModelStructure node) {
        if (path.isEmpty()) return node;
        int index = path.getFirst();
        var children = new ArrayList<>(root.children());
        children.set(index, replace(children.get(index), path.subList(1, path.size()), node));
        // The first instance is the group template. Preflight rebuilds the other instances from it.
        if (index == 0 && isRepeatGroup(root)) return new ModelStructure(root.layer(), List.of(children.getFirst()), root.attributes());
        return new ModelStructure(root.layer(), children, root.attributes());
    }

    static ModelStructure attribute(ModelStructure node, String key, String value) {
        var attributes = new LinkedHashMap<>(node.attributes());
        if (value == null) attributes.remove(key); else attributes.put(key, value);
        return new ModelStructure(node.layer(), node.children(), attributes);
    }

    static ModelStructure node(String name, String kind, TensorDescriptor input) {
        var options = new LinkedHashMap<String, String>();
        List<TensorDescriptor> inputs = List.of(input), outputs = List.of(input);
        int rank = input.shape().rank();
        switch (kind) {
            case "Linear" -> options.putAll(Map.of("outFeatures", "32", "bias", "true"));
            case "ELU" -> options.put("alpha", "1");
            case "Softmax", "LogSoftmax" -> options.put("axis", "-1");
            case "LeakyReLU" -> options.put("negativeSlope", "0.01");
            case "Dropout" -> options.put("probability", "0.25");
            case "BatchNorm" -> options.putAll(Map.of("channelAxis", "-1", "momentum", "0.1", "epsilon", "1e-5"));
            case "LayerNorm", "RMSNorm" -> options.putAll(Map.of("normalizedShape",
                    input.shape().rank() != 0 && input.shape().dimension(input.shape().rank() - 1) instanceof StaticDimension dimension
                            ? Long.toString(dimension.size()) : "1", "epsilon", "1e-5"));
            case "Flatten" -> options.putAll(Map.of("startAxis", "1", "endAxis", "-1"));
            case "Reshape", "Expand" -> options.put("shape", input.shape().toString());
            case "Permute" -> options.put("axes", vector(rank, i -> i));
            case "Squeeze" -> options.put("axis", Integer.toString(IntStream.range(0, rank)
                    .filter(i -> input.shape().dimension(i).equals(new StaticDimension(1))).findFirst().orElse(-1)));
            case "ExpandDims" -> options.put("axis", "0");
            case "Tile" -> options.put("repeats", vector(rank, i -> 1));
            case "SliceAxis" -> options.putAll(Map.of("axis", "-1", "start", "0", "step", "1",
                    "end", Long.toString(rank == 0 ? 1 : input.shape().dimension(rank - 1).staticSize().orElse(1))));
            case "Pad" -> options.putAll(Map.of("before", vector(rank, i -> 0), "after", vector(rank, i -> 0),
                    "value", input.dataType() == DataType.BOOL ? "false" : "0"));
            case "Cast" -> options.put("targetType", "FLOAT32");
            case "Sum", "Mean", "Min", "Max", "Prod", "LogSumExp", "Variance", "StandardDeviation", "L1Norm", "L2Norm" ->
                    options.putAll(Map.of("axes", "-1", "keepDimensions", "false"));
            case "Select" -> options.putAll(Map.of("axis", "-1", "index", "0"));
            case "ArgMax", "ArgMin" -> options.putAll(Map.of("axis", "-1", "keepDimensions", "false"));
            case "OneHot" -> options.put("depth", "10");
            case "gather", "gatherElements", "gatherNd" -> {
                inputs = List.of(input, new TensorDescriptor(DataType.INT64, Shape.of(1)));
                if (kind.equals("gatherNd")) options.put("batchDimensions", "0");
                else options.put("axis", "-1");
            }
            case "Full" -> options.putAll(Map.of("shape", input.shape().toString(), "value",
                    input.dataType() == DataType.BOOL ? "false" : "0"));
            case "Iota" -> options.putAll(Map.of("shape", input.shape().toString(), "axis", "-1", "type", "INT64"));
            case "Embedding" -> options.putAll(Map.of("vocabularySize", "128", "embeddingSize", "32"));
            case "RNN", "GRU", "LSTM" -> options.putAll(Map.of("hiddenSize", "32", "direction", "FORWARD", "initialState", "ZERO"));
            case "RNNScan", "GRUScan", "LSTMScan" -> {
                options.putAll(Map.of("hiddenSize", "32", "direction", "FORWARD", "initialState", "ZERO"));
                var batch = rank > 1 ? Shape.ofDimensions(input.shape().dimension(1)) : Shape.of(1);
                inputs = List.of(input, new TensorDescriptor(DataType.INT64, batch));
            }
            case "RNNCell", "GRUCell", "LSTMCell" -> {
                options.put("hiddenSize", "32");
                inputs = kind.equals("LSTMCell") ? List.of(input, input, input) : List.of(input, input);
                if (kind.equals("LSTMCell")) outputs = List.of(input, input);
            }
            case "BidirectionalRNN", "BidirectionalGRU", "BidirectionalLSTM" -> {
                options.putAll(Map.of("hiddenSize", "32", "initialState", "ZERO", "lengthAware", "false"));
                outputs = Collections.nCopies(kind.equals("BidirectionalLSTM") ? 5 : 3, input);
            }
            case "Conv1d", "Conv2d", "Conv3d" -> {
                options.putAll(Map.of("outChannels", "16", "bias", "true", "groups", "1"));
                spatial(options, kind, true);
            }
            case "MaxPool1d", "MaxPool2d", "MaxPool3d", "AveragePool1d", "AveragePool2d", "AveragePool3d" -> {
                spatial(options, kind, false);
                options.put("ceilMode", "false");
            }
            case "LearnedPositions" -> options.putAll(Map.of("maxLength", "512", "explicitPositions", "false", "mask", "false"));
            case "RotaryPositions" -> options.putAll(Map.of("base", "10000", "explicitPositions", "false", "mask", "false"));
            case "FeedForward" -> options.putAll(Map.of("hiddenSize", "64", "activation", "GELU", "bias", "true", "dropout", "0"));
            case "SelfAttention", "CrossAttention" -> {
                options.putAll(Map.of("heads", "1", "bias", "true", "causal", "false", "dropout", "0",
                        "rotary", "false", "rotaryBase", "10000", "mask", "NONE"));
                if (kind.equals("CrossAttention")) inputs = List.of(input, input, input);
            }
            case "TransformerEncoder", "TransformerDecoder" -> options.putAll(Map.of("heads", "1", "feedForwardSize", "64",
                    "dropout", "0", "attentionDropout", "0", "normalization", "LAYER_NORM", "feedForward", "GELU",
                    "rotary", "false", "rotaryBase", "10000", "epsilon", "1e-5", "paddingMask", "false"));
            case "topK" -> { options.putAll(Map.of("k", "1", "axis", "-1")); outputs = List.of(input, input); }
            case "Add", "Subtract", "Multiply", "Divide", "Concat", "Stack" -> {
                inputs = List.of(input, input);
                if (kind.equals("Concat") || kind.equals("Stack")) options.put("axis", "-1");
            }
            default -> { }
        }
        return new ModelStructure(new LayerInfo(name, kind, inputs, outputs, List.of()), List.of(), options);
    }

    private static String vector(int size, IntUnaryOperator element) {
        return IntStream.range(0, size).mapToObj(i -> Integer.toString(element.applyAsInt(i))).collect(Collectors.joining(", "));
    }

    private static void spatial(Map<String, String> options, String kind, boolean convolution) {
        var axes = kind.endsWith("1d") ? List.of("Width") : kind.endsWith("2d")
                ? List.of("Height", "Width") : List.of("Depth", "Height", "Width");
        for (String axis : axes) {
            options.put("kernel" + axis, convolution ? "3" : "2");
            String suffix = kind.equals("Conv1d") ? "" : axis;
            options.put("stride" + suffix, convolution ? "1" : "2");
            options.put("padding" + suffix, "0");
            options.put("dilation" + suffix, "1");
        }
    }

    static boolean fixedInputs(String kind) {
        return switch (kind) {
            case "Subtract", "Divide", "gather", "gatherElements", "gatherNd", "RNNCell", "GRUCell", "LSTMCell" -> true;
            default -> false;
        };
    }

    static String inputLabel(String kind, int port) {
        if (kind.equals("Subtract")) return port == 0 ? "Left" : "Right";
        if (kind.equals("Divide")) return port == 0 ? "Numerator" : "Denominator";
        if (kind.startsWith("gather")) return port == 0 ? "Data" : "Indices";
        if (kind.equals("RNNScan") || kind.equals("GRUScan") || kind.equals("LSTMScan")) {
            if (port == 0) return "Sequence";
            if (port == 1) return "Lengths";
        }
        if (kind.equals("RNNCell") || kind.equals("GRUCell") || kind.equals("LSTMCell"))
            return switch (port) { case 0 -> "Activation"; case 1 -> "Hidden state"; default -> "Cell state"; };
        return "Input " + port;
    }

    static String out(String block, int port) { return "out:" + port + ":" + block; }

    static String local(ModelStructure scope, String name) {
        String path = scope.layer().name();
        int slash = path.lastIndexOf('/');
        if (slash >= 0 && name.startsWith(path.substring(0, slash + 1))) return name.substring(slash + 1);
        return name;
    }

    static ModelStructure wiredSequence(ModelStructure scope) {
        if (scope.layer().kind().equals("Wired")) return scope;
        if (!scope.layer().kind().equals("Sequential") || scope.layer().inputs().size() != 1
                || scope.layer().outputs().size() != 1
                || scope.children().stream().anyMatch(child -> child.layer().inputs().size() != 1 || child.layer().outputs().size() != 1))
            throw new IllegalArgumentException("Explicit connections require a Wired scope or a single-port sequence");
        var children = new ArrayList<ModelStructure>();
        String previous = "in:0";
        for (var child : scope.children()) {
            children.add(attribute(child, "input/0", previous));
            previous = out(local(scope, child.layer().name()), 0);
        }
        var layer = scope.layer();
        var attributes = new LinkedHashMap<>(scope.attributes());
        attributes.put("output/0", previous);
        return new ModelStructure(new LayerInfo(layer.name(), "Wired", layer.inputs(), layer.outputs(), layer.stateNames()),
                children, attributes);
    }

    static List<Source> sources(ModelStructure scope, int before) {
        var sources = new ArrayList<Source>();
        var layer = scope.layer();
        for (int i = 0; i < layer.inputs().size(); i++)
            sources.add(new Source("in:" + i, "Input " + i + " · " + layer.inputs().get(i)));
        for (int i = 0; i < before; i++) {
            var child = scope.children().get(i).layer();
            for (int port = 0; port < child.outputs().size(); port++)
                sources.add(new Source(out(local(scope, child.name()), port),
                        child.name() + " · output " + port + " · " + child.outputs().get(port)));
        }
        return List.copyOf(sources);
    }

    static ModelStructure append(ModelStructure scope, ModelStructure child) {
        var children = new ArrayList<>(scope.children());
        String previous = scope.attributes().get("output/0");
        if (previous != null) child = attribute(child, "input/0", previous);
        children.add(child);
        var next = new ModelStructure(scope.layer(), children, scope.attributes());
        return attribute(next, "output/0", out(local(scope, child.layer().name()), 0));
    }

    static List<Insertion> before(ModelStructure scope, int index) {
        var target = scope.children().get(index);
        var layer = target.layer();
        var choices = new ArrayList<Insertion>();
        for (int port = 0; port < layer.inputs().size(); port++) {
            String attribute = "input/" + port;
            String incoming = target.attributes().get(attribute);
            choices.add(new Insertion(index, layer.inputs().get(port), incoming, index, attribute,
                    inputLabel(layer.kind(), port) + " ← " + displayRef(incoming)));
        }
        return choices;
    }

    static List<Insertion> after(ModelStructure scope, int index) {
        var layer = scope.children().get(index).layer();
        var choices = new ArrayList<Insertion>();
        for (int port = 0; port < layer.outputs().size(); port++) {
            var input = layer.outputs().get(port);
            String source = out(local(scope, layer.name()), port);
            String label = "Output " + port;
            int before = choices.size();
            for (int destination = index + 1; destination < scope.children().size(); destination++) {
                var consumer = scope.children().get(destination);
                for (int slot = 0; slot < consumer.layer().inputs().size(); slot++) {
                    String attribute = "input/" + slot;
                    if (source.equals(consumer.attributes().get(attribute)))
                        choices.add(new Insertion(index + 1, input, source, destination, attribute,
                                label + " → " + local(scope, consumer.layer().name()) + " / " + inputLabel(consumer.layer().kind(), slot)));
                }
            }
            for (int slot = 0; slot < scope.layer().outputs().size(); slot++) {
                String attribute = "output/" + slot;
                if (source.equals(scope.attributes().get(attribute)))
                    choices.add(new Insertion(index + 1, input, source, -1, attribute, label + " → Model output " + slot));
            }
            if (choices.size() == before) choices.add(new Insertion(index + 1, input, source, -1, null, label + " · unconnected"));
        }
        return choices;
    }

    static ModelStructure insert(ModelStructure scope, Insertion insertion, ModelStructure child) {
        var children = new ArrayList<>(scope.children());
        String output = out(local(scope, child.layer().name()), 0);
        if (insertion.destination() >= 0) {
            int target = insertion.destination();
            children.set(target, attribute(children.get(target), insertion.attribute(), output));
        }
        children.add(insertion.index(), attribute(child, "input/0", insertion.source()));
        var next = new ModelStructure(scope.layer(), children, scope.attributes());
        return insertion.attribute() != null && insertion.destination() < 0
                ? attribute(next, insertion.attribute(), output) : next;
    }

    static String displayRef(String reference) {
        if (reference == null) return "unconnected";
        if (reference.startsWith("in:")) return "input " + reference.substring(3);
        if (reference.startsWith("captured:")) return "captured " + reference.substring(9);
        int at = reference.indexOf(':', 4);
        return reference.startsWith("out:") && at > 0 ? reference.substring(at + 1) + " / " + reference.substring(4, at) : reference;
    }

    static ModelStructure remove(ModelStructure scope, int index) {
        var children = new ArrayList<>(scope.children());
        var removed = children.remove(index);
        if (!scope.layer().kind().equals("Wired")) return new ModelStructure(scope.layer(), children, scope.attributes());
        String name = local(scope, removed.layer().name());
        var attributes = withoutWires(scope.attributes(), name);
        return new ModelStructure(scope.layer(), children.stream()
                .map(node -> new ModelStructure(node.layer(), node.children(), withoutWires(node.attributes(), name))).toList(), attributes);
    }

    private static Map<String, String> withoutWires(Map<String, String> source, String name) {
        var attributes = new LinkedHashMap<>(source);
        attributes.entrySet().removeIf(entry -> (entry.getKey().startsWith("input/") || entry.getKey().startsWith("output/"))
                && pointsTo(entry.getValue(), name));
        return attributes;
    }

    private static boolean pointsTo(String reference, String name) {
        int at = reference.indexOf(':', 4);
        return reference.startsWith("out:") && at >= 0 && reference.substring(at + 1).equals(name);
    }

    static ModelStructure repeat(ModelStructure block) {
        var layer = block.layer();
        var names = new LinkedHashMap<String, String>();
        layer.stateNames().forEach(name -> names.put(name, name));
        var body = block.rebase(layer.name() + "/0/", names);
        var ports = new LinkedHashMap<String, String>();
        block.attributes().forEach((key, value) -> { if (key.startsWith("input/")) ports.put(key, value); });
        ports.put("count", "2");
        ports.put("sharing", "factory");
        // Keep the enclosing node name stable so its incoming and outgoing wire refs stay valid.
        return new ModelStructure(new LayerInfo(layer.name(), "Repeat", layer.inputs(), layer.outputs(), layer.stateNames()),
                List.of(body), ports);
    }

    static boolean isRepeatGroup(ModelStructure node) {
        return node.layer().kind().equals("Repeat") && !node.children().isEmpty()
                && "true".equals(node.children().getFirst().attributes().get(REPEAT_GROUP));
    }

    static ModelStructure repeatGroup(ModelStructure scope, int first, int last, String name) {
        var wired = wiredSequence(scope);
        var layers = wired.children().subList(first, last + 1);
        var names = layers.stream().map(layer -> local(wired, layer.layer().name())).toList();
        String inlet = layers.getFirst().attributes().get("input/0");
        String outlet = out(names.getLast(), 0);
        if (inlet == null || names.stream().anyMatch(layer -> pointsTo(inlet, layer)))
            throw new IllegalArgumentException("Connect the first selected layer to a group input.");
        for (int i = 0; i < layers.size(); i++) {
            var layer = layers.get(i);
            if (layer.layer().inputs().size() != 1 || layer.layer().outputs().size() != 1
                    || i > 0 && !out(names.get(i - 1), 0).equals(layer.attributes().get("input/0")))
                throw new IllegalArgumentException("Repeat group requires a connected chain of single-input, single-output layers.");
        }

        String replacement = out(local(wired, name), 0);
        var children = new ArrayList<ModelStructure>();
        for (int i = 0; i < wired.children().size(); i++) {
            if (i >= first && i <= last) continue;
            var child = wired.children().get(i);
            var inputs = redirectGroupOutput(child.attributes(), "input/", names, outlet, replacement);
            children.add(new ModelStructure(child.layer(), child.children(), inputs));
        }
        var outputs = redirectGroupOutput(wired.attributes(), "output/", names, outlet, replacement);

        String prefix = name + "/0/";
        var bodyLayers = new ArrayList<ModelStructure>();
        for (var layer : layers) bodyLayers.add(moveInto(layer, wired, prefix));
        bodyLayers.set(0, attribute(bodyLayers.getFirst(), "input/0", "in:0"));
        var inputs = layers.getFirst().layer().inputs();
        var result = layers.getLast().layer().outputs();
        var body = new ModelStructure(new LayerInfo(prefix + "body", "Wired", inputs, result, List.of()),
                bodyLayers, Map.of(REPEAT_GROUP, "true", "output/0", outlet));
        children.add(first, new ModelStructure(new LayerInfo(name, "Repeat", inputs, result, List.of()),
                List.of(body), Map.of("input/0", inlet, "count", "2", "sharing", "factory")));
        return new ModelStructure(wired.layer(), children, outputs);
    }

    private static Map<String, String> redirectGroupOutput(Map<String, String> attributes, String ports,
                                                           List<String> group, String outlet, String replacement) {
        var rewritten = new LinkedHashMap<>(attributes);
        rewritten.replaceAll((key, reference) -> {
            if (!key.startsWith(ports)) return reference;
            if (reference.equals(outlet)) return replacement;
            if (group.stream().anyMatch(name -> pointsTo(reference, name)))
                throw new IllegalArgumentException("A layer outside the group uses an intermediate result. Select a group with one exit.");
            return reference;
        });
        return rewritten;
    }

    private static ModelStructure moveInto(ModelStructure node, ModelStructure scope, String prefix) {
        var layer = node.layer();
        var moved = new LayerInfo(prefix + local(scope, layer.name()), layer.kind(), layer.inputs(), layer.outputs(), layer.stateNames());
        return new ModelStructure(moved, node.children().stream().map(child -> moveInto(child, scope, prefix)).toList(), node.attributes());
    }
}
