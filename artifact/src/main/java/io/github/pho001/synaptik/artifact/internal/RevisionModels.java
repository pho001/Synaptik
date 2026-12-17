package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.internal.LegacyModelTrace;
import io.github.pho001.synaptik.nn.layers.Selection;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.layers.control.Merging;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.function.BiFunction;

/** Materializes a detached NN definition through the public NN and tensor constructors. */
public final class RevisionModels {
    private static final String FROZEN = "revision/frozen/";
    private static final int MAX_REPEAT = 4096;
    // These standalone factories stored a leaf and accepted the original input dtype under every policy.
    private static final Set<String> EXACT_INPUT_LEAVES =
            Set.of("identity", "ReLU", "Tanh", "Sigmoid", "gelu", "geluTanhApproximation", "silu", "leakyRelu", "elu",
                    "softplus", "min", "max", "prod", "squeeze", "expandDims", "permute", "reshape", "expand", "Flatten",
                    "tile", "sliceAxis", "pad", "cast", "zerosLike", "onesLike", "full", "iota",
                    "select", "oneHot", "argMax", "argMin",
                    "MaxPool1d", "MaxPool2d", "MaxPool3d", "AveragePool1d", "AveragePool2d", "AveragePool3d",
                    "globalMaxPool1d", "globalMaxPool2d", "globalMaxPool3d");
    private static final Set<String> AUTOCAST_SENSITIVE_LEAVES =
            Set.of("softmax", "logSoftmax", "sum", "mean", "logSumExp", "variance", "standardDeviation", "l1Norm", "l2Norm",
                    "globalAveragePool1d", "globalAveragePool2d", "globalAveragePool3d");

    enum ActivationVersion { CURRENT, BEFORE_ELU_WIDENING, BEFORE_STRICT_NEGATIVE, BEFORE_SOFTPLUS_FIX }

    private final ActivationVersion activations;

    private RevisionModels(ActivationVersion activations) {
        this.activations = activations;
    }

    public static ModelStructure importDefinition(ModelArtifact source) {
        ModelStructure root = source.program().structure().orElseThrow();
        var attributes = new LinkedHashMap<>(root.attributes());
        attributes.putIfAbsent("precision", precisionFor(source).name());
        source.program().training().ifPresent(training -> {
            var selected = new HashSet<>(training.parameters());
            for (StateEntry state : training.modelSchema().entries()) {
                if (state.role() != StateRole.PARAMETER) continue;
                if (selected.contains(state.name())) attributes.remove(FROZEN + state.name());
                else attributes.put(FROZEN + state.name(), "true");
            }
        });
        return enrich(new ModelStructure(root.layer(), root.children(), attributes), entries(source.state().schema()));
    }

    private static ModelStructure enrich(ModelStructure node, Map<String, StateEntry> state) {
        var attributes = RevisionLayers.options(node);
        var kernelAxes = switch (node.layer().kind()) {
            case "Conv1d" -> List.of("Width");
            case "Conv2d" -> List.of("Height", "Width");
            case "Conv3d" -> List.of("Depth", "Height", "Width");
            default -> List.<String>of();
        };
        if (!kernelAxes.isEmpty()) {
            node.layer().stateNames().stream().filter(name -> name.endsWith("/weight")).map(state::get)
                    .filter(entry -> entry != null && entry.descriptor().shape().rank() == kernelAxes.size() + 2)
                    .findFirst().ifPresent(weight -> {
                        var shape = weight.descriptor().shape();
                        attributes.putIfAbsent("outChannels", Long.toString(((StaticDimension) shape.dimension(0)).size()));
                        for (int i = 0; i < kernelAxes.size(); i++)
                            attributes.putIfAbsent("kernel" + kernelAxes.get(i), Long.toString(((StaticDimension) shape.dimension(i + 2)).size()));
                    });
        }
        return new ModelStructure(node.layer(), node.children().stream().map(child -> enrich(child, state)).toList(), attributes);
    }

    public static ModelStructure empty(List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        if (inputs.isEmpty()) throw new IllegalArgumentException("Declare at least one model input");
        var attributes = new LinkedHashMap<String, String>();
        attributes.put("precision", precision.name());
        for (int i = 0; i < inputs.size(); i++) attributes.put("output/" + i, "in:" + i);
        return new ModelStructure(new LayerInfo("model", "Wired", inputs, inputs, List.of()), List.of(), attributes);
    }

    public static Model build(ModelStructure definition) {
        return new RevisionModels(ActivationVersion.CURRENT).buildDefinition(definition);
    }

    public static boolean matchesInference(ModelStructure definition, StatefulGraph saved) {
        if (RevisionCapture.matches(build(definition), saved)) return true;
        boolean hasScan = containsLayer(definition, "Scan");
        boolean hasWhile = containsLayer(definition, "While");
        // Each Java loop could trace inference through children already captured as authored graphs.
        if (hasScan && matchesLegacyTrace(definition, saved, LegacyModelTrace.Mode.SCAN)) return true;
        if (hasWhile && matchesLegacyTrace(definition, saved, LegacyModelTrace.Mode.WHILE)) return true;
        if ((hasScan || hasWhile) && matchesLegacyTrace(definition, saved, LegacyModelTrace.Mode.JAVA)) return true;
        if (hasRecurrentFactory(definition) && matchesLegacyTrace(definition, saved, LegacyModelTrace.Mode.RECURRENT)) return true;
        boolean hasTransformer = containsLayer(definition, "FeedForward") || containsLayer(definition, "TransformerEncoder")
                || containsLayer(definition, "TransformerDecoder");
        if (hasTransformer && matchesLegacyTrace(definition, saved, LegacyModelTrace.Mode.TRANSFORMERS)) return true;
        if ((hasTransformer || containsLayer(definition, "SelfAttention") || containsLayer(definition, "CrossAttention"))
                && matchesLegacyTrace(definition, saved, LegacyModelTrace.Mode.BLOCKS)) return true;
        if ((containsLayer(definition, "RotaryPositions") || containsLayer(definition, "LearnedPositions"))
                && matchesLegacyTrace(definition, saved, LegacyModelTrace.Mode.POSITIONS)) return true;
        return matchesHistoricalActivations(definition, saved);
    }

    private static boolean hasRecurrentFactory(ModelStructure definition) {
        return LegacyModelTrace.recurrentFactory(definition.layer().kind())
                || definition.children().stream().anyMatch(RevisionModels::hasRecurrentFactory);
    }

    private static boolean matchesLegacyTrace(ModelStructure definition, StatefulGraph saved, LegacyModelTrace.Mode mode) {
        return LegacyModelTrace.evaluate(mode, () ->
                RevisionCapture.matches(build(definition), saved) || matchesHistoricalActivations(definition, saved));
    }

    private static boolean matchesHistoricalActivations(ModelStructure definition, StatefulGraph saved) {
        // Verify the whole old graph before admitting its layers for a new revision.
        boolean hasElu = containsLayer(definition, "elu");
        if (hasElu) {
            var previous = new RevisionModels(ActivationVersion.BEFORE_ELU_WIDENING);
            if (RevisionCapture.matches(previous.buildDefinition(definition), saved)) return true;
        }
        if (hasElu || containsLayer(definition, "leakyRelu")) {
            var previous = new RevisionModels(ActivationVersion.BEFORE_STRICT_NEGATIVE);
            if (RevisionCapture.matches(previous.buildDefinition(definition), saved)) return true;
        }
        if (!containsLayer(definition, "softplus")) return false;
        var previous = new RevisionModels(ActivationVersion.BEFORE_SOFTPLUS_FIX);
        return RevisionCapture.matches(previous.buildDefinition(definition), saved);
    }

    private static boolean containsLayer(ModelStructure node, String kind) {
        return kind.equalsIgnoreCase(node.layer().kind())
                || node.children().stream().anyMatch(child -> containsLayer(child, kind));
    }

    private Model buildDefinition(ModelStructure definition) {
        var precision = PrecisionPolicy.valueOf(definition.attributes().getOrDefault("precision", "FLOAT32"));
        var model = materialize(definition, "", definition.layer().inputs(), precision, InitializationOptions.defaults(0));
        var selected = model.trainableParameters().stream()
                .filter(name -> !RevisionLayers.flag(definition.attributes(), FROZEN + name, false)).toList();
        model = model.withTrainableParameters(selected);
        var structure = enrich(model.structure(), entries(model.schema()));
        var attributes = new LinkedHashMap<>(structure.attributes());
        attributes.put("precision", precision.name());
        for (String name : model.parameters()) if (!selected.contains(name)) attributes.put(FROZEN + name, "true");
        return model.withInspection(model.layers(), new ModelStructure(structure.layer(), structure.children(), attributes));
    }

    private Model materialize(ModelStructure node, String prefix, List<TensorDescriptor> inputs,
                              PrecisionPolicy precision, InitializationOptions inherited) {
        String name = local(node.layer().name(), prefix);
        String kind = node.layer().kind();
        var initialization = RevisionInitialization.options(node, inherited);
        Model result = switch (kind) {
            case "Sequential" -> sequence(node, prefix, inputs, precision, initialization);
            case "Wired" -> wired(node, prefix, inputs, precision, initialization);
            case "Repeat" -> {
                var repeat = repeatOptions(node);
                yield repeat.shared() ? ControlFlow.repeat(name, repeat.count(), repeatBody(node, 0, inputs, precision, initialization))
                        : ControlFlow.repeat(name, repeat.count(), index -> repeatBody(node, index, inputs, precision, initialization));
            }
            case "Conditional" -> {
                requireChildren(node, 3);
                yield ControlFlow.conditional(name,
                        materialize(node.children().get(0), node.layer().name() + "/predicate/", inputs, precision, initialization),
                        materialize(node.children().get(1), node.layer().name() + "/true/", inputs, precision, initialization),
                        materialize(node.children().get(2), node.layer().name() + "/false/", inputs, precision, initialization));
            }
            case "While" -> {
                var loop = whileParts(node, inputs, precision, initialization);
                yield ControlFlow.whileLoop(name, loop.carryCount(), loop.condition(), loop.body());
            }
            case "Scan" -> {
                var scan = scanParts(node, precision, initialization);
                int carries = scan.carryCount();
                yield ControlFlow.scan(name, scan.body(), carries,
                        inputs.subList(carries, Math.addExact(carries, scan.sequenceCount())),
                        scan.sequenceAxis(), scan.reverse());
            }
            case "topK" -> Selection.topK(name, inputs.getFirst(), RevisionLayers.number(node.attributes(), "k"),
                    RevisionLayers.integer(node.attributes(), "axis", -1), precision);
            case "Projection" -> unwrapLoopProjection(node) == node ? unary(topKProjection(node), name, inputs, precision)
                    : block(node, prefix, inputs, precision, initialization);
            case "TransformerEncoder", "TransformerDecoder", "SelfAttention", "CrossAttention" -> {
                Model model = RevisionLayers.attentionBlock(node, name, inputs, precision, initialization);
                if (!model.inputDescriptors().equals(inputs))
                    throw new IllegalArgumentException(name + " needs inputs " + model.inputDescriptors());
                yield model;
            }
            case "Add", "Subtract", "Multiply", "Divide", "Concat", "Stack", "Greater" -> merge(node, name, inputs, precision);
            case "Clip", "Log", "Exp", "Expm1", "ScaleShift", "topKValues", "topKIndices" ->
                    unary(node, name, inputs, precision);
            case "gather", "gatherElements", "gatherNd" -> gather(node, name, inputs, precision);
            case "LearnedPositions", "RotaryPositions", "RNNCell", "GRUCell", "LSTMCell",
                    "BidirectionalRNN", "BidirectionalGRU", "BidirectionalLSTM" ->
                    RevisionLayers.multiplePorts(node, name, inputs, precision, initialization);
            default -> block(node, prefix, inputs, precision, initialization);
        };
        return RevisionInitialization.preserve(result, node);
    }

    private static void requireChildren(ModelStructure node, int count) {
        if (node.children().size() != count)
            throw new IllegalArgumentException(node.layer().kind() + " needs " + count + " child blocks");
    }

    private static ModelStructure topKProjection(ModelStructure node) {
        if (node.children().isEmpty() || !node.children().getFirst().layer().kind().equals("topK"))
            throw new IllegalArgumentException("Unsupported NN projection at " + node.layer().name());
        String kind = switch (RevisionLayers.integer(node.attributes(), "outputIndex", 0)) {
            case 0 -> "topKValues";
            case 1 -> "topKIndices";
            default -> throw new IllegalArgumentException("Invalid topK output at " + node.layer().name());
        };
        var layer = node.layer();
        return new ModelStructure(new LayerInfo(layer.name(), kind, layer.inputs(), layer.outputs(), layer.stateNames()),
                List.of(), node.children().getFirst().attributes());
    }

    private static Model unary(ModelStructure node, String name, List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        if (inputs.size() != 1) throw new IllegalArgumentException(name + " needs one connected input");
        var options = node.attributes();
        var model = Model.define(precision, inputs, new StateSchema(List.of()), Map.of(), (values, state, mode) -> {
            var value = values.getFirst();
            var type = value.descriptor().dataType();
            return ForwardResult.of(switch (node.layer().kind()) {
                case "Clip" -> {
                    String lower = options.getOrDefault("minimum", "0");
                    String upper = options.getOrDefault("maximum", "1");
                    if (!(Double.parseDouble(lower) <= Double.parseDouble(upper)))
                        throw new IllegalArgumentException(name + " needs minimum ≤ maximum");
                    yield value.maximum(RevisionLayers.scalar(lower, type)).minimum(RevisionLayers.scalar(upper, type));
                }
                case "Log" -> value.log();
                case "Exp" -> value.exp();
                case "Expm1" -> value.expm1();
                case "ScaleShift" -> value.mul(RevisionLayers.scalar(options.getOrDefault("scale", "1"), type))
                        .add(RevisionLayers.scalar(options.getOrDefault("offset", "0"), type));
                case "topKValues", "topKIndices" -> {
                    var top = value.topK(RevisionLayers.number(options, "k"), RevisionLayers.integer(options, "axis", -1));
                    yield node.layer().kind().equals("topKValues") ? top.values() : top.indices();
                }
                default -> throw new IllegalArgumentException("Unknown unary operation");
            });
        });
        var info = new LayerInfo(name, node.layer().kind(), inputs, model.outputDescriptors(), List.of());
        return model.withInspection(List.of(info), new ModelStructure(info, List.of(), options));
    }

    private Model sequence(ModelStructure node, String prefix, List<TensorDescriptor> inputs,
                           PrecisionPolicy precision, InitializationOptions initialization) {
        boolean exactInput = RevisionLayers.flag(node.attributes(), "exactInput", false);
        var builder = configuredBuilder(inputs.getFirst(), precision, initialization, exactInput);
        boolean lengths = node.children().stream().anyMatch(RevisionModels::lengthAware);
        int next = lengths ? 2 : 1;
        var named = new HashSet<String>();
        while (next < inputs.size() && node.attributes().containsKey("inputName/" + next)) {
            String side = node.attributes().get("inputName/" + next);
            builder.input(side, inputs.get(next++));
            named.add(side);
        }
        // Older sequences recorded side input names only on the layers using them.
        for (var child : node.children()) for (String side : RevisionLayers.sides(unwrapLoopProjection(child))) {
            if (named.add(side)) {
                if (next >= inputs.size()) throw new IllegalArgumentException("Missing input descriptor for " + side);
                builder.input(side, inputs.get(next++));
            }
        }
        if (node.children().isEmpty()) builder.identity();
        appendSequence(builder, node, prefix, precision, initialization);
        var model = builder.build();
        if (!model.inputDescriptors().equals(inputs))
            throw new IllegalArgumentException("The reconstructed sequence has a different input boundary");
        return model;
    }

    private static boolean lengthAware(ModelStructure node) {
        return switch (node.layer().kind()) {
            case "RNNScan", "GRUScan", "LSTMScan" -> true;
            default -> false;
        };
    }

    private void appendSequence(ModelBuilder builder, ModelStructure sequence, String prefix,
                                PrecisionPolicy precision, InitializationOptions initialization) {
        for (ModelStructure node : sequence.children()) {
            String name = local(node.layer().name(), prefix);
            var step = unwrapLoopProjection(node);
            switch (step.layer().kind()) {
                case "Merging" -> appendMerging(builder, node, name, precision, RevisionInitialization.options(node, initialization));
                case "Repeat", "While", "Scan" -> appendLoop(builder, name, node, step, precision, initialization);
                case "Residual" -> {
                    requireChildren(node, 2);
                    var child = node.children().getFirst();
                    var settings = RevisionInitialization.options(node, initialization);
                    builder.residual(name, materialize(child, node.layer().name() + "/", node.layer().inputs(), precision, settings));
                }
                case "Projection" -> RevisionLayers.append(builder, topKProjection(node), name, activations);
                case "Sequential", "Wired", "Conditional" ->
                        builder.then(name, materialize(node, prefix, node.layer().inputs(), precision, initialization), RevisionLayers.sides(node));
                default -> {
                    RevisionInitialization.named(builder, name, node);
                    RevisionLayers.append(builder, node, name, activations);
                }
            }
        }
    }

    private void appendMerging(ModelBuilder builder, ModelStructure node, String name, PrecisionPolicy precision,
                               InitializationOptions initialization) {
        var sides = RevisionLayers.sides(node);
        if (sides.length > 0) {
            // then(scope, child, sides) prepends the scope to the child's own name.
            int split = name.lastIndexOf('/');
            if (split < 0) throw new IllegalArgumentException("Missing model scope for merge " + name);
            Model child = merging(node, name.substring(split + 1), node.layer().inputs(), precision, initialization);
            builder.then(name.substring(0, split), child, sides);
            return;
        }
        var fork = builder.fork(name);
        for (ModelStructure branch : node.children()) {
            if (!branch.layer().kind().equals("Branch")) continue;
            requireChildren(branch, 1);
            var body = branch.children().getFirst();
            String label = local(branch.layer().name(), node.layer().name() + "/");
            var settings = RevisionInitialization.options(branch, initialization);
            if (body.layer().kind().equals("Sequential")) {
                var defaults = RevisionInitialization.options(body, settings);
                fork.branch(label, nested -> {
                    nested.weights(defaults.weights()).biases(defaults.biases());
                    appendSequence(nested, body, branch.layer().name() + "/", precision, defaults);
                });
            } else {
                fork.branch(label, materialize(body, branch.layer().name() + "/", body.layer().inputs(), precision, settings));
            }
        }
        switch (node.attributes().getOrDefault("operation", "")) {
            case "ADD" -> fork.add();
            case "MULTIPLY" -> fork.multiply();
            case "CONCAT" -> fork.concat(RevisionLayers.integer(node.attributes(), "axis", -1));
            case "STACK" -> fork.stack(RevisionLayers.integer(node.attributes(), "axis", 0));
            default -> throw new IllegalArgumentException("Unsupported merge at " + node.layer().name());
        }
    }

    private Model merging(ModelStructure node, String name, List<TensorDescriptor> inputs,
                          PrecisionPolicy precision, InitializationOptions initialization) {
        var branches = new ArrayList<Merging.Branch>();
        for (var branch : node.children()) {
            if (!branch.layer().kind().equals("Branch")) continue;
            requireChildren(branch, 1);
            var label = local(branch.layer().name(), node.layer().name() + "/");
            var settings = RevisionInitialization.options(branch, initialization);
            var body = materialize(branch.children().getFirst(), branch.layer().name() + "/", inputs, precision, settings);
            if (!body.inputDescriptors().equals(inputs))
                throw new IllegalArgumentException("Merge branch " + label + " must accept inputs " + inputs);
            branches.add(new Merging.Branch(label, body));
        }
        return switch (node.attributes().getOrDefault("operation", "")) {
            case "ADD" -> Merging.add(name, branches);
            case "MULTIPLY" -> Merging.multiply(name, branches);
            case "CONCAT" -> Merging.concat(name, RevisionLayers.integer(node.attributes(), "axis", -1), branches);
            case "STACK" -> Merging.stack(name, RevisionLayers.integer(node.attributes(), "axis", 0), branches);
            default -> throw new IllegalArgumentException("Unsupported merge at " + node.layer().name());
        };
    }

    private record Repeat(int count, boolean shared) {}

    private static ModelStructure unwrapLoopProjection(ModelStructure node) {
        if (!node.layer().kind().equals("Projection") || node.children().isEmpty()) return node;
        var step = node.children().getFirst();
        switch (step.layer().kind()) {
            case "Repeat", "While", "Scan" -> {}
            default -> { return node; }
        }
        requireChildren(node, 2);
        if (!node.children().getLast().layer().kind().equals("Select"))
            throw new IllegalArgumentException("Expected an output selector at " + node.layer().name());
        return step;
    }

    private record WhileParts(int carryCount, Model condition, Model body) {}

    private WhileParts whileParts(ModelStructure node, List<TensorDescriptor> inputs,
                                  PrecisionPolicy precision, InitializationOptions initialization) {
        requireChildren(node, 2);
        String scope = node.layer().name() + "/";
        return new WhileParts(RevisionLayers.integer(node.attributes(), "carryCount", 1),
                materialize(node.children().getFirst(), scope + "condition/", inputs, precision, initialization),
                materialize(node.children().getLast(), scope + "body/", inputs, precision, initialization));
    }

    private record ScanParts(Model body, int carryCount, int sequenceCount, int sequenceAxis, boolean reverse) {}

    private ScanParts scanParts(ModelStructure node, PrecisionPolicy precision, InitializationOptions initialization) {
        requireChildren(node, 1);
        var body = node.children().getFirst();
        var attributes = node.attributes();
        return new ScanParts(
                materialize(body, node.layer().name() + "/step/", body.layer().inputs(), precision, initialization),
                RevisionLayers.integer(attributes, "carryCount", 0),
                RevisionLayers.integer(attributes, "sequenceCount", 1),
                RevisionLayers.integer(attributes, "sequenceAxis", 0),
                RevisionLayers.flag(attributes, "reverse", false));
    }

    private void appendLoop(ModelBuilder builder, String name, ModelStructure node, ModelStructure step,
                            PrecisionPolicy precision, InitializationOptions initialization) {
        var sides = RevisionLayers.sides(step);
        boolean projected = node != step;
        int port = 0;
        if (projected) {
            port = RevisionLayers.integer(node.attributes(), "outputIndex", 0);
            initialization = RevisionInitialization.options(node, initialization);
            if (!node.layer().name().equals(step.layer().name())) {
                // The scope of then(scope, loop, port, sides) is not part of the child loop's local name.
                var child = materialize(step, node.layer().name() + "/", step.layer().inputs(), precision, initialization);
                builder.then(name, child, port, sides);
                return;
            }
        }
        var settings = RevisionInitialization.options(step, initialization);
        switch (step.layer().kind()) {
            case "Repeat" -> {
                var options = repeatOptions(step);
                BiFunction<List<TensorDescriptor>, Integer, Model> body =
                        (inputs, index) -> repeatBody(step, index, inputs, precision, settings);
                if (projected) builder.repeat(name, options.count(), options.shared(), body, port, sides);
                else builder.repeat(name, options.count(), options.shared(), body, sides);
            }
            case "While" -> {
                var loop = whileParts(step, step.layer().inputs(), precision, settings);
                if (projected) builder.whileLoop(name, loop.carryCount(), loop.condition(), loop.body(), port, sides);
                else builder.whileLoop(name, loop.carryCount(), loop.condition(), loop.body(), sides);
            }
            case "Scan" -> {
                var scan = scanParts(step, precision, settings);
                if (!projected && scan.carryCount() == 0 && scan.sequenceCount() == 1
                        && scan.sequenceAxis() == 0 && !scan.reverse())
                    builder.scan(name, scan.body(), sides);
                else
                    builder.scan(name, scan.body(), scan.carryCount(), scan.sequenceCount(), scan.sequenceAxis(),
                            scan.reverse(), port, sides);
            }
            default -> throw new IllegalArgumentException("Expected a loop at " + step.layer().name());
        }
    }

    private static Repeat repeatOptions(ModelStructure node) {
        int count = RevisionLayers.integer(node.attributes(), "count", node.children().size());
        boolean shared = switch (node.attributes().getOrDefault("sharing", "factory")) {
            case "shared" -> true;
            case "factory" -> false;
            default -> throw new IllegalArgumentException("Repeat sharing must be shared or factory");
        };
        int minimum = shared ? 0 : 1;
        if (count < minimum || count > MAX_REPEAT)
            throw new IllegalArgumentException("Repeat count must be between " + minimum + " and " + MAX_REPEAT);
        if (count > 0 && node.children().isEmpty()) throw new IllegalArgumentException("Repeat needs a body");
        return new Repeat(count, shared);
    }

    private Model repeatBody(ModelStructure node, int index, List<TensorDescriptor> inputs,
                             PrecisionPolicy precision, InitializationOptions initialization) {
        if (node.children().isEmpty()) {
            // A zero-count shared repeat stores only its tuple boundary.
            return Model.define(precision, inputs, new StateSchema(List.of()), Map.of(),
                    (values, state, mode) -> ForwardResult.of(values));
        }
        int existing = index < node.children().size() ? index : 0;
        var body = node.children().get(existing);
        String bodyPrefix = node.layer().name() + "/" + existing + "/";
        Model restored = materialize(body, bodyPrefix, inputs, precision, initialization);
        if (index != 0) {
            // Independent copies get distinct initializer streams.
            for (var entry : restored.initializations().entrySet()) {
                var recipe = entry.getValue();
                restored = restored.withInitialization(entry.getKey(), recipe.initializer(),
                        recipe.seed() + 0x9E3779B97F4A7C15L * index);
            }
        }
        return restored;
    }

    private Model block(ModelStructure node, String prefix, List<TensorDescriptor> inputs,
                        PrecisionPolicy precision, InitializationOptions initialization) {
        if (inputs.isEmpty()) throw new IllegalArgumentException("Connect an input to " + node.layer().name());
        var kind = node.layer().kind();
        String name = local(node.layer().name(), prefix);
        if (kind.equals("Merging") && inputs.size() > 1)
            return merging(node, name, inputs, precision, initialization);
        var step = unwrapLoopProjection(node);
        var builder = configuredBuilder(inputs.getFirst(), precision, initialization,
                step != node || EXACT_INPUT_LEAVES.contains(kind) || AUTOCAST_SENSITIVE_LEAVES.contains(kind));
        String[] sides = RevisionLayers.sides(step);
        for (int i = 0; i < sides.length; i++) {
            if (i + 1 >= inputs.size()) throw new IllegalArgumentException("Connect input " + (i + 1) + " of " + node.layer().name());
            builder.input(sides[i], inputs.get(i + 1));
        }
        if (step != node) appendLoop(builder, name, node, step, precision, initialization);
        else if (kind.equals("Merging")) appendMerging(builder, node, name, precision, initialization);
        else RevisionLayers.append(builder, node, name, activations);
        Model model = builder.build();
        if (!model.inputDescriptors().equals(inputs))
            throw new IllegalArgumentException(node.layer().name() + " needs inputs " + model.inputDescriptors());
        var layer = model.structure().children().getFirst();
        return model.withInspection(model.layers(), layer);
    }

    private static ModelBuilder configuredBuilder(TensorDescriptor input, PrecisionPolicy precision,
                                                  InitializationOptions initialization, boolean exactInput) {
        var builder = Model.builder();
        if (exactInput) builder.inputExact(input);
        else builder.input(input);
        return RevisionInitialization.configure(builder.precision(precision), initialization);
    }

    private static Model merge(ModelStructure node, String name, List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        if (Set.of("Subtract", "Divide", "Greater").contains(node.layer().kind()) && inputs.size() != 2)
            throw new IllegalArgumentException(name + " needs exactly two connected inputs");
        if (inputs.size() < 2) throw new IllegalArgumentException(name + " needs at least two connected inputs");
        int axis = RevisionLayers.integer(node.attributes(), "axis", -1);
        Model model = Model.define(precision, inputs, new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(switch (node.layer().kind()) {
                    case "Add" -> values.stream().reduce(Tensor::add).orElseThrow();
                    case "Subtract" -> values.getFirst().sub(values.getLast());
                    case "Multiply" -> values.stream().reduce(Tensor::mul).orElseThrow();
                    case "Divide" -> values.getFirst().div(values.getLast());
                    case "Greater" -> values.getFirst().greaterThan(values.getLast());
                    case "Concat" -> Tensor.concat(axis, values.toArray(Tensor[]::new));
                    case "Stack" -> Tensor.stack(axis, values.toArray(Tensor[]::new));
                    default -> throw new IllegalArgumentException("Unknown merge");
                }));
        var info = new LayerInfo(name, node.layer().kind(), inputs, model.outputDescriptors(), List.of());
        return model.withInspection(List.of(info), new ModelStructure(info, List.of(), node.attributes()));
    }

    private Model gather(ModelStructure node, String name, List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        if (inputs.size() != 2) throw new IllegalArgumentException(name + " needs data and indices");
        // Standalone factories and Wired blocks supply indices by position. The builder needs a local name.
        var attributes = new LinkedHashMap<>(node.attributes());
        String indices = attributes.computeIfAbsent("input/1", ignored -> "indices");
        var builder = Model.builder().inputExact(inputs.getFirst()).input(indices, inputs.get(1)).precision(precision);
        RevisionLayers.append(builder, new ModelStructure(node.layer(), List.of(), attributes), name, activations);
        var model = builder.build();
        var layer = new ModelStructure(model.layers().getFirst(), List.of(), node.attributes());
        return model.withInspection(model.layers(), layer);
    }

    private record Port(String block, int index) {
        static Port parse(String value) {
            if (value == null) throw new IllegalArgumentException("Port is disconnected");
            if (value.startsWith("in:")) return new Port(null, Integer.parseInt(value.substring(3)));
            if (value.startsWith("out:")) {
                int end = value.indexOf(':', 4);
                if (end > 4) return new Port(value.substring(end + 1), Integer.parseInt(value.substring(4, end)));
            }
            throw new IllegalArgumentException("Invalid or disconnected port: " + value);
        }
        <T> T resolve(List<T> inputs, Map<String, List<T>> values) {
            var ports = block == null ? inputs : values.get(block);
            if (ports == null || index < 0 || index >= ports.size())
                throw new IllegalArgumentException("Unavailable port " + (block == null ? "input" : block) + " / " + index);
            return ports.get(index);
        }
    }

    private record WiredBlock(String name, Model model, List<Port> connections) {}

    private Model wired(ModelStructure node, String prefix, List<TensorDescriptor> inputs,
                        PrecisionPolicy precision, InitializationOptions initialization) {
        var children = new ArrayList<ModelStructure>();
        var blocks = new ArrayList<WiredBlock>();
        var values = new HashMap<String, List<TensorDescriptor>>();
        var schemaEntries = new LinkedHashMap<String, StateEntry>();
        var stateInputs = new LinkedHashMap<String, Tensor>();
        var initializers = new LinkedHashMap<String, Model.Initialization>();
        for (ModelStructure child : node.children()) {
            String name = local(child.layer().name(), prefix);
            if (values.containsKey(name)) throw new IllegalArgumentException("Duplicate block " + child.layer().name());
            List<Port> connections = ports(child.attributes(), "input/", child.layer().inputs().size());
            List<TensorDescriptor> boundary = connections.stream().map(port -> port.resolve(inputs, values)).toList();
            var options = new LinkedHashMap<>(child.attributes());
            options.keySet().removeIf(key -> key.startsWith("input/"));
            Model model = materialize(new ModelStructure(child.layer(), child.children(), options), prefix, boundary, precision, initialization);
            values.put(name, model.outputDescriptors());
            blocks.add(new WiredBlock(name, model, connections));
            for (StateEntry state : model.schema().entries()) {
                if (schemaEntries.putIfAbsent(state.name(), state) != null)
                    throw new IllegalArgumentException("State name is used by two blocks: " + state.name());
                stateInputs.put(state.name(), model.stateInputs().get(state.name()));
            }
            initializers.putAll(model.initializations());
            var structure = model.structure();
            var attributes = new LinkedHashMap<>(structure.attributes());
            for (int i = 0; i < connections.size(); i++) attributes.put("input/" + i, child.attributes().get("input/" + i));
            var info = new LayerInfo(name, structure.layer().kind(), boundary,
                    model.outputDescriptors(), structure.layer().stateNames());
            children.add(new ModelStructure(info, structure.children(), attributes));
        }
        List<Port> publications = ports(node.attributes(), "output/", node.layer().outputs().size());
        publications.forEach(port -> port.resolve(inputs, values));
        var schema = new StateSchema(new ArrayList<>(schemaEntries.values()));
        Model model = Model.define(precision, inputs, schema, stateInputs, initializers,
                (actual, state, mode) -> runWired(blocks, publications, actual, state, mode));
        var trainable = blocks.stream().flatMap(block -> block.model().trainableParameters().stream()).toList();
        var root = new LayerInfo(local(node.layer().name(), prefix), "Wired", inputs, model.outputDescriptors(),
                schema.entries().stream().map(StateEntry::name).toList());
        return model.withTrainableParameters(trainable).withInspection(children.stream().map(ModelStructure::layer).toList(),
                new ModelStructure(root, children, node.attributes()));
    }

    private static ForwardResult runWired(List<WiredBlock> blocks, List<Port> publications,
                                          List<Tensor> inputs, Map<String, Tensor> state, ForwardMode mode) {
        var values = new HashMap<String, List<Tensor>>();
        var updates = new LinkedHashMap<String, Tensor>();
        for (var block : blocks) {
            var actual = block.connections().stream().map(port -> port.resolve(inputs, values)).toList();
            var bound = new LinkedHashMap<String, Tensor>();
            for (var entry : block.model().schema().entries()) bound.put(entry.name(), state.get(entry.name()));
            var forward = block.model().forward(actual, bound, mode);
            values.put(block.name(), forward.outputs());
            updates.putAll(forward.updates());
        }
        return new ForwardResult(publications.stream().map(port -> port.resolve(inputs, values)).toList(), updates);
    }

    private static List<Port> ports(Map<String, String> attributes, String prefix, int count) {
        var result = new ArrayList<Port>(count);
        for (int i = 0; i < count; i++) {
            try { result.add(Port.parse(attributes.get(prefix + i))); }
            catch (IllegalArgumentException failure) {
                throw new IllegalArgumentException("Connect " + prefix + i + ": " + failure.getMessage(), failure);
            }
        }
        return List.copyOf(result);
    }

    private static String local(String name, String prefix) {
        if (!name.startsWith(prefix)) throw new IllegalArgumentException("Block " + name + " is outside " + prefix);
        String result = name.substring(prefix.length());
        StateEntry.validateName(result);
        return result;
    }

    private static PrecisionPolicy precisionFor(ModelArtifact source) {
        var structure = source.program().structure();
        if (structure.isPresent()) {
            var root = structure.orElseThrow();
            var declared = root.attributes().get("precision");
            if (declared == null && root.layer().kind().equals("Merging")) {
                // Standalone merges store their common policy on the branch models.
                declared = root.children().stream().filter(branch -> branch.layer().kind().equals("Branch"))
                        .flatMap(branch -> branch.children().stream()).map(body -> body.attributes().get("precision"))
                        .filter(Objects::nonNull).findFirst().orElse(null);
            }
            for (var policy : PrecisionPolicy.values()) if (policy.name().equals(declared)) return policy;
            // Legacy standalone layers omitted the policy. Choose one that reproduces the saved output dtype.
            var layer = root.layer();
            if (LegacyModelTrace.recurrentFactory(layer.kind())) {
                // A recurrent factory uses canonical state for its carry inputs and emits its compute dtype.
                var parameter = source.state().schema().entries().stream().filter(entry -> entry.role() == StateRole.PARAMETER)
                        .findFirst().orElse(null);
                if (parameter != null) {
                    var inference = source.program().inference().graph();
                    var output = inference.graph().value(inference.forwardOutputs().getFirst()).descriptor().dataType();
                    for (var policy : PrecisionPolicy.values())
                        if (policy.parameterType() == parameter.descriptor().dataType() && policy.computeType() == output) return policy;
                }
            }
            if (AUTOCAST_SENSITIVE_LEAVES.contains(layer.kind())
                    && layer.inputs().size() == 1 && layer.outputs().size() == 1) {
                var input = layer.inputs().getFirst().dataType();
                boolean promoted = layer.outputs().getFirst().dataType() == DataType.FLOAT32;
                if (input == DataType.BFLOAT16) return promoted ? PrecisionPolicy.MIXED_BFLOAT16 : PrecisionPolicy.BFLOAT16;
                if (input == DataType.FLOAT16) return promoted ? PrecisionPolicy.MIXED_FLOAT16 : PrecisionPolicy.FLOAT16;
            }
        }
        var graph = source.program().inference().graph().graph();
        return graph.values().stream().anyMatch(value -> value.descriptor().dataType() == DataType.FLOAT64)
                ? PrecisionPolicy.FLOAT64 : PrecisionPolicy.FLOAT32;
    }

    private record CapturedPorts(List<TensorDescriptor> inputs, List<TensorDescriptor> outputs) {}

    private static CapturedPorts capturedPorts(ModelArtifact source) {
        var inference = source.program().inference();
        var graph = inference.graph().graph();
        var bound = new HashSet<Integer>();
        inference.bindings().forEach(binding -> bound.add(binding.inputIndex()));
        var positions = new ArrayList<Integer>();
        for (int i = 0; i < graph.inputs().size(); i++) if (!bound.contains(i)) positions.add(i);
        var data = positions.stream().map(i -> graph.value(graph.inputs().get(i)).descriptor()).toList();
        var outputs = inference.graph().forwardOutputs().subList(0, inference.forwardOutputCount()).stream()
                .map(id -> graph.value(id).descriptor()).toList();
        return new CapturedPorts(data, outputs);
    }

    public static ModelStructure capturedDefinition(ModelArtifact source) {
        var ports = capturedPorts(source);
        var attributes = new LinkedHashMap<String, String>();
        attributes.put("precision", precisionFor(source).name());
        for (int i = 0; i < ports.outputs().size(); i++) attributes.put("output/" + i, "captured:" + i);
        return new ModelStructure(new LayerInfo("captured", "Captured", ports.inputs(), ports.outputs(),
                source.program().inference().schema().entries().stream().map(StateEntry::name).toList()), List.of(), attributes);
    }

    public static ModelArtifact capturedArtifact(ModelArtifact source, ModelStructure draft) {
        if (source == null) throw new IllegalArgumentException("A captured block requires a saved model");
        var ports = capturedPorts(source);
        var inference = source.program().inference();
        var graph = inference.graph().graph();
        var projected = new ArrayList<ValueId>();
        for (int i = 0; i < draft.layer().outputs().size(); i++) {
            String ref = draft.attributes().getOrDefault("output/" + i, "");
            ValueId value;
            if (ref.startsWith("captured:")) {
                int index = Integer.parseInt(ref.substring("captured:".length()));
                if (index < 0 || index >= ports.outputs().size()) throw new IllegalArgumentException("Unknown captured output " + index);
                value = inference.graph().forwardOutputs().get(index);
            } else if (ref.startsWith("value:")) {
                value = new ValueId(Integer.parseInt(ref.substring("value:".length())));
                graph.value(value);
            } else throw new IllegalArgumentException("Connect captured output " + i);
            projected.add(value);
        }
        int publicCount = projected.size();
        var original = inference.graph().forwardOutputs();
        projected.addAll(original.subList(inference.forwardOutputCount(), original.size()));
        int offset = publicCount - inference.forwardOutputCount();
        var bindings = offset == 0 ? inference.bindings() : inference.bindings().stream().map(binding ->
                binding.updateIndex().isPresent() ? new StateBinding(binding.inputIndex(),
                        OptionalInt.of(binding.updateIndex().getAsInt() + offset)) : binding).toList();
        var physical = projected.stream().distinct().toList();
        var copied = new Graph(graph.values(), graph.nodes(), graph.inputs(), physical);
        var captured = new CapturedGraph(copied, projected, List.of());
        var forward = new StatefulGraph(captured, inference.schema(), bindings, publicCount);
        var attrs = new LinkedHashMap<String, String>();
        attrs.put("precision", precisionFor(source).name());
        for (int i = 0; i < publicCount; i++) attrs.put("output/" + i, "captured:" + i);
        var outputs = projected.subList(0, publicCount).stream().map(id -> graph.value(id).descriptor()).toList();
        var layer = new LayerInfo("captured", "Captured", ports.inputs(), outputs,
                inference.schema().entries().stream().map(StateEntry::name).toList());
        var structure = new ModelStructure(layer, List.of(), attrs);
        return new ModelArtifact(new ModelProgram(forward, Optional.empty(), source.program().dimensions(),
                Optional.empty(), Optional.of(structure), Optional.empty(), source.program().metadata()),
                source.state().project(inference.schema()));
    }

    public record Initialization(Model model, StateSnapshot state, List<StateEntry> retained, List<StateEntry> initialized) {}

    public static Initialization initialize(Model model, ModelArtifact source, boolean reuse) {
        var retained = new ArrayList<StateEntry>();
        var initialized = new ArrayList<StateEntry>();
        var values = new HashMap<String, byte[]>();
        var old = source == null || !reuse ? Map.<String, StateEntry>of() : entries(source.state().schema());
        var originalOwners = source == null || !reuse ? Map.<String, Set<Owner>>of()
                : owners(source.program().structure().orElse(null));
        var newOwners = owners(model.structure());
        long bytes = 0;
        for (StateEntry entry : model.schema().entries()) {
            bytes = Math.addExact(bytes, entry.byteSize());
            if (entry.byteSize() > Integer.MAX_VALUE || bytes > ArtifactLimits.defaults().maxFileBytes())
                throw new IllegalArgumentException("Model state exceeds the revision artifact byte limit");
            if (entry.equals(old.get(entry.name())) && sameOwner(entry.name(), originalOwners, newOwners)) retained.add(entry);
            else initialized.add(entry);
        }
        StateSnapshot state;
        if (retained.size() == model.schema().entries().size() && source != null && reuse) state = source.state().project(model.schema());
        else {
            for (var entry : retained) values.put(entry.name(), source.state().data(entry.name()).toArray(ValueLayout.JAVA_BYTE));
            state = model.initialState(values);
        }
        Model initializedModel = Model.define(model.precision(), model.inputDescriptors(), model.schema(), model.stateInputs(), state,
                        model::forward).withTrainableParameters(model.trainableParameters())
                .withInspection(model.layers(), model.structure());
        return new Initialization(initializedModel, state, List.copyOf(retained), List.copyOf(initialized));
    }

    private static Map<String, StateEntry> entries(StateSchema schema) {
        var entries = new HashMap<String, StateEntry>();
        schema.entries().forEach(entry -> entries.put(entry.name(), entry));
        return entries;
    }

    private record Owner(String path, String kind) {}

    private static Map<String, Set<Owner>> owners(ModelStructure root) {
        var result = new HashMap<String, Set<Owner>>();
        if (root != null) collectOwners(root, result);
        return result;
    }

    private static void collectOwners(ModelStructure node, Map<String, Set<Owner>> owners) {
        var local = new HashSet<>(node.layer().stateNames());
        for (var child : node.children()) {
            local.removeAll(child.layer().stateNames());
            collectOwners(child, owners);
        }
        for (String state : local)
            owners.computeIfAbsent(state, name -> new HashSet<>()).add(new Owner(node.layer().name(), node.layer().kind()));
    }

    private static boolean sameOwner(String state, Map<String, Set<Owner>> source, Map<String, Set<Owner>> target) {
        for (Owner owner : target.getOrDefault(state, Set.of()))
            if (source.getOrDefault(state, Set.of()).contains(owner)) return true;
        return false;
    }
}
