package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/** Logical recipes for built-in layers; nested recipes retain options and ordered inputs. */
final class StandardLayerDiagrams {
    private static final Set<String> KINDS = Set.of("SELFATTENTION", "CROSSATTENTION", "SCALEDDOTPRODUCTATTENTION",
            "TRANSFORMERENCODER", "TRANSFORMERDECODER", "FEEDFORWARD", "LAYERNORM", "RMSNORM", "BATCHNORM",
            "LEARNEDPOSITIONS", "ROTARYPOSITIONS", "EMBEDDING", "DROPOUT", "FLATTEN", "FINALHIDDEN", "LASTTIMESTEP",
            "RELU", "TANH", "SIGMOID", "GELU", "SILU", "SOFTMAX", "LOGSOFTMAX", "CONV1D", "CONV2D", "CONV3D",
            "MAXPOOL1D", "MAXPOOL2D", "MAXPOOL3D", "AVERAGEPOOL1D", "AVERAGEPOOL2D", "AVERAGEPOOL3D",
            "BIDIRECTIONALRNN", "BIDIRECTIONALGRU", "BIDIRECTIONALLSTM");
    private StandardLayerDiagrams() {}

    static boolean compound(ModelStructure block) {
        return switch (block.layer().kind().toUpperCase(Locale.ROOT)) {
            case "SELFATTENTION", "CROSSATTENTION", "TRANSFORMERENCODER", "TRANSFORMERDECODER", "FEEDFORWARD",
                    "BIDIRECTIONALRNN", "BIDIRECTIONALGRU", "BIDIRECTIONALLSTM" -> true;
            default -> false;
        };
    }

    static boolean supports(ModelStructure block) {
        var layer = block.layer();
        String kind = layer.kind().toUpperCase(Locale.ROOT);
        if (!KINDS.contains(kind) || layer.inputs().isEmpty() || layer.outputs().isEmpty()) return false;
        var attributes = attributes(block);
        var shape = layer.inputs().getFirst().shape();
        return switch (kind) {
            case "SELFATTENTION", "CROSSATTENTION", "TRANSFORMERENCODER", "TRANSFORMERDECODER" ->
                    shape.rank() == 3 && shape.dimension(2).isStatic() && positive(attributes, "heads")
                            && shape.dimension(2).staticSize().orElseThrow() % Long.parseLong(attributes.get("heads")) == 0
                            && (!kind.startsWith("TRANSFORMER") || positive(attributes, "feedForwardSize"))
                            && (!kind.equals("CROSSATTENTION") || layer.inputs().size() >= 3);
            case "FEEDFORWARD" -> shape.rank() >= 2 && positive(attributes, "hiddenSize");
            case "LAYERNORM", "RMSNORM" -> normalized(attributes) != null;
            case "SCALEDDOTPRODUCTATTENTION" -> layer.inputs().size() >= 3 && shape.rank() >= 2;
            case "ROTARYPOSITIONS" -> shape.rank() == 4 && shape.dimension(3).isStatic();
            case "LEARNEDPOSITIONS" -> shape.rank() == 3;
            case "BIDIRECTIONALRNN", "BIDIRECTIONALGRU", "BIDIRECTIONALLSTM" -> shape.rank() == 3 && positive(attributes, "hiddenSize");
            default -> true;
        };
    }

    static Optional<ModelStructure> operation(ArtifactInspection.Region region, int index) {
        var node = region.graph().nodes().get(index);
        if (!(node.operation() instanceof GraphOperation.Primitive primitive)) return Optional.empty();
        var operation = primitive.operation();
        String kind = operation.getClass().getSimpleName();
        var attributes = new LinkedHashMap<String, String>();
        attributes.put("configuration", operation.toString());
        switch (operation) {
            case NeuralOperation.AffineLayerNorm v -> {
                kind = "LayerNorm";
                attributes.put("normalizedShape", v.normalizedShape().toString());
                attributes.put("epsilon", scalar(v.epsilon())); attributes.put("affine", "true");
            }
            case NeuralOperation.LayerNorm v -> {
                attributes.put("normalizedShape", v.normalizedShape().toString());
                attributes.put("epsilon", scalar(v.epsilon())); attributes.put("affine", "false");
            }
            case NeuralOperation.AffineRmsNorm v -> {
                kind = "RMSNorm";
                attributes.put("normalizedShape", v.normalizedShape().toString());
                attributes.put("epsilon", scalar(v.epsilon())); attributes.put("affine", "true");
            }
            case NeuralOperation.RmsNorm v -> {
                attributes.put("normalizedShape", v.normalizedShape().toString());
                attributes.put("epsilon", scalar(v.epsilon())); attributes.put("affine", "false");
            }
            case NeuralOperation.BatchNormInference v -> {
                kind = "BatchNorm"; attributes.put("mode", "inference"); attributes.put("epsilon", scalar(v.epsilon()));
            }
            case NeuralOperation.BatchNormTraining v -> {
                kind = "BatchNorm"; attributes.put("mode", "training");
                attributes.put("epsilon", scalar(v.epsilon())); attributes.put("momentum", scalar(v.momentum()));
            }
            case NeuralOperation.ScaledDotProductAttention v -> {
                attributes.put("causal", Boolean.toString(v.parameters().causal()));
                v.parameters().scale().ifPresent(s -> attributes.put("scale", scalar(s)));
                attributes.put("returnWeights", Boolean.toString(v.includeWeights()));
            }
            default -> {}
        }
        var structure = new ModelStructure(new LayerInfo(region.path() + "/node/" + index, kind,
                node.inputs().stream().map(value -> region.graph().value(value).descriptor()).toList(),
                node.outputs().stream().map(value -> region.graph().value(value).descriptor()).toList(), List.of()), List.of(), attributes);
        return supports(structure) ? Optional.of(structure) : Optional.empty();
    }

    static MermaidDiagram of(ModelStructure block) {
        if (!supports(block)) throw new IllegalArgumentException("Incomplete metadata for built-in layer " + block.layer().kind());
        return new Builder(block).build();
    }

    private static Map<String, String> attributes(ModelStructure block) {
        var result = new LinkedHashMap<String, String>();
        for (var item : ModelDetails.attributes(block.attributes()))
            if (item instanceof InspectorContent.Field field) result.put(field.name(), field.value());
        return result;
    }
    private static boolean positive(Map<String, String> values, String name) {
        try { return Long.parseLong(values.get(name)) > 0; }
        catch (NumberFormatException ignored) { return false; }
    }
    private static Shape normalized(Map<String, String> values) {
        String text = values.getOrDefault("normalizedShape", "");
        if (!text.matches("Shape\\[[0-9, ]+\\]")) return null;
        return Shape.of(java.util.Arrays.stream(text.substring(6, text.length() - 1).split(","))
                .map(String::strip).mapToLong(Long::parseLong).toArray());
    }
    private static String scalar(ScalarValue value) {
        return switch (value.dataType()) {
            case FLOAT64 -> Double.toString(value.float64Value());
            case FLOAT32 -> Float.toString(value.float32Value());
            case BFLOAT16 -> Float.toString(BFloat16Bits.toFloat(value.bfloat16Bits()));
            default -> value.toString();
        };
    }
    private static String shape(Shape shape) { return shape.toString().substring(5).replace(", ", ","); }
    private static TensorDescriptor shaped(TensorDescriptor value, Dimension... dimensions) {
        return new TensorDescriptor(value.dataType(), Shape.ofDimensions(dimensions));
    }
    private static StaticDimension fixed(long size) { return new StaticDimension(size); }

    private record Value(int id, TensorDescriptor descriptor) {}

    private static final class Builder {
        private final ModelStructure source;
        private final Map<String, String> options;
        private final String kind, context;
        private final TensorDescriptor input, output;
        private final List<MermaidDiagram.Node> nodes = new ArrayList<>();
        private final List<MermaidDiagram.Edge> edges = new ArrayList<>();

        Builder(ModelStructure source) {
            this.source = source; options = attributes(source);
            kind = source.layer().kind().toUpperCase(Locale.ROOT);
            input = source.layer().inputs().getFirst(); output = source.layer().outputs().getFirst();
            context = "Logical " + source.layer().kind() + " equations. Training-only dropout/state updates are labelled; inference bypasses them."
                    + " Select a node for its options; g opens marked sublayers.";
        }

        MermaidDiagram build() {
            switch (kind) {
                case "TRANSFORMERENCODER", "TRANSFORMERDECODER" -> transformer();
                case "SELFATTENTION", "CROSSATTENTION" -> attention();
                case "SCALEDDOTPRODUCTATTENTION" -> attentionCore();
                case "FEEDFORWARD" -> feedForward();
                case "LAYERNORM", "RMSNORM" -> normalization();
                case "BATCHNORM" -> batchNorm();
                case "LEARNEDPOSITIONS", "ROTARYPOSITIONS" -> positions();
                case "BIDIRECTIONALRNN", "BIDIRECTIONALGRU", "BIDIRECTIONALLSTM" -> bidirectional();
                default -> simple();
            }
            return new MermaidDiagram("Internal: " + source.layer().kind() + " / " + source.layer().name(), context, nodes, edges);
        }

        private String option(String key, String fallback) { return options.getOrDefault(key, fallback); }
        private boolean flag(String key) { return Boolean.parseBoolean(option(key, "false")); }
        private long number(String key) { return Long.parseLong(options.get(key)); }
        private Value input(int port, String name) { return node("Input", name, "input[" + port + "]", source.layer().inputs().get(port), null); }
        private Value parameter(String name, TensorDescriptor descriptor) { return node("Parameter", name, "shared parameter", descriptor, null); }
        private Value node(String kind, String name, String equation, TensorDescriptor descriptor, ModelStructure detail) {
            int id = nodes.size();
            nodes.add(new MermaidDiagram.Node(name + " : " + kind, MermaidDiagram.Shape.BOX,
                    new MermaidDiagram.Computation(kind, name, equation, descriptor == null ? "" : shape(descriptor.shape()), context,
                            Optional.ofNullable(detail))));
            return new Value(id, descriptor);
        }
        private Value op(String kind, String name, String equation, TensorDescriptor descriptor, Value... arguments) {
            var result = node(kind, name, equation, descriptor, null);
            connect(result, arguments); return result;
        }
        private void connect(Value result, Value... arguments) {
            for (int port = 0; port < arguments.length; port++)
                edges.add(new MermaidDiagram.Edge(arguments[port].id(), result.id(), "operand " + port, false));
        }
        private Value layer(String kind, String name, Map<String, String> attributes, TensorDescriptor descriptor, Value... arguments) {
            String childName = source.layer().name() + "/" + stateScope(name);
            var state = source.layer().stateNames().stream().filter(value -> value.startsWith(childName + "/")).toList();
            var detail = new ModelStructure(new LayerInfo(childName, kind,
                    java.util.Arrays.stream(arguments).map(Value::descriptor).toList(), List.of(descriptor), state), List.of(), attributes);
            var result = node(kind, name, "logical " + kind + " sublayer", descriptor, detail);
            connect(result, arguments); return result;
        }
        private String stateScope(String name) {
            return switch (name) {
                case "query projection" -> "query"; case "key projection" -> "key"; case "value projection" -> "value";
                case "output projection" -> "output"; case "gate projection" -> "gate";
                case "self attention" -> kind.equals("TRANSFORMERDECODER") ? "selfAttention" : "attention";
                case "attention norm" -> kind.equals("TRANSFORMERDECODER") ? "selfAttentionNorm" : "attentionNorm";
                case "cross attention" -> "crossAttention"; case "cross attention norm" -> "crossAttentionNorm";
                case "feed-forward" -> "feedForward"; case "feed-forward norm" -> "feedForwardNorm";
                default -> name;
            };
        }
        private void result(String name, Value value) { op("Output", name, "layer result", value.descriptor(), value); }
        private Value resultPort(String name, String equation, TensorDescriptor descriptor, Value parent, int port) {
            var value = node("Result", name, equation, descriptor, null);
            edges.add(new MermaidDiagram.Edge(parent.id(), value.id(), "result " + port, false, false, port));
            return value;
        }
        private Value linear(String name, Value value, Dimension width, boolean bias) {
            var dimensions = new ArrayList<>(value.descriptor().shape().dimensions());
            dimensions.set(dimensions.size() - 1, width);
            return layer("Linear", name, Map.of("bias", Boolean.toString(bias)),
                    shaped(value.descriptor(), dimensions.toArray(Dimension[]::new)), value);
        }
        private Value dropout(String name, Value value, String probability) {
            if (probability.equals("0") || probability.equals("0.0")) return value;
            return layer("Dropout", name, Map.of("probability", probability), value.descriptor(), value);
        }
        private Value norm(String name, Value value) {
            return layer(option("normalization", "LAYER_NORM").equals("RMS_NORM") ? "RMSNorm" : "LayerNorm", name,
                    Map.of("normalizedShape", Shape.ofDimensions(value.descriptor().shape().dimension(-1)).toString(),
                            "epsilon", option("epsilon", "1.0E-5")), value.descriptor(), value);
        }
        private Value mask(Value value, Value mask, String name) {
            return mask == null ? value : op("Select", name, "where(broadcast(valid), x, 0)", value.descriptor(), mask, value);
        }

        private void simple() {
            Value x = kind.equals("FINALHIDDEN") ? node("Input", "finalHidden port", "separate recurrent result; runtime lengths respected", output, null)
                    : input(0, "x"), value;
            if (kind.equals("EMBEDDING")) {
                var table = parameter("embedding table", null);
                value = op("Gather", "embedding lookup", "table[x] along vocabulary axis 0", output, table, x);
            } else if (kind.startsWith("CONV")) {
                var weight = parameter("kernel", null);
                value = op(source.layer().kind(), "convolution", "convolve(x, kernel); " + option("configuration", "stored window options"), output, x, weight);
                if (flag("bias")) value = op("Add", "channel bias", "y = convolution + broadcast(bias)", output, value, parameter("bias", null));
            } else if (kind.equals("DROPOUT") && option("mode", "").equals("inference")) {
                value = op("Identity", "disabled dropout", "y = x in both inference and training", output, x);
            } else if (kind.equals("DROPOUT")) {
                var rng = node("State", "RNG", "explicit random state (training only)", null, null);
                var keep = op("RandomBernoulli", "keep mask", "training: keep ~ Bernoulli(1-p)", input, rng);
                var scale = op("Multiply", "training output", "train: x * keep / (1 - " + option("probability", "p") + ")", output, x, keep);
                value = op("Select", "mode", "inference: x; training: scaled mask", output, x, scale);
                op("State", "next RNG", "next random state (training only)", null, rng, keep);
            } else if (kind.equals("SILU")) {
                var sigmoid = op("Sigmoid", "gate", "gate = sigmoid(x)", input, x);
                value = op("Multiply", "gated input", "y = x * sigmoid(x)", output, x, sigmoid);
            } else {
                String equation = switch (kind) {
                    case "RELU" -> "y = max(x, 0)";
                    case "TANH" -> "y = tanh(x)";
                    case "SIGMOID" -> "y = sigmoid(x)";
                    case "GELU" -> "y = gelu(x)";
                    case "SILU" -> "y = x * sigmoid(x)";
                    case "FLATTEN" -> "reshape x, preserving batch axis 0";
                    case "FINALHIDDEN" -> "reuse recurrent finalHidden result port";
                    case "LASTTIMESTEP" -> "select x[T-1] along time axis 0";
                    default -> "window reduction; " + option("configuration", "stored pooling options");
                };
                if (kind.equals("SOFTMAX") || kind.equals("LOGSOFTMAX")) value = softmax(x, kind.equals("LOGSOFTMAX"));
                else value = op(source.layer().kind(), "operation", equation, output, x);
            }
            result("y", value);
        }

        private Value softmax(Value x, boolean logarithm) {
            String axis = option("axis", "-1");
            var maximum = op("ReduceMax", "slice maximum", "m = max(x, axis=" + axis + ")", null, x);
            var shifted = op("Subtract", "stable shift", "z = x - m", x.descriptor(), x, maximum);
            var exp = op("Exp", "exponential", "e = exp(z)", x.descriptor(), shifted);
            var sum = op("ReduceSum", "normalizer", "s = sum(e, axis=" + axis + ")", null, exp);
            return logarithm ? op("Subtract", "log probabilities", "y = z - log(s)", output, shifted, op("Log", "log normalizer", "log(s)", null, sum))
                    : op("Divide", "probabilities", "y = e / s", output, exp, sum);
        }

        // Compound-family recipes follow. Each child is a logical scope with its own exact options.
        private void transformer() {
            boolean decoder = kind.equals("TRANSFORMERDECODER");
            boolean cross = decoder && source.layer().inputs().size() > 1 && source.layer().inputs().get(1).dataType().isFloating();
            Value x = input(0, "x"), memory = cross ? input(1, "memory") : null;
            int maskPort = cross ? 2 : 1;
            Value valid = flag("paddingMask") ? input(maskPort, "query valid") : null;
            Value memoryValid = cross && valid != null ? input(maskPort + 1, "memory valid") : null;
            Value residual = mask(x, valid, "valid input rows");
            Value normalized = norm("attention norm", residual);
            var attentionOptions = attentionOptions(decoder || flag("causal"), flag("rotary"));
            Value attended = valid == null ? layer("SelfAttention", "self attention", attentionOptions, output, normalized)
                    : layer("SelfAttention", "self attention", attentionOptions, output, normalized, valid);
            attended = dropout("attention residual dropout", attended, option("dropout", "0"));
            residual = mask(op("Add", "attention residual", "x1 = x + self_attention(norm(x))", output, residual, attended), valid, "valid attention residual");
            if (cross) {
                Value query = norm("cross attention norm", residual);
                Value encoder = mask(memory, memoryValid, "valid memory rows");
                var crossOptions = attentionOptions(false, false);
                Value crossed = valid == null ? layer("CrossAttention", "cross attention", crossOptions, output, query, encoder, encoder)
                        : layer("CrossAttention", "cross attention", crossOptions, output, query, encoder, encoder, valid, memoryValid);
                crossed = dropout("cross residual dropout", crossed, option("dropout", "0"));
                residual = mask(op("Add", "cross residual", "x2 = x1 + cross_attention(norm(x1), memory)", output, residual, crossed), valid, "valid cross residual");
            }
            Value feedInput = norm("feed-forward norm", residual);
            Value feed = layer("FeedForward", "feed-forward", Map.of("hiddenSize", option("feedForwardSize", ""),
                    "activation", option("feedForward", "GELU"), "bias", "true", "dropout", option("dropout", "0")), output, feedInput);
            feed = dropout("feed-forward residual dropout", feed, option("dropout", "0"));
            result("y", mask(op("Add", "feed-forward residual", "y = residual + feed_forward(norm(residual))", output, residual, feed), valid, "valid output rows"));
        }

        private Map<String, String> attentionOptions(boolean causal, boolean rotary) {
            return Map.of("heads", option("heads", ""), "bias", "true", "causal", Boolean.toString(causal),
                    "mask", flag("paddingMask") ? "PADDING" : "NONE", "dropout", option("attentionDropout", "0"),
                    "rotary", Boolean.toString(rotary), "rotaryBase", option("rotaryBase", "10000"));
        }

        private void attention() {
            boolean self = kind.equals("SELFATTENTION"), padding = option("mask", "NONE").equals("PADDING");
            Value q = input(0, self ? "x" : "query"), k = self ? q : input(1, "key"), v = self ? q : input(2, "value");
            var qShape = q.descriptor().shape(); var kShape = k.descriptor().shape();
            long heads = number("heads"), depth = qShape.dimension(2).staticSize().orElseThrow() / heads;
            var scores = shaped(input, qShape.dimension(0), fixed(heads), qShape.dimension(1), kShape.dimension(1));
            int maskPort = self ? 1 : 3;
            Value allowed = null, queryActive = null;
            if (padding) {
                Value queryValid = input(maskPort, "query valid"), keyValid = self ? queryValid : input(maskPort + 1, "key valid");
                allowed = op("LogicalAnd", "padding eligibility", "allowed = queryValid & keyValid (broadcast)", new TensorDescriptor(DataType.BOOL, scores.shape()), queryValid, keyValid);
            } else if (option("mask", "NONE").equals("ATTENTION")) allowed = input(maskPort, "allowed edges");
            if (flag("causal")) {
                Value causal = node("Compare", "causal eligibility", "allowed when key_index <= query_index", new TensorDescriptor(DataType.BOOL, scores.shape()), null);
                allowed = allowed == null ? causal : op("LogicalAnd", "combined eligibility", "padding/attention mask & causal mask", causal.descriptor(), allowed, causal);
            }
            if (allowed != null) {
                queryActive = op("ReduceAny", "active queries", "any allowed edge over heads and keys", null, allowed);
                Value keyActive = op("ReduceAny", "active keys", "any allowed edge over heads and queries", null, allowed);
                q = mask(q, queryActive, "sanitize query before projection");
                k = mask(k, keyActive, "sanitize key before projection");
                v = mask(v, keyActive, "sanitize value before projection");
            }
            Dimension width = qShape.dimension(2);
            boolean bias = Boolean.parseBoolean(option("bias", "true"));
            q = splitHeads(linear("query projection", q, width, bias), heads, depth, "Q heads");
            k = splitHeads(linear("key projection", k, width, bias), heads, depth, "K heads");
            v = splitHeads(linear("value projection", v, width, bias), heads, depth, "V heads");
            if (flag("rotary")) {
                Map<String, String> rotary = Map.of("base", option("rotaryBase", "10000"));
                q = layer("RotaryPositions", "rotate Q", rotary, q.descriptor(), q);
                k = layer("RotaryPositions", "rotate K", rotary, k.descriptor(), k);
            }
            String probability = option("dropout", "0");
            boolean dropping = !probability.equals("0") && !probability.equals("0.0");
            boolean includeWeights = dropping || flag("returnWeights") || source.layer().outputs().size() > 1;
            var coreOptions = Map.of("causal", "false", "returnWeights", Boolean.toString(includeWeights));
            var attendedShape = shaped(input, qShape.dimension(0), fixed(heads), qShape.dimension(1), fixed(depth));
            Value core = allowed == null ? layer("ScaledDotProductAttention", "scaled dot-product attention", coreOptions, attendedShape, q, k, v)
                    : layer("ScaledDotProductAttention", "scaled dot-product attention", coreOptions, attendedShape, q, k, v, allowed);
            Value weights = null, attended = core;
            if (includeWeights)
                weights = resultPort("attention weights", "normalized weights (attention result 1)", scores, core, 1);
            if (dropping) {
                weights = dropout("attention weight dropout", weights, probability);
                var training = op("WeightedSum", "training weighted values", "training: sum(dropped_weights * safe V)", attendedShape, weights, v);
                attended = op("Select", "attention mode", "inference: direct attention; train: dropout", attendedShape, core, training);
            }
            var mergedShape = shaped(input, qShape.dimension(0), qShape.dimension(1), width);
            var merged = op("Reshape", "merge heads", "permute [B,H,Q,D] -> [B,Q,H,D]; reshape", mergedShape, attended);
            Value projected = linear("output projection", merged, width, bias);
            result("y", mask(projected, queryActive, "zero inactive output rows"));
            if (flag("returnWeights") || source.layer().outputs().size() > 1) result("weights", weights);
        }

        private Value splitHeads(Value value, long heads, long depth, String name) {
            var s = value.descriptor().shape();
            var split = shaped(value.descriptor(), s.dimension(0), s.dimension(1), fixed(heads), fixed(depth));
            var reshaped = op("Reshape", name + " reshape", "[B,T,C] -> [B,T,H,D]", split, value);
            return op("Permute", name, "[B,T,H,D] -> [B,H,T,D]", shaped(value.descriptor(), s.dimension(0), fixed(heads), s.dimension(1), fixed(depth)), reshaped);
        }

        private void attentionCore() {
            Value q = input(0, "Q"), k = input(1, "K"), v = input(2, "V");
            var dimensions = new ArrayList<>(output.shape().dimensions());
            dimensions.set(dimensions.size() - 1, k.descriptor().shape().dimension(-2));
            var scores = shaped(output, dimensions.toArray(Dimension[]::new));
            Value dot = op("MatMul", "query-key scores", "scores = Q @ transpose_last_two(K)", scores, q, k);
            Value scaled = op("Multiply", "scaled scores", "scores * " + option("scale", "1/sqrt(head depth)"), scores, dot);
            Value allowed = source.layer().inputs().size() > 3 ? input(3, "allowed edges") : null;
            if (flag("causal")) {
                var causal = node("Compare", "causal eligibility", "key_index <= query_index", new TensorDescriptor(DataType.BOOL, scores.shape()), null);
                allowed = allowed == null ? causal : op("LogicalAnd", "combined eligibility", "allowed mask & causal eligibility", causal.descriptor(), allowed, causal);
            }
            Value logits = allowed == null ? scaled : op("Select", "eligible logits", "where(allowed, scores, -infinity)", scores, allowed, scaled);
            Value weights = layer("Softmax", "stable softmax", Map.of("axis", Integer.toString(scores.shape().rank() - 1)), scores, logits);
            if (allowed != null) weights = op("Select", "eligible probabilities", "excluded edges and all-excluded rows -> 0", scores, allowed, weights);
            Value attended = allowed == null ? op("MatMul", "weighted values", "y = weights @ V", output, weights, v)
                    : op("WeightedSum", "eligible weighted values", "sum weights * where(allowed, V, 0)", output, weights, allowed, v);
            result("y", attended);
            if (flag("returnWeights") || source.layer().outputs().size() > 1) result("weights", weights);
        }

        private void feedForward() {
            Value x = input(0, "x");
            boolean bias = Boolean.parseBoolean(option("bias", "true"));
            Value value = linear("value projection", x, fixed(number("hiddenSize")), bias);
            if (option("activation", "GELU").equals("SWIGLU")) {
                Value gate = linear("gate projection", x, fixed(number("hiddenSize")), bias);
                gate = layer("SiLU", "gate activation", Map.of(), gate.descriptor(), gate);
                value = op("Multiply", "SwiGLU", "hidden = value * silu(gate)", value.descriptor(), value, gate);
            } else value = layer("GELU", "hidden activation", Map.of(), value.descriptor(), value);
            value = dropout("hidden dropout", value, option("dropout", "0"));
            result("y", linear("output projection", value, output.shape().dimension(-1), bias));
        }

        private void bidirectional() {
            Value x = input(0, "sequence");
            String recurrent = kind.substring("BIDIRECTIONAL".length());
            var s = input.shape();
            var dense = shaped(input, s.dimension(0), s.dimension(1), fixed(number("hiddenSize")));
            var state = shaped(input, s.dimension(1), fixed(number("hiddenSize")));
            Value lengths = flag("lengthAware") ? input(1, "valid lengths") : null;
            int states = recurrent.equals("LSTM") ? 2 : 1, first = lengths == null ? 1 : 2;
            var directions = new ArrayList<Value>();
            for (int direction = 0; direction < 2; direction++) {
                String name = direction == 0 ? "forward" : "reverse";
                var arguments = new ArrayList<Value>(); arguments.add(x);
                if (lengths != null) arguments.add(lengths);
                if (option("initialState", "ZERO").equals("INPUT")) for (int i = 0; i < states; i++)
                    arguments.add(input(first + direction * states + i, name + (i == 0 ? " initial h" : " initial c")));
                var value = layer(recurrent, name, Map.of("direction", direction == 0 ? "FORWARD" : "REVERSE", "bias", "true",
                        "lengthAware", Boolean.toString(lengths != null), "initialState", option("initialState", "ZERO")), dense, arguments.toArray(Value[]::new));
                directions.add(value);
                result(name + " final h", resultPort(name + " final hidden", "separate finalHidden result (valid lengths respected)", state, value, 1));
                if (states == 2) result(name + " final c", resultPort(name + " final cell", "separate finalCell result (valid lengths respected)", state, value, 2));
            }
            result("aligned sequence", op("Concat", "concatenate directions", "concat forward/reverse features at original times", output, directions.toArray(Value[]::new)));
        }
        private void normalization() {
            Value x = input(0, "x"), centered = x;
            Shape domain = normalized(options);
            var reduced = new ArrayList<>(input.shape().dimensions());
            for (int axis = reduced.size() - domain.rank(); axis < reduced.size(); axis++) reduced.set(axis, fixed(1));
            var statistic = shaped(input, reduced.toArray(Dimension[]::new));
            String axes = "last " + domain.rank() + " axes";
            if (kind.equals("LAYERNORM")) {
                var mean = op("Mean", "mean", "mean(x, " + axes + ", keepdims)", statistic, x);
                centered = op("Subtract", "center", "centered = x - mean", input, x, mean);
            }
            var squared = op("Multiply", "squared deviations", "square = centered * centered", input, centered, centered);
            var variance = op("Mean", kind.equals("RMSNORM") ? "mean square" : "population variance", "mean(square, " + axes + ", keepdims)", statistic, squared);
            var epsilon = node("Constant", "epsilon", option("epsilon", "epsilon"), null, null);
            var stabilized = op("Add", "stabilize", "variance + epsilon", statistic, variance, epsilon);
            var inverse = op("Rsqrt", "inverse deviation", "inverse = 1 / sqrt(variance + epsilon)", statistic, stabilized);
            Value value = op("Multiply", "normalize", "normalized = centered * inverse", output, centered, inverse);
            if (Boolean.parseBoolean(option("affine", "true"))) {
                var scale = parameter("scale", new TensorDescriptor(input.dataType(), domain));
                value = op("Multiply", "affine scale", "scaled = normalized * scale", output, value, scale);
                if (kind.equals("LAYERNORM")) value = op("Add", "affine bias", "y = scaled + bias", output,
                        value, parameter("bias", new TensorDescriptor(input.dataType(), domain)));
            }
            result("y", value);
        }

        private void batchNorm() {
            Value x = input(0, "x");
            int axis = Integer.parseInt(option("channelAxis", "1"));
            var vector = shaped(input, input.shape().dimension(axis));
            Value runningMean = node("State", "running mean", "stored channel mean", vector, null);
            Value runningVariance = node("State", "running variance", "stored channel variance", vector, null);
            Value mean = runningMean, variance = runningVariance;
            if (!option("mode", "both").equals("inference")) {
                var batchMean = op("Mean", "batch mean", "training: mean over non-channel axes", vector, x);
                var batchVariance = op("Variance", "batch variance", "training: population variance", vector, x, batchMean);
                if (option("mode", "both").equals("training")) { mean = batchMean; variance = batchVariance; }
                else {
                    mean = op("Select", "mean by mode", "train: batch mean; inference: running mean", vector, batchMean, runningMean);
                    variance = op("Select", "variance by mode", "train: batch variance; inference: running var", vector, batchVariance, runningVariance);
                }
                String momentum = option("momentum", "momentum");
                op("State", "next running mean", "train: (1-m)*running + m*batch; m=" + momentum, vector, runningMean, batchMean);
                var unbiased = op("Variance", "unbiased batch variance", "training: population variance * n/(n-1)", vector, batchVariance);
                op("State", "next running variance", "train: (1-m)*running + m*unbiased", vector, runningVariance, unbiased);
            }
            var centered = op("Subtract", "center", "centered = x - broadcast(mean)", input, x, mean);
            var inverse = op("Rsqrt", "inverse deviation", "1 / sqrt(variance + " + option("epsilon", "epsilon") + ")", vector, variance);
            var normalized = op("Multiply", "normalize", "normalized = centered * broadcast(inverse)", output, centered, inverse);
            var scaled = op("Multiply", "affine scale", "scaled = normalized * broadcast(scale)", output, normalized, parameter("scale", vector));
            result("y", op("Add", "affine bias", "y = scaled + broadcast(bias)", output, scaled, parameter("bias", vector)));
        }

        private void positions() {
            boolean rotary = kind.equals("ROTARYPOSITIONS");
            Value x = input(0, "x");
            Shape s = input.shape();
            Shape rows = Shape.ofDimensions(s.dimension(0), s.dimension(rotary ? 2 : 1));
            var positionType = new TensorDescriptor(DataType.INT64, rows);
            Value positions = flag("explicitPositions") ? input(1, "positions")
                    : node("Iota", "positions", "automatic time-axis positions", positionType, null);
            Value valid = flag("mask") ? input(source.layer().inputs().size() - 1, "valid positions") : null;
            if (valid != null) {
                positions = op("Select", "safe positions", "where(valid, positions, 0)", positionType, valid, positions);
                x = mask(x, valid, "sanitize input positions");
            }
            Value value;
            if (!rotary) {
                Value table = parameter("position table", null);
                var embedding = op("Gather", "position embedding", "table[positions] along axis 0", input, table, positions);
                value = op("Add", "add position embedding", "y = x + position_embedding", output, x, embedding);
            } else {
                long width = s.dimension(3).staticSize().orElseThrow(), pairs = width / 2;
                var frequencies = node("Exp", "inverse frequencies", "freq[j] = exp(-2*j*log(base)/D); base=" + option("base", "10000"),
                        shaped(input, fixed(pairs)), null);
                var angle = op("Multiply", "rotation angles", "angle = positions * inverse_frequencies", shaped(input, s.dimension(0), fixed(1), s.dimension(2), fixed(pairs)), positions, frequencies);
                var cosine = op("Cos", "cosine", "cos(angle)", angle.descriptor(), angle);
                var sine = op("Sin", "sine", "sin(angle)", angle.descriptor(), angle);
                var paired = op("Reshape", "adjacent pairs", "[B,H,T,D] -> [B,H,T,D/2,2]", shaped(input, s.dimension(0), s.dimension(1), s.dimension(2), fixed(pairs), fixed(2)), x);
                var half = shaped(input, s.dimension(0), s.dimension(1), s.dimension(2), fixed(pairs));
                var even = op("Select", "even channels", "even = pairs[...,0]", half, paired);
                var odd = op("Select", "odd channels", "odd = pairs[...,1]", half, paired);
                var evenCos = op("Multiply", "even cosine", "even * cos(angle)", half, even, cosine);
                var oddSin = op("Multiply", "odd sine", "odd * sin(angle)", half, odd, sine);
                var evenSin = op("Multiply", "even sine", "even * sin(angle)", half, even, sine);
                var oddCos = op("Multiply", "odd cosine", "odd * cos(angle)", half, odd, cosine);
                var nextEven = op("Subtract", "rotated even", "even*cos - odd*sin", half, evenCos, oddSin);
                var nextOdd = op("Add", "rotated odd", "even*sin + odd*cos", half, evenSin, oddCos);
                var stacked = op("Stack", "interleave rotated pairs", "stack(rotated_even, rotated_odd, axis=-1)", paired.descriptor(), nextEven, nextOdd);
                value = op("Reshape", "restore head shape", "reshape to [B,H,T,D]", output, stacked);
            }
            result("y", mask(value, valid, "zero inactive positions"));
        }
    }
}
