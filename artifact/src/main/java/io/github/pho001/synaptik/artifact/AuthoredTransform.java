package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.TransformOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeTransforms;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.function.UnaryOperator;

/** Edits native transformations without interpreting displayed shape or scalar strings. */
final class AuthoredTransform {
    private AuthoredTransform() {}

    static Model.Source shape(Model.Source source, AuthoredModelEdit.Use use, Shape shape) {
        return switch (use.declaration().layer().kind()) {
            case "reshape" -> unary(source, use, input -> input.reshape(shape), Map.of());
            case "expand" -> unary(source, use, input -> input.expand(shape), Map.of());
            case "full", "iota" -> constant(source, use, shape, null);
            default -> throw invalid(use.declaration());
        };
    }

    static Model.Source singletonInsertion(Model.Source source, AuthoredModelEdit.Use use, int axis) {
        var declaration = use.declaration();
        var layer = declaration.layer();
        boolean insertion = layer.kind().equals("expandDims");
        var configuration = declaration.attributes();
        var precision = configuration.get("transformPrecision");
        if ((!insertion && !layer.kind().equals("reshape")) || precision == null) throw invalid(declaration);

        var local = AuthoredModelEdit.region(source.graph(), use.region());
        var boundary = AuthoredUnaryBoundary.at(local, new AuthoredPorts(local), declaration);
        var inputShape = local.value(boundary.input()).descriptor().shape();
        if (!inputShape.isRanked()) throw new IllegalArgumentException("Singleton insertion requires a ranked input");
        int normalized = ShapeTransforms.normalizeInsertionAxis(inputShape, axis);
        var producer = boundary.ports().producer(boundary.result());
        if (producer == null || !(producer.operation() instanceof GraphOperation.Primitive nativeOperation))
            throw invalid(declaration);

        var policy = PrecisionPolicy.valueOf(precision);
        if (insertion) {
            if (!(nativeOperation.operation() instanceof Operation.ExpandDims prior) || prior.axis() != normalized)
                throw new IllegalArgumentException("The saved singleton insertion does not use axis " + normalized);
            boundary.match(boundary.template(prior(declaration, boundary), policy));
            return source;
        }

        if (!(nativeOperation.operation() instanceof Operation.Reshape reshape)) throw invalid(declaration);
        var next = boundary.template(input -> input.expandDims(normalized), policy);
        if (!next.value(next.outputs().getFirst()).descriptor().equals(layer.outputs().getFirst()))
            throw new IllegalArgumentException("Singleton insertion at axis " + normalized + " would change the current output");
        var previous = boundary.template(input -> input.reshape(reshape.targetShape()), policy);
        var attributes = new LinkedHashMap<>(configuration);
        attributes.remove("shape");
        attributes.put("axis", Integer.toString(normalized));
        var information = new LayerInfo(layer.name(), "expandDims", layer.inputs(), layer.outputs(), layer.stateNames());
        var revised = new ModelStructure(information, declaration.children(), attributes,
                declaration.useId(), declaration.stateUses(), declaration.anchor());
        return boundary.revise(source, use, revised, previous, next);
    }

    static Model.Source slice(Model.Source source, AuthoredModelEdit.Use use, int axis, long start, long end, long step) {
        requireKind(use, "sliceAxis");
        return unary(source, use, input -> input.sliceAxis(axis, start, end, step),
                Map.of("axis", Integer.toString(axis), "start", Long.toString(start), "end", Long.toString(end),
                        "step", Long.toString(step)));
    }

    static Model.Source fill(Model.Source source, AuthoredModelEdit.Use use, ScalarValue value) {
        requireKind(use, "full");
        return constant(source, use, null, Objects.requireNonNull(value, "value"));
    }

    static Model.Source axes(Model.Source source, AuthoredModelEdit.Use use, int[] axes) {
        var order = axes.clone();
        var kind = use.declaration().layer().kind();
        return switch (kind) {
            case "permute" -> unary(source, use, input -> input.permute(order), Map.of("axes", Arrays.toString(order)));
            case "Flatten" -> {
                requireAxes(order, 2);
                yield unary(source, use, input -> TransformOps.flattenRange(input, order[0], order[1]),
                        Map.of("startAxis", Integer.toString(order[0]), "endAxis", Integer.toString(order[1])));
            }
            case "squeeze", "expandDims" -> {
                requireAxes(order, 1);
                int axis = order[0];
                boolean squeeze = kind.equals("squeeze");
                yield unary(source, use, squeeze ? input -> input.squeeze(axis) : input -> input.expandDims(axis),
                        Map.of("axis", Integer.toString(axis)));
            }
            default -> throw invalid(use.declaration());
        };
    }

    static Model.Source coordinate(Model.Source source, AuthoredModelEdit.Use use, int axis, long index) {
        requireKind(use, "select");
        return unary(source, use, input -> input.select(axis, index),
                Map.of("axis", Integer.toString(axis), "index", Long.toString(index)));
    }

    static Model.Source oneHot(Model.Source source, AuthoredModelEdit.Use use, long depth) {
        requireKind(use, "oneHot");
        return unary(source, use, input -> input.oneHot(depth), Map.of("depth", Long.toString(depth)));
    }

    static Model.Source extremum(Model.Source source, AuthoredModelEdit.Use use, int axis, boolean keep) {
        UnaryOperator<Tensor> operation = switch (use.declaration().layer().kind()) {
            case "argMin" -> input -> input.argMin(axis, keep);
            case "argMax" -> input -> input.argMax(axis, keep);
            default -> throw invalid(use.declaration());
        };
        return unary(source, use, operation, Map.of("axis", Integer.toString(axis), "keepDimensions", Boolean.toString(keep)));
    }

    static Model.Source tile(Model.Source source, AuthoredModelEdit.Use use, long[] repeats) {
        requireKind(use, "tile");
        var counts = Objects.requireNonNull(repeats, "repeats").clone();
        return unary(source, use, input -> input.tile(counts), Map.of("repeats", Arrays.toString(counts)));
    }

    static Model.Source pad(Model.Source source, AuthoredModelEdit.Use use, long[] before, long[] after, ScalarValue value) {
        requireKind(use, "pad");
        var low = Objects.requireNonNull(before, "before").clone();
        var high = Objects.requireNonNull(after, "after").clone();
        Objects.requireNonNull(value, "value");
        return unary(source, use, input -> input.pad(low, high, value),
                Map.of("before", Arrays.toString(low), "after", Arrays.toString(high), "value", value.toString()));
    }

    static Model.Source cast(Model.Source source, AuthoredModelEdit.Use use, DataType type) {
        var declaration = use.declaration();
        requireKind(use, "cast");
        var configured = declaration.attributes().get("targetType");
        if (configured == null || use.node().inputs().size() != 1) throw invalid(declaration);
        if (type.name().equals(configured)) return source;
        var local = AuthoredModelEdit.region(source.graph(), use.region());
        var input = use.node().inputs().getFirst();
        var descriptor = local.value(input).descriptor();
        var policy = PrecisionPolicy.FLOAT32; // Explicit Cast does not consult the model's autocast policy.
        var previousType = DataType.valueOf(configured);
        var prior = AuthoredActivation.template(value -> value.cast(previousType), policy, descriptor);
        AuthoredActivation.match(prior, local, new AuthoredPorts(local), input, use.node().outputs().getFirst());
        var recipe = AuthoredActivation.template(value -> value.cast(type), policy, descriptor);
        var tree = reviseOptions(source, declaration, Map.of("targetType", type.name()));
        return AuthoredModelEdit.replace(source, tree, use, recipe.nodes().getFirst().operation(), use.node().inputs());
    }

    private static void requireAxes(int[] axes, int count) {
        if (axes.length != count) throw new IllegalArgumentException("Expected " + count + " configured axes");
    }

    private static void requireKind(AuthoredModelEdit.Use use, String kind) {
        if (!use.declaration().layer().kind().equals(kind)) throw invalid(use.declaration());
    }

    private static Model.Source constant(Model.Source source, AuthoredModelEdit.Use use, Shape shape, ScalarValue value) {
        var declaration = use.declaration();
        var configuration = declaration.attributes();
        if (!configuration.containsKey("transformPrecision") || !(use.node().operation() instanceof GraphOperation.Primitive primitive))
            throw invalid(declaration);
        Operation next = switch (primitive.operation()) {
            case Operation.Full full when declaration.layer().kind().equals("full") ->
                    new Operation.Full(shape == null ? full.shape() : shape, value == null ? full.value() : value);
            case IndexOperation.Iota iota when declaration.layer().kind().equals("iota") ->
                    new IndexOperation.Iota(shape, shape.normalizeAxis(axis(configuration, "axis")), iota.dataType());
            default -> throw invalid(declaration);
        };
        if (next.equals(primitive.operation())) return source;
        var tree = value == null ? source.structure() : reviseOptions(source, declaration,
                Map.of("value", value.toString(), "valueType", value.dataType().name()));
        return AuthoredModelEdit.replace(source, tree, use, new GraphOperation.Primitive(next), use.node().inputs());
    }

    private static Model.Source unary(Model.Source source, AuthoredModelEdit.Use use, UnaryOperator<Tensor> operation,
                                      Map<String, String> options) {
        var declaration = use.declaration();
        var configuration = declaration.attributes();
        var precision = configuration.get("transformPrecision");
        if (precision == null) throw invalid(declaration);
        var local = AuthoredModelEdit.region(source.graph(), use.region());
        var boundary = AuthoredUnaryBoundary.at(local, new AuthoredPorts(local), declaration);
        var attributes = new LinkedHashMap<>(configuration);
        attributes.putAll(options);
        var policy = PrecisionPolicy.valueOf(precision);
        return boundary.revise(source, use, attributes, boundary.template(prior(declaration, boundary), policy),
                boundary.template(operation, policy));
    }

    private static ModelStructure reviseOptions(Model.Source source, ModelStructure use, Map<String, String> options) {
        return AuthoredModelEdit.editUse(source.structure(), use.useId().orElseThrow(), current -> {
            var attributes = new LinkedHashMap<>(current.attributes());
            attributes.putAll(options);
            return new ModelStructure(current.layer(), current.children(), attributes, current.useId(), current.stateUses(), current.anchor());
        });
    }

    static void requireCompatibleRetype(ModelStructure use, Graph local, AuthoredPorts ports) {
        var policy = use.attributes().get("transformPrecision");
        if (policy == null || ports.inputs(use).isEmpty()) return;
        try {
            var boundary = AuthoredUnaryBoundary.at(local, ports, use);
            boundary.match(boundary.template(prior(use, boundary), PrecisionPolicy.valueOf(policy)));
        } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
            throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its declared transform", error);
        }
    }

    private static UnaryOperator<Tensor> prior(ModelStructure use, AuthoredUnaryBoundary boundary) {
        var attributes = use.attributes();
        var producer = boundary.ports().producer(boundary.result());
        var operation = producer != null && producer.operation() instanceof GraphOperation.Primitive p ? p.operation() : null;
        var shape = boundary.graph().value(boundary.result()).descriptor().shape();
        return switch (use.layer().kind()) {
            case "reshape" -> input -> input.reshape(switch (operation) {
                case Operation.Reshape reshape -> reshape.targetShape();
                case IndexOperation.ReshapeChecked reshape -> reshape.targetShape();
                case null, default -> shape;
            });
            case "expand" -> input -> input.expand(shape);
            case "Flatten" -> input -> TransformOps.flattenRange(input, axis(attributes, "startAxis"), axis(attributes, "endAxis"));
            case "permute" -> input -> input.permute(Arrays.stream(longs(attributes, "axes")).mapToInt(Math::toIntExact).toArray());
            case "squeeze" -> input -> input.squeeze(axis(attributes, "axis"));
            case "expandDims" -> input -> input.expandDims(axis(attributes, "axis"));
            case "tile" -> input -> input.tile(longs(attributes, "repeats"));
            case "select" -> input -> input.select(axis(attributes, "axis"), number(attributes, "index"));
            case "oneHot" -> input -> input.oneHot(number(attributes, "depth"));
            case "argMin" -> input -> input.argMin(axis(attributes, "axis"), Boolean.parseBoolean(attributes.get("keepDimensions")));
            case "argMax" -> input -> input.argMax(axis(attributes, "axis"), Boolean.parseBoolean(attributes.get("keepDimensions")));
            case "sliceAxis" -> input -> input.sliceAxis(axis(attributes, "axis"), number(attributes, "start"),
                    number(attributes, "end"), number(attributes, "step"));
            case "pad" -> {
                if (!(operation instanceof IndexOperation.Pad padding)) throw invalid(use);
                yield input -> input.pad(longs(attributes, "before"), longs(attributes, "after"), padding.constantValue());
            }
            default -> throw invalid(use);
        };
    }

    private static int axis(Map<String, String> attributes, String name) { return Math.toIntExact(number(attributes, name)); }
    private static long number(Map<String, String> attributes, String name) { return Long.parseLong(attributes.get(name)); }

    private static long[] longs(Map<String, String> attributes, String name) {
        var text = attributes.get(name);
        if (text == null || !text.startsWith("[") || !text.endsWith("]"))
            throw new IllegalArgumentException("Expected a list for " + name);
        text = text.substring(1, text.length() - 1).strip();
        return text.isEmpty() ? new long[0] : Arrays.stream(text.split(",", -1)).map(String::strip).mapToLong(Long::parseLong).toArray();
    }

    private static IllegalArgumentException invalid(ModelStructure use) {
        return new IllegalArgumentException("Unsupported edit of " + use.layer().kind());
    }
}
