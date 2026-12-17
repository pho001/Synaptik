package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.UnaryStep;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.function.UnaryOperator;

/** Edits native transformations without interpreting displayed shape or scalar strings. */
final class AuthoredTransform {
    private AuthoredTransform() {}

    static Model.Source shape(Model.Source source, AuthoredModelEdit.Use use, Shape shape) {
        return edit(source, use, prior -> switch (prior.kind()) {
            case "reshape" -> UnaryStep.reshape(shape);
            case "expand" -> UnaryStep.expand(shape);
            default -> throw invalid(use.declaration());
        }, shape, null);
    }

    static Model.Source slice(Model.Source source, AuthoredModelEdit.Use use, int axis, long start, long end, long step) {
        return edit(source, use, prior -> checked(use, "sliceAxis", UnaryStep.sliceAxis(axis, start, end, step)), null, null);
    }

    static Model.Source fill(Model.Source source, AuthoredModelEdit.Use use, ScalarValue value) {
        return edit(source, use, prior -> { throw invalid(use.declaration()); }, null, Objects.requireNonNull(value, "value"));
    }

    static Model.Source axes(Model.Source source, AuthoredModelEdit.Use use, int[] axes) {
        return edit(source, use, prior -> switch (prior.kind()) {
            case "permute" -> UnaryStep.permute(axes);
            case "Flatten" -> { requireAxes(axes, 2); yield UnaryStep.flatten(axes[0], axes[1]); }
            case "squeeze" -> { requireAxes(axes, 1); yield UnaryStep.squeeze(axes[0]); }
            case "expandDims" -> { requireAxes(axes, 1); yield UnaryStep.expandDims(axes[0]); }
            default -> throw invalid(use.declaration());
        }, null, null);
    }

    static Model.Source coordinate(Model.Source source, AuthoredModelEdit.Use use, int axis, long index) {
        return edit(source, use, prior -> checked(use, "select", UnaryStep.select(axis, index)), null, null);
    }

    static Model.Source oneHot(Model.Source source, AuthoredModelEdit.Use use, long depth) {
        return edit(source, use, prior -> checked(use, "oneHot", UnaryStep.oneHot(depth)), null, null);
    }

    static Model.Source extremum(Model.Source source, AuthoredModelEdit.Use use, int axis, boolean keep) {
        return edit(source, use, prior -> switch (prior.kind()) {
            case "argMin" -> UnaryStep.argMin(axis, keep);
            case "argMax" -> UnaryStep.argMax(axis, keep);
            default -> throw invalid(use.declaration());
        }, null, null);
    }

    static Model.Source tile(Model.Source source, AuthoredModelEdit.Use use, long[] repeats) {
        return edit(source, use, prior -> checked(use, "tile", UnaryStep.tile(repeats)), null, null);
    }

    static Model.Source pad(Model.Source source, AuthoredModelEdit.Use use, long[] before, long[] after, ScalarValue value) {
        return edit(source, use, prior -> checked(use, "pad", UnaryStep.pad(before, after, value)), null, null);
    }

    static Model.Source cast(Model.Source source, AuthoredModelEdit.Use use, DataType type) {
        var declaration = use.declaration();
        var next = checked(use, "cast", UnaryStep.cast(type));
        var configured = declaration.attributes().get("targetType");
        if (configured == null || use.node().inputs().size() != 1) throw invalid(declaration);
        if (type.name().equals(configured)) return source;
        var local = AuthoredModelEdit.region(source.graph(), use.region());
        var input = use.node().inputs().getFirst();
        var descriptor = local.value(input).descriptor();
        var policy = PrecisionPolicy.FLOAT32; // Explicit Cast does not consult the model's autocast policy.
        var prior = AuthoredActivation.template(UnaryStep.cast(DataType.valueOf(configured)).operation(), policy, descriptor);
        AuthoredActivation.match(prior, local, new AuthoredPorts(local), input, use.node().outputs().getFirst());
        var recipe = AuthoredActivation.template(next.operation(), policy, descriptor);
        var attributes = new LinkedHashMap<>(declaration.attributes());
        attributes.putAll(next.attributes());
        var tree = AuthoredModelEdit.editUse(source.structure(), declaration.useId().orElseThrow(), current ->
                new ModelStructure(current.layer(), current.children(), attributes, current.useId(), current.stateUses(), current.anchor()));
        return AuthoredModelEdit.replace(source, tree, use, recipe.nodes().getFirst().operation(), use.node().inputs());
    }

    private static void requireAxes(int[] axes, int count) {
        if (axes.length != count) throw new IllegalArgumentException("Expected " + count + " configured axes");
    }

    private static UnaryStep checked(AuthoredModelEdit.Use use, String kind, UnaryStep step) {
        if (!use.declaration().layer().kind().equals(kind)) throw invalid(use.declaration());
        return step;
    }

    private static Model.Source edit(Model.Source source, AuthoredModelEdit.Use use, UnaryOperator<UnaryStep> change,
                                     Shape shape, ScalarValue value) {
        var declaration = use.declaration();
        var configuration = declaration.attributes();
        var precision = configuration.get("transformPrecision");
        if (precision == null) throw invalid(declaration);
        if (use.node().operation() instanceof GraphOperation.Primitive primitive) {
            Operation next = switch (primitive.operation()) {
                case Operation.Full full when declaration.layer().kind().equals("full") && (shape != null || value != null) ->
                        new Operation.Full(shape == null ? full.shape() : shape, value == null ? full.value() : value);
                case IndexOperation.Iota iota when declaration.layer().kind().equals("iota") && shape != null ->
                        new IndexOperation.Iota(shape, shape.normalizeAxis(Integer.parseInt(configuration.get("axis"))), iota.dataType());
                default -> throw invalid(declaration);
            };
            if (next.equals(primitive.operation())) return source;
            var attributes = new LinkedHashMap<>(configuration);
            if (value != null) attributes.putAll(UnaryStep.full(((Operation.Full) next).shape(), value).attributes());
            var tree = AuthoredModelEdit.editUse(source.structure(), declaration.useId().orElseThrow(), current ->
                    new ModelStructure(current.layer(), current.children(), attributes, current.useId(), current.stateUses(), current.anchor()));
            return AuthoredModelEdit.replace(source, tree, use, new GraphOperation.Primitive(next), use.node().inputs());
        }
        var local = AuthoredModelEdit.region(source.graph(), use.region());
        var boundary = AuthoredUnaryBoundary.at(local, new AuthoredPorts(local), declaration);
        var prior = prior(declaration, boundary);
        var next = change.apply(prior);
        var attributes = new LinkedHashMap<>(configuration);
        attributes.putAll(next.attributes());
        var policy = PrecisionPolicy.valueOf(precision);
        return boundary.revise(source, use, attributes, boundary.template(prior.operation(), policy),
                boundary.template(next.operation(), policy));
    }

    static void requireCompatibleRetype(ModelStructure use, Graph local, AuthoredPorts ports) {
        var policy = use.attributes().get("transformPrecision");
        if (policy == null || ports.inputs(use).isEmpty()) return;
        try {
            var boundary = AuthoredUnaryBoundary.at(local, ports, use);
            boundary.match(boundary.template(prior(use, boundary).operation(), PrecisionPolicy.valueOf(policy)));
        } catch (IllegalArgumentException | IndexOutOfBoundsException error) {
            throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its declared transform", error);
        }
    }

    private static UnaryStep prior(ModelStructure use, AuthoredUnaryBoundary boundary) {
        var attributes = use.attributes();
        var producer = boundary.ports().producer(boundary.result());
        var operation = producer != null && producer.operation() instanceof GraphOperation.Primitive p ? p.operation() : null;
        var shape = boundary.graph().value(boundary.result()).descriptor().shape();
        return switch (use.layer().kind()) {
            case "reshape" -> UnaryStep.reshape(switch (operation) {
                case Operation.Reshape reshape -> reshape.targetShape();
                case IndexOperation.ReshapeChecked reshape -> reshape.targetShape();
                case null, default -> shape;
            });
            case "expand" -> UnaryStep.expand(shape);
            case "Flatten" -> UnaryStep.flatten(axis(attributes, "startAxis"), axis(attributes, "endAxis"));
            case "permute" -> UnaryStep.permute(Arrays.stream(longs(attributes, "axes")).mapToInt(Math::toIntExact).toArray());
            case "squeeze" -> UnaryStep.squeeze(axis(attributes, "axis"));
            case "expandDims" -> UnaryStep.expandDims(axis(attributes, "axis"));
            case "tile" -> UnaryStep.tile(longs(attributes, "repeats"));
            case "select" -> UnaryStep.select(axis(attributes, "axis"), number(attributes, "index"));
            case "oneHot" -> UnaryStep.oneHot(number(attributes, "depth"));
            case "argMin" -> UnaryStep.argMin(axis(attributes, "axis"), Boolean.parseBoolean(attributes.get("keepDimensions")));
            case "argMax" -> UnaryStep.argMax(axis(attributes, "axis"), Boolean.parseBoolean(attributes.get("keepDimensions")));
            case "sliceAxis" -> UnaryStep.sliceAxis(axis(attributes, "axis"), number(attributes, "start"),
                    number(attributes, "end"), number(attributes, "step"));
            case "pad" -> {
                if (!(operation instanceof IndexOperation.Pad padding)) throw invalid(use);
                yield UnaryStep.pad(longs(attributes, "before"), longs(attributes, "after"), padding.constantValue());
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
