package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.ActivationStep;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression.Unknown;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayDeque;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Objects;
import java.util.function.UnaryOperator;

/** Edits exactly the stored occurrence of the native tensor recipe. */
final class AuthoredActivation {
    private AuthoredActivation() {}

    static Model.Source revise(Model.Source source, AuthoredModelEdit.Use use, ActivationStep current,
                               ActivationStep target, String value) {
        var declaration = use.declaration();
        var oldLayer = declaration.layer();
        String prior = current.value(declaration.attributes());
        if (current == target && Objects.equals(prior, value)) return source;

        var local = AuthoredModelEdit.region(source.graph(), use.region());
        var ports = new AuthoredPorts(local);
        var result = declaration.anchor().orElseThrow().result();
        var input = operand(declaration, current, ports);
        var precision = PrecisionPolicy.valueOf(declaration.attributes().getOrDefault("activationPrecision",
                source.precision().name()));
        var descriptor = local.value(input).descriptor();
        var old = template(current, prior, precision, descriptor);
        var next = template(target, value, precision, descriptor);
        var mapped = match(old, local, ports, input, result);
        var attributes = new LinkedHashMap<>(declaration.attributes());
        if (target.option() != null) attributes.put(target.option(), value);
        var layer = new LayerInfo(oldLayer.name(), target.kind(), oldLayer.inputs(), oldLayer.outputs(), oldLayer.stateNames());
        var revised = new ModelStructure(layer, declaration.children(), attributes, declaration.useId(),
                declaration.stateUses(), declaration.anchor());
        var tree = AuthoredModelEdit.editUse(source.structure(), declaration.useId().orElseThrow(), ignored -> revised);
        if (old.equals(next)) return AuthoredModelEdit.withStructure(source, tree);
        int operation = singleChange(old, next);
        if (operation < 0) {
            AuthoredModelEdit.requireUniqueAnchor(source.structure(), declaration);
            UnaryFragmentPrivacy.require(source, local, use.region(), mapped, input, result, ports, null);
            return UnaryFragmentEdit.replace(source, tree, declaration.anchor().orElseThrow(), mapped, input, next);
        }
        var changed = ports.producer(mapped[old.nodes().get(operation).outputs().getFirst().value()]);
        if (!changed.outputs().contains(result))
            UnaryFragmentPrivacy.require(source, local, use.region(), mapped, input, result, ports, null);
        return AuthoredModelEdit.replace(source, tree, new AuthoredModelEdit.Use(declaration, changed),
                next.nodes().get(operation).operation(), changed.inputs());
    }

    static void requireCompatibleRetype(ModelStructure use, Graph region, AuthoredPorts ports) {
        var policy = use.attributes().get("activationPrecision");
        if (policy == null) return;
        var activation = ActivationStep.forKind(use.layer().kind());
        if (activation == null) return;
        var input = operand(use, activation, ports);
        var expected = template(activation, activation.value(use.attributes()), PrecisionPolicy.valueOf(policy),
                region.value(input).descriptor());
        try {
            match(expected, region, ports, input, use.anchor().orElseThrow().result());
        } catch (IllegalArgumentException mismatch) {
            throw new IllegalArgumentException("Retyping " + use.layer().name()
                    + " would change its declared activation axis or precision", mismatch);
        }
    }

    private static ValueId operand(ModelStructure use, ActivationStep activation, AuthoredPorts ports) {
        var inlets = ports.inputs(use);
        if (inlets.size() != 1) throw invalid();
        if (!activation.hasInlet()) return inlets.getFirst();
        return use.children().stream().filter(child -> child.layer().kind().equals("ScopeInput"))
                .findFirst().orElseThrow(AuthoredActivation::invalid).anchor().orElseThrow().result();
    }

    private static int singleChange(Graph old, Graph next) {
        if (!old.values().equals(next.values()) || !old.inputs().equals(next.inputs())
                || !old.outputs().equals(next.outputs()) || old.nodes().size() != next.nodes().size()) return -1;
        int changed = -1;
        for (int i = 0; i < old.nodes().size(); i++) {
            var before = old.nodes().get(i);
            var after = next.nodes().get(i);
            if (before.equals(after)) continue;
            if (changed >= 0 || !before.inputs().equals(after.inputs()) || !before.outputs().equals(after.outputs()))
                return -1;
            changed = i;
        }
        return changed;
    }

    private static Graph template(ActivationStep activation, String option, PrecisionPolicy precision,
                                  TensorDescriptor descriptor) {
        return template(activation.bind(option), precision, descriptor);
    }

    static Graph template(UnaryOperator<Tensor> operation, PrecisionPolicy precision, TensorDescriptor descriptor) {
        var input = Tensor.input(descriptor);
        var scope = switch (precision) {
            case MIXED_FLOAT16, MIXED_BFLOAT16 -> Autocast.to(precision.computeType());
            default -> Autocast.disabled();
        };
        var output = scope.call(() -> operation.apply(input));
        return GraphCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(List.of(input))).graph();
    }

    private record Values(ValueId pattern, ValueId actual) {}

    static ValueId[] match(Graph pattern, Graph actual, AuthoredPorts ports, ValueId input, ValueId output) {
        return match(pattern, actual, ports, List.of(input), output);
    }

    static ValueId[] match(Graph pattern, Graph actual, AuthoredPorts ports, List<ValueId> inputs, ValueId output) {
        var producers = new AuthoredPorts(pattern);
        var mapped = new ValueId[pattern.values().size()];
        var used = new HashSet<ValueId>();
        var shapes = new Shapes();
        var pending = new ArrayDeque<Values>();
        pending.add(new Values(pattern.outputs().getFirst(), output));
        while (!pending.isEmpty()) {
            var pair = pending.removeLast();
            int id = pair.pattern().value();
            if (mapped[id] != null) {
                if (!mapped[id].equals(pair.actual())) throw invalid();
                continue;
            }
            var expectedType = pattern.value(pair.pattern()).descriptor();
            var actualType = actual.value(pair.actual()).descriptor();
            if (!used.add(pair.actual()) || !expectedType.hasSameElementType(actualType)
                    || !shapes.same(expectedType.shape(), actualType.shape())) throw invalid();
            mapped[id] = pair.actual();
            int formal = pattern.inputs().indexOf(pair.pattern());
            if (formal >= 0) {
                if (!pair.actual().equals(inputs.get(formal))) throw invalid();
                continue;
            }
            var expected = producers.producer(pair.pattern());
            var node = ports.producer(pair.actual());
            if (node == null || node.outputs().size() != 1 || !shapes.sameOperation(expected.operation(), node.operation())
                    || expected.inputs().size() != node.inputs().size()) throw invalid();
            for (int i = 0; i < node.inputs().size(); i++)
                pending.add(new Values(expected.inputs().get(i), node.inputs().get(i)));
        }
        return mapped;
    }

    /** Fresh shape axes in an unranked recipe are consistently renamed, never wildcarded. */
    private static final class Shapes {
        private final HashMap<Unknown, Unknown> renamed = new HashMap<>();
        private final HashSet<Unknown> used = new HashSet<>();

        boolean same(Shape expected, Shape actual) {
            if (!expected.isRanked() || !actual.isRanked()) return expected.equals(actual);
            if (expected.rank() != actual.rank()) return false;
            for (int i = 0; i < expected.rank(); i++) {
                var a = expected.dimension(i);
                var b = actual.dimension(i);
                if (a instanceof ExpressionDimension left && left.expression() instanceof Unknown pattern
                        && b instanceof ExpressionDimension right && right.expression() instanceof Unknown value) {
                    var existing = renamed.get(pattern);
                    if (existing != null) {
                        if (!existing.equals(value)) return false;
                    } else {
                        if (pattern.minimum() != value.minimum() || !pattern.maximum().equals(value.maximum())
                                || !used.add(value)) return false;
                        renamed.put(pattern, value);
                    }
                } else if (!a.equals(b)) return false;
            }
            return true;
        }

        boolean sameOperation(GraphOperation expected, GraphOperation actual) {
            if (expected instanceof GraphOperation.Primitive p && p.operation() instanceof Operation.ReshapeFromShape a
                    && actual instanceof GraphOperation.Primitive q && q.operation() instanceof Operation.ReshapeFromShape b) {
                return a.allowZero() == b.allowZero() && same(a.outputShape(), b.outputShape());
            }
            return expected.equals(actual);
        }
    }

    private static IllegalArgumentException invalid() {
        return new IllegalArgumentException("The saved use does not match its declared native recipe");
    }
}
