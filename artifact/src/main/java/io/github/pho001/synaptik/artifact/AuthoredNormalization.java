package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.internal.NormalizationState;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.LinkedHashMap;
import java.util.List;

/** Revises native normalization coefficients without sampling or replacing the owned state. */
final class AuthoredNormalization {
    private AuthoredNormalization() {}

    static Model.Source revise(Model.Source source, AuthoredModelEdit.Use use, double value, boolean momentum) {
        var declaration = use.declaration();
        var kind = declaration.layer().kind();
        if (!declaration.attributes().containsKey("normalizationPrecision") || momentum && !kind.equals("BatchNorm"))
            throw new IllegalArgumentException("Expected an authored normalization with this option");
        if (!Double.isFinite(value) || (momentum ? value < 0 || value > 1 : value <= 0))
            throw new IllegalArgumentException(momentum ? "momentum must be finite and in [0, 1]" : "epsilon must be finite and positive");
        var key = momentum ? "momentum" : "epsilon";
        var current = declaration.attributes().get(key);
        var text = Double.toString(value);
        if (text.equals(current)) return source;
        var attributes = new LinkedHashMap<>(declaration.attributes());
        attributes.put(key, text);
        var tree = AuthoredModelEdit.editUse(source.structure(), declaration.useId().orElseThrow(), node ->
                new ModelStructure(node.layer(), node.children(), attributes, node.useId(), node.stateUses(), node.anchor()));
        var node = use.node();
        GraphOperation replacement;
        if (kind.equals("BatchNorm") && node.operation() instanceof GraphOperation.If modes) {
            var training = modes.whenTrue();
            var trained = batchProducer(training, true);
            var norm = (NeuralOperation.BatchNormTraining) nativeOp(trained);
            var epsilon = momentum ? norm.epsilon() : coefficient(value, norm.epsilon());
            var weight = momentum ? coefficient(value, norm.momentum()) : norm.momentum();
            var train = editMode(training, trained, new NeuralOperation.BatchNormTraining(norm.channelAxis(), weight, epsilon));
            var infer = modes.whenFalse();
            if (!momentum) {
                var inferred = batchProducer(infer, false);
                var eval = (NeuralOperation.BatchNormInference) nativeOp(inferred);
                infer = editMode(infer, inferred, new NeuralOperation.BatchNormInference(eval.channelAxis(),
                        coefficient(value, eval.epsilon())));
            }
            replacement = new GraphOperation.If(train, infer);
        } else if (node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof NeuralOperation.AffineLayerNorm norm && kind.equals("LayerNorm")) {
            replacement = new GraphOperation.Primitive(new NeuralOperation.AffineLayerNorm(norm.normalizedShape(),
                    coefficient(value, norm.epsilon())));
        } else if (node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof NeuralOperation.AffineRmsNorm norm && kind.equals("RMSNorm")) {
            replacement = new GraphOperation.Primitive(new NeuralOperation.AffineRmsNorm(norm.normalizedShape(),
                    coefficient(value, norm.epsilon())));
        } else if (kind.equals("GroupNorm") || kind.equals("InstanceNorm")) {
            float input = (float) value;
            if (!Float.isFinite(input) || input <= 0) throw new IllegalArgumentException("epsilon must be finite and positive in FLOAT32");
            float previous = (float) Double.parseDouble(current);
            if (input == previous) return AuthoredModelEdit.withStructure(source, tree);
            node = spatialEpsilon(source, AuthoredModelEdit.region(source.graph(), use.region()), use, previous);
            var old = (ElementwiseOperation.ScalarAdd) nativeOp(node);
            replacement = new GraphOperation.Primitive(new ElementwiseOperation.ScalarAdd(coefficient(input, old.value())));
        } else throw new IllegalArgumentException("Missing the native normalization producer");
        if (replacement.equals(node.operation())) return AuthoredModelEdit.withStructure(source, tree);
        return AuthoredModelEdit.replace(source, tree, new AuthoredModelEdit.Use(declaration, node), replacement, node.inputs());
    }

    private static ScalarValue coefficient(double value, ScalarValue old) {
        return NormalizationState.scalar(value, old.dataType());
    }

    private static GraphNode batchProducer(GraphRegion region, boolean training) {
        var ports = new AuthoredPorts(region.graph());
        var result = beforeStorageCast(ports, region.results().getFirst());
        var node = ports.producer(result);
        var operation = nativeOp(node);
        boolean expected = training ? operation instanceof NeuralOperation.BatchNormTraining
                : operation instanceof NeuralOperation.BatchNormInference;
        if (!expected || !node.outputs().getFirst().equals(result))
            throw new IllegalArgumentException("Missing the mode-specific BatchNorm activation producer");
        if (training && (region.results().size() != 3
                || !beforeStorageCast(ports, region.results().get(1)).equals(node.outputs().get(1))
                || !beforeStorageCast(ports, region.results().get(2)).equals(node.outputs().get(2))))
            throw new IllegalArgumentException("BatchNorm running statistics must be published by the activation producer");
        return node;
    }

    private static ValueId beforeStorageCast(AuthoredPorts ports, ValueId value) {
        for (var node = ports.producer(value); node != null; node = ports.producer(value)) {
            if (!(node.operation() instanceof GraphOperation.Alias) && !(nativeOp(node) instanceof Operation.Cast)) break;
            value = node.inputs().getFirst();
        }
        return value;
    }

    private static GraphRegion editMode(GraphRegion region, GraphNode node, Operation operation) {
        if (operation.equals(nativeOp(node))) return region;
        var rewritten = GraphEdit.replace(region.graph(), node.id(), new GraphOperation.Primitive(operation), node.inputs());
        return new GraphRegion(rewritten.graph(), region.results(), region.residuals());
    }

    private static GraphNode spatialEpsilon(Model.Source source, Graph graph, AuthoredModelEdit.Use use, float epsilon) {
        var ports = new AuthoredPorts(graph);
        var pending = new ArrayDeque<ValueId>();
        var seen = new BitSet();
        var inlet = use.declaration().children().stream().filter(child -> child.layer().kind().equals("ScopeInput"))
                .findFirst().orElseThrow().anchor().orElseThrow().result();
        pending.add(use.declaration().anchor().orElseThrow().result());
        GraphNode stabilizer = null;
        while (!pending.isEmpty()) {
            var value = pending.removeLast();
            if (value.equals(inlet) || seen.get(value.value())) continue;
            seen.set(value.value());
            var node = ports.producer(value);
            if (node == null) continue;
            if (nativeOp(node) instanceof Operation.Sqrt) {
                var candidate = ports.producer(node.inputs().getFirst());
                if (nativeOp(candidate) instanceof ElementwiseOperation.ScalarAdd add
                        && add.value().equals(coefficient(epsilon, add.value()))) {
                    if (stabilizer != null) throw new IllegalArgumentException("Ambiguous variance stabilizer");
                    stabilizer = candidate;
                }
            }
            pending.addAll(node.inputs());
        }
        if (stabilizer == null) throw new IllegalArgumentException("Missing the native spatial variance stabilizer");
        var start = stabilizer.outputs().getFirst();
        var affected = new BitSet();
        affected.set(start.value());
        var fragment = new ArrayList<ValueId>();
        fragment.add(start);
        for (var node : graph.nodes()) {
            if (node.inputs().stream().noneMatch(input -> affected.get(input.value()))) continue;
            for (var value : node.outputs()) if (seen.get(value.value())) {
                affected.set(value.value());
                fragment.add(value);
            }
        }
        UnaryFragmentPrivacy.require(source, graph, use.region(), fragment.toArray(ValueId[]::new), inlet,
                use.declaration().anchor().orElseThrow().result(), ports, null);
        return stabilizer;
    }

    private static Operation nativeOp(GraphNode node) {
        return node != null && node.operation() instanceof GraphOperation.Primitive primitive ? primitive.operation() : null;
    }

    static void validateChangedInput(ModelStructure use, List<TensorDescriptor> inputs) {
        if (!use.attributes().containsKey("normalizationPrecision")) return;
        var before = use.layer().inputs().getFirst();
        var after = inputs.getFirst();
        if (!before.hasSameElementType(after))
            throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its normalization precision");
        switch (use.layer().kind()) {
            case "GroupNorm", "InstanceNorm" -> {
                if (!before.shape().equals(after.shape()))
                    throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its spatial normalization recipe");
            }
            case "BatchNorm" -> {
                int axis = Integer.parseInt(use.attributes().get("channelAxis"));
                if (!after.shape().isRanked() || axis >= after.shape().rank()
                        || !before.shape().dimension(axis).equals(after.shape().dimension(axis)))
                    throw new IllegalArgumentException("Retyping " + use.layer().name() + " would change its running-statistics channels");
            }
            default -> { }
        }
    }
}
