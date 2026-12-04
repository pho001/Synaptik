package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.IntFunction;
import java.util.function.IntUnaryOperator;

/**
 * Dense derivatives for closed tensor functions whose rank or extents may be determined during execution.
 * The returned expressions use the ordinary runtime-shape IR and can be published with a polymorphic function.
 * Discrete decisions are held fixed. Runtime branches and loops can rematerialize pure computations.
 * Runtime conditionals and loops retain the actual samples, dropout masks and executed paths
 * needed by their pullbacks. Loop tapes use packed shapes for residuals that cannot be stacked.
 * Reverse execution never draws new lanes.
 */
public final class RuntimeAutograd {
    private RuntimeAutograd() {}

    /** Returns whether differentiation encounters runtime rank or a runtime control operation. */
    public static boolean needsRuntimeAdjoints(Tensor output) {
        return RuntimeAdjointGraph.needsRuntimeAdjoints(output);
    }

    /** Returns a scalar INT64 expression for the actual number of elements. */
    public static Tensor elements(Tensor value) {
        return RuntimeAdjointGraph.elements(value);
    }

    /**
     * Propagates a cotangent through one result of a closed function.
     * The cotangent must have the selected result's logical dtype and concrete shape in this
     * invocation, but can have independently declared symbolic extents. Its lanes are consumed
     * in logical order. Targets are zero-based formal indices.
     * Each derivative has the selected operand's descriptor, including disconnected zeros.
     */
    public static List<Tensor> vjp(FunctionBody body, int output, List<Tensor> arguments,
                                   Tensor cotangent, List<Integer> targets) {
        return Autocast.disabled().call(() -> {
            var root = body.outputs().get(output);
            var requested = requested(body, root, targets);
            var bindings = bindings(body, arguments);
            return requested.isEmpty() ? List.of()
                    : RuntimeAdjointGraph.vjp(root, requested, bindings, cotangent, RuntimeAutograd::runtimeShape);
        });
    }

    /**
     * Returns Jacobians of one result in target order, with output axes followed by input axes.
     * Targets are zero-based formal indices. Unknown ranks are kept unranked.
     */
    public static List<Tensor> jacobian(FunctionBody body, int output, List<Tensor> arguments, List<Integer> targets) {
        return jacobian(body, output, arguments, targets, ignored -> -1, RuntimeAutograd::runtimeShape);
    }

    /**
     * Constructs dense Jacobians using a caller-provided factory for runtime extents.
     * If the result rank cannot be inferred, {@code declaredRank} supplies the rank by Jacobian index,
     * or {@code -1} for unranked. The factory receives either that rank or the inferred rank.
     */
    public static List<Tensor> jacobian(FunctionBody body, int output, List<Tensor> arguments, List<Integer> targets,
                                        IntUnaryOperator declaredRank, IntFunction<Shape> runtimeShape) {
        return Autocast.disabled().call(() -> {
            var root = body.outputs().get(output);
            var requested = requested(body, root, targets);
            var bindings = bindings(body, arguments);
            return requested.isEmpty() ? List.of()
                    : RuntimeLaneRules.jacobian(root, requested, bindings, declaredRank, runtimeShape);
        });
    }

    /** Constructs same-point Jacobians using saved producer results and inferred result ranks. */
    public static List<Tensor> jacobianFromRecorded(FunctionBody body, int output, List<Integer> targets,
                                                    Map<Tensor, Tensor> recorded) {
        return jacobianFromRecorded(body, output, targets, recorded, _ -> -1, RuntimeAutograd::runtimeShape);
    }

    /**
     * Constructs same-point Jacobians with saved producer results from that exact invocation.
     * Saved values supply primal data, not independent coordinates: their original producers
     * still contribute local pullbacks. In particular, supplying the result and mask of an
     * executed dropout means that constructing or executing the derivative does not draw again.
     * A recorded stochastic fixed scan is passed as a unit: its carry, emissions and
     * residual histories must come from the same forward invocation.
     * This API must not be used to transfer residuals between different evaluation points.
     */
    public static List<Tensor> jacobianFromRecorded(FunctionBody body, int output, List<Integer> targets,
                                                    Map<Tensor, Tensor> recorded, IntUnaryOperator declaredRank,
                                                    IntFunction<Shape> runtimeShape) {
        if (recorded.isEmpty()) return jacobian(body, output, body.formals(), targets, declaredRank, runtimeShape);
        return Autocast.disabled().call(() -> {
            var root = body.outputs().get(output);
            var requested = requested(body, root, targets);
            if (requested.isEmpty()) return List.of();
            var producers = new HashSet<>(body.producers());
            var saved = new IdentityHashMap<Tensor, Tensor>(recorded.size());
            for (var entry : recorded.entrySet()) {
                var value = entry.getKey();
                var observation = entry.getValue();
                if (value.provenance().isEmpty() || !producers.contains(value.provenance().orElseThrow().producer())
                        || !value.descriptor().hasSameElementType(observation.descriptor())
                        || !compatibleShape(value.descriptor().shape(), observation.descriptor().shape()))
                    throw new IllegalArgumentException("Recorded primal must match a producer result of the same function");
                saved.put(value, observation);
                // Distinct published names may require a contiguous copy of
                // the same residual. The pullback reads the producer's slot.
                var source = observedSource(value);
                if (source != value && source.provenance().isPresent()) saved.putIfAbsent(source, observation);
            }
            return RuntimeAdjointGraph.jacobian(root, requested, bindings(body, body.formals()), saved, declaredRank, runtimeShape);
        });
    }

    private static Tensor observedSource(Tensor value) {
        for (;;) {
            var origin = value.provenance().orElse(null);
            if (origin == null || !(origin.producer().operation() instanceof IndexOperation.Contiguous)) return value;
            value = origin.producer().inputs().getFirst();
        }
    }

    private static boolean compatibleShape(Shape expected, Shape supplied) {
        if (!expected.isRanked() || !supplied.isRanked()) return true;
        if (expected.rank() != supplied.rank()) return false;
        for (int axis = 0; axis < expected.rank(); axis++) {
            var left = expected.dimension(axis).staticSize();
            var right = supplied.dimension(axis).staticSize();
            if (left.isPresent() && right.isPresent() && left.getAsLong() != right.getAsLong()) return false;
        }
        return true;
    }

    private static List<Tensor> requested(FunctionBody body, Tensor root, List<Integer> targets) {
        var requested = targets.stream().map(body.formals()::get).toList();
        if (!RuntimeAdjointGraph.floating(root) || requested.stream().anyMatch(value -> !RuntimeAdjointGraph.floating(value)))
            throw new IllegalArgumentException("Runtime autograd requires dense floating outputs and targets");
        return requested;
    }

    private static IdentityHashMap<Tensor, Tensor> bindings(FunctionBody body, List<Tensor> arguments) {
        var formals = body.formals();
        if (formals.size() != arguments.size()) throw new IllegalArgumentException("Runtime autograd argument count mismatch");
        var bindings = new IdentityHashMap<Tensor, Tensor>(formals.size());
        for (int i = 0; i < formals.size(); i++) {
            var formal = formals.get(i);
            var argument = arguments.get(i);
            if (!formal.descriptor().equals(argument.descriptor()))
                throw new IllegalArgumentException("Runtime autograd argument descriptor mismatch at position " + i);
            bindings.put(formal, argument);
        }
        return bindings;
    }

    static Shape runtimeShape(int rank) {
        if (rank < 0) return Shape.unranked();
        var dimensions = new Dimension[rank];
        for (int i = 0; i < rank; i++) dimensions[i] = DimensionExpressions.unknown(0, Optional.empty());
        return Shape.ofDimensions(dimensions);
    }
}
