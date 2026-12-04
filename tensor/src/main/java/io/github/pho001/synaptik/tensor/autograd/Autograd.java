package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Gradients;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.StructuredScopes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.BinaryOps;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.IntFunction;
import java.util.function.IntUnaryOperator;

/**
 * Symbolic reverse-mode derivatives of floating outputs with respect to floating tensors.
 * Derivative construction suspends ambient autocast and follows the already-typed primal graph.
 *
 * <p>Gradients are expressions, not downloaded arrays: evaluate them through the execution/runtime
 * APIs with explicit input bindings. A tensor is identified by object identity, so two input
 * declarations with equal descriptors remain independent differentiation targets. For multiple
 * targets prefer one {@link #backward(Tensor)} call followed by {@link Gradients#get(Tensor)}.
 * No mutable gradient field is attached to a tensor.</p>
 *
 * <p>For {@code loss = sum(x * x)}, the returned expression denotes {@code 2 * x}; for
 * {@code x = [2, -3]} its numerical value is {@code [4, -6]}. Broadcasting contributions
 * are summed back to operand shapes rather than expanded gradients being returned.</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="automaticDifferentiation"}
 *
 * @see Tensor#backward()
 * @see Gradients
 */
public final class Autograd {
    private Autograd() {
    }

    /**
     * Constructs the derivative of output with respect to input as an ordinary lazy expression.
     * A disconnected input receives a zero constant with its own descriptor.
     * Contributions are reduced to each input's shape and cast back to its type before accumulation;
     * integral and Boolean conversion boundaries carry no gradient.
     * Repeating this call repeats symbolic differentiation; it does not reuse or mutate an earlier
     * result. For example, differentiating {@code x.mul(x).sum()} with respect to vector
     * {@code x} constructs a vector with the same descriptor as {@code x}, denoting twice its values.
     * The scalar seed is one. Discrete branch/stopping decisions are not differentiated.
     * @param output non-null floating scalar to differentiate
     * @param input non-null floating target of any rank, including empty or symbolic shapes
     * @return an ordinary lazy gradient with the target's data type and shape
     * @throws NullPointerException if output or input is null
     * @throws IllegalArgumentException if output is not a floating scalar or input is not floating
     */
    public static Tensor grad(Tensor output, Tensor input) {
        Objects.requireNonNull(output, "output");
        Objects.requireNonNull(input, "input");
        requireFloatingScalar(output, "output");
        requireFloating(input, "input");

        return differentiate(output).get(input);
    }

    /**
     * Constructs all differentiably reachable floating gradients in one reverse traversal.
     * The result retains the output seed, intermediate adjoints and input gradients as ordinary
     * lazy tensors. Each call constructs an independent result without accumulating mutable state.
     * The seed for {@code output} is one; selecting {@code result.get(output)} therefore denotes one.
     * Selecting a disconnected floating tensor returns its typed zero rather than adding a graph
     * dependency on that tensor. Intermediate bindings can be selected just like input leaves.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="automaticDifferentiation"}
     *
     * @param output non-null floating scalar to differentiate
     * @return immutable symbolic gradient bindings for this output
     * @throws NullPointerException if output is null
     * @throws IllegalArgumentException if output is not a floating scalar
     */
    public static Gradients backward(Tensor output) {
        Objects.requireNonNull(output, "output");
        requireFloatingScalar(output, "output");
        return differentiate(output);
    }

    /**
     * Propagates an explicit cotangent backwards through a floating output.
     * The cotangent is used as the seed, not differentiated by this traversal.
     * Its descriptor must match the output, including symbolic dimensions.
     *
     * @param output floating output of any rank
     * @param cotangent incoming adjoint with the same descriptor as the output
     * @return immutable bindings for the vector–Jacobian product
     * @throws NullPointerException if either argument is null
     * @throws IllegalArgumentException if the output is not floating or the descriptors differ
     */
    public static Gradients vjp(Tensor output, Tensor cotangent) {
        return vjp(output, cotangent, Set.of());
    }

    /**
     * Propagates a cotangent through an existing primal graph, treating the specified
     * values as independent operands. The gradient at an independent value is
     * returned but is not propagated through that value's producer.
     *
     * @param output floating output of any rank
     * @param cotangent incoming adjoint with the same descriptor as the output
     * @param independent graph values at which to stop the traversal
     * @return immutable bindings for the partial vector–Jacobian product
     */
    public static Gradients vjp(Tensor output, Tensor cotangent, Set<Tensor> independent) {
        Objects.requireNonNull(output, "output");
        Objects.requireNonNull(cotangent, "cotangent");
        requireFloating(output, "output");
        if (!output.descriptor().equals(cotangent.descriptor()))
            throw new IllegalArgumentException("Autograd cotangent must match output: " + cotangent.descriptor()
                    + " != " + output.descriptor());
        StructuredScopes.validate(List.of(cotangent));
        return differentiate(output, cotangent, Set.copyOf(independent));
    }

    /**
     * Constructs Jacobians at an existing primal point. Each result has
     * the output axes followed by the corresponding input axes. Primal values
     * invariant in the seed are computed outside the reverse scan, so stochastic
     * operands shared with the forward graph retain their occurrence identity.
     * Runtime-rank values and supported runtime control use lane-wise pullbacks.
     *
     * @param output floating output
     * @param inputs floating differentiation targets
     * @param fixed additional graph values treated as independent
     * @return one Jacobian per input, in input order
     */
    public static List<Tensor> jacobian(Tensor output, List<Tensor> inputs, Set<Tensor> fixed) {
        if (Autocast.isEnabled()) return Autocast.disabled().call(() -> jacobian(output, inputs, fixed));
        var targets = List.copyOf(inputs);
        var independent = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        independent.addAll(Set.copyOf(fixed));
        independent.addAll(targets);
        var shape = output.descriptor().shape();
        if (targets.isEmpty()) return List.of();
        if (RuntimeAdjointGraph.needsRuntimeAdjoints(output, independent)
                || targets.stream().anyMatch(value -> !value.descriptor().shape().isRanked())) {
            requireFloating(output, "output");
            for (var target : targets) requireFloating(target, "input");
            StructuredScopes.validate(List.of(output));
            return RuntimeLaneRules.jacobian(output, targets, RuntimeAdjointGraph.identityArguments(output, independent),
                    ignored -> -1, RuntimeAutograd::runtimeShape);
        }
        var type = output.descriptor().dataType();
        if (shape.rank() == 0) {
            var gradients = vjp(output, Tensor.scalar(ScalarValue.one(type)), independent);
            return targets.stream().map(gradients::get).toList();
        }
        Dimension elements = new StaticDimension(1);
        for (var dimension : shape.dimensions()) elements = DimensionExpressions.multiply(elements, dimension);
        var outputExtents = shape.isFullyStatic() ? null : RuntimeShapeOps.shape(output);
        var rowCount = outputExtents == null ? null : outputExtents.prod();
        var laneShape = Shape.ofDimensions(elements);
        var lanes = rowCount == null ? Tensor.iota(laneShape, 0, DataType.INT64) : RuntimeShapeOps.iota(rowCount, laneShape);
        var index = Tensor.input(DataType.INT64, Shape.scalar());
        var unit = lanes.equalTo(index).cast(type);
        var seed = outputExtents == null ? unit.reshape(shape) : RuntimeShapeOps.reshape(unit, outputExtents, true, shape);
        var gradients = vjp(output, seed, independent);
        var rows = targets.stream().map(gradients::get).toList();

        var varying = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        varying.add(index);
        for (var producer : topologicalOrder(rows, Set.of(index))) {
            // Scratch initializers belong to a single pullback. Do not turn them into
            // shared region inputs when the lowering can use them as destinations.
            if (producer.operation() instanceof Operation.Full || producer.operation() instanceof Operation.FullFromShape
                    || producer.inputs().stream().anyMatch(varying::contains)) varying.addAll(producer.outputs());
        }
        var formals = new ArrayList<Tensor>();
        var actuals = new ArrayList<Tensor>();
        var captures = new IdentityHashMap<Tensor, Tensor>();
        var seen = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        var pending = new ArrayDeque<Tensor>(rows);
        while (!pending.isEmpty()) {
            var value = pending.removeFirst();
            if (value == index || !seen.add(value)) continue;
            if (varying.contains(value)) pending.addAll(value.provenance().orElseThrow().producer().inputs());
            else {
                var formal = Tensor.input(value.descriptor());
                captures.put(value, formal);
                actuals.add(value);
                formals.add(formal);
            }
        }
        captures.put(index, index);
        var local = RuntimeAdjointGraph.evaluateRegion(RuntimeAdjointGraph.order(rows, captures.keySet()), captures);
        var emissions = rows.stream().map(local::get).toList();
        List<Tensor> history;
        if (outputExtents == null && scanShapes(formals) && scanShapes(emissions)) {
            var body = new ScanBody(List.of(), List.of(index), formals, List.of(), emissions);
            history = Scan.apply(List.of(), List.of(lanes), actuals, body, false).outputs();
        } else {
            // These ranked rows can be specialized independently at execution. They
            // need not satisfy the compiled Scan's single-symbol batch restriction.
            var condition = Tensor.input(DataType.BOOL, Shape.scalar());
            var parameters = new ArrayList<Tensor>(formals.size() + 2);
            parameters.add(index);
            parameters.add(condition);
            parameters.addAll(formals);
            var returns = new ArrayList<Tensor>(emissions.size() + 1);
            returns.add(condition);
            returns.addAll(emissions);
            var limit = rowCount == null ? Tensor.scalar(ScalarValue.int64(shape.elementCount())) : rowCount;
            history = RuntimeControlOps.loop(limit, Tensor.scalar(ScalarValue.bool(true)), List.of(), actuals,
                    FunctionBody.recomputing(parameters, returns), true, false);
        }
        var results = new ArrayList<Tensor>(targets.size());
        for (int i = 0; i < targets.size(); i++) {
            var axes = new ArrayList<>(shape.dimensions());
            axes.addAll(targets.get(i).descriptor().shape().dimensions());
            var result = Shape.ofDimensions(axes.toArray(Dimension[]::new));
            results.add(result.isFullyStatic() ? history.get(i).reshape(result)
                    : RuntimeShapeOps.reshape(history.get(i), Tensor.concat(0, RuntimeShapeOps.shape(output),
                            RuntimeShapeOps.shape(targets.get(i))), true, result));
        }
        return List.copyOf(results);
    }

    /**
     * Evaluates Jacobians of a closed function at explicit arguments. Targets are
     * zero-based formal indices and remain independent even if arguments share a tensor.
     * A stochastic function must take its starting RNG state explicitly. Its Jacobians use
     * the replay's primal values; this method publishes no state updates.
     */
    public static List<Tensor> jacobianAt(FunctionBody function, int output, List<Tensor> arguments, List<Integer> targets) {
        return jacobianAt(function, output, arguments, targets, _ -> -1, RuntimeAutograd::runtimeShape);
    }

    /**
     * Evaluates a closed Jacobian with optional rank hints for runtime results.
     * Selects runtime lane sweeps when a compiled scan cannot share the formal
     * extents. Hints are indexed by the position in {@code targets}; a negative
     * hint leaves the rank unknown. All other contracts match {@link #jacobianAt(FunctionBody, int, List, List)}.
     */
    public static List<Tensor> jacobianAt(FunctionBody function, int output, List<Tensor> arguments, List<Integer> targets,
                                          IntUnaryOperator declaredRank, IntFunction<Shape> runtimeShape) {
        var formals = function.formals();
        if (formals.size() != arguments.size()) throw new IllegalArgumentException("Jacobian argument count differs from the formals");
        var bindings = new IdentityHashMap<Tensor, Tensor>(formals.size());
        boolean originalPoint = true;
        for (int i = 0; i < formals.size(); i++) {
            var formal = formals.get(i);
            var argument = arguments.get(i);
            if (!formal.descriptor().equals(argument.descriptor()))
                throw new IllegalArgumentException("Jacobian argument descriptor differs at position " + i);
            originalPoint &= formal == argument;
            bindings.put(formal, argument);
        }
        var value = function.outputs().get(output);
        var shape = value.descriptor().shape();
        if (!shape.isRanked() || RuntimeAdjointGraph.needsRuntimeAdjoints(value, bindings.keySet())
                || targets.stream().map(formals::get).anyMatch(formal -> !formal.descriptor().shape().isRanked())
                || shape.rank() > 0 && !scanShapes(formals))
            return RuntimeAutograd.jacobian(function, output, arguments, targets, declaredRank, runtimeShape);
        var gradients = jacobian(value, targets.stream().map(formals::get).toList(), bindings.keySet());
        return originalPoint ? gradients : TensorExpressions.substitute(gradients, bindings);
    }

    /**
     * Evaluates a closed expression at an explicit point. Coordinates can be intermediate
     * values and are independent even when their replacement arguments alias each other.
     * Frozen values keep their originals. A stochastic expression uses the supplied entry
     * token and never publishes an update to it.
     */
    public static List<Tensor> jacobianAt(Tensor output, List<Tensor> coordinates, List<Tensor> arguments,
                                          List<Integer> targets, Set<Tensor> frozen, Optional<GraphRngState> randomEntry) {
        return jacobianAt(output, coordinates, arguments, targets, frozen, randomEntry, _ -> -1, RuntimeAutograd::runtimeShape);
    }

    /** Evaluates a closed expression with the same optional runtime rank hints as a closed function. */
    public static List<Tensor> jacobianAt(Tensor output, List<Tensor> coordinates, List<Tensor> arguments,
                                          List<Integer> targets, Set<Tensor> frozen, Optional<GraphRngState> randomEntry,
                                          IntUnaryOperator declaredRank, IntFunction<Shape> runtimeShape) {
        if (Autocast.isEnabled()) return Autocast.disabled().call(
                () -> jacobianAt(output, coordinates, arguments, targets, frozen, randomEntry, declaredRank, runtimeShape));
        requireFloating(output, "output");
        if (coordinates.size() != arguments.size())
            throw new IllegalArgumentException("Jacobian point arity differs from its coordinates");
        for (int target : targets) requireFloating(coordinates.get(target), "coordinate");
        var substitutions = new IdentityHashMap<Tensor, Tensor>(coordinates.size());
        boolean originalPoint = true;
        for (int i = 0; i < coordinates.size(); i++) {
            var coordinate = coordinates.get(i);
            var argument = arguments.get(i);
            var original = coordinate.descriptor();
            var replacement = argument.descriptor();
            if (!replacement.equals(original) && (original.shape().isRanked() || !replacement.shape().isRanked()
                    || !original.hasSameElementType(replacement)))
                throw new IllegalArgumentException("Jacobian argument descriptor differs at coordinate " + i);
            originalPoint &= coordinate == argument;
            if (substitutions.putIfAbsent(coordinate, argument) != null)
                throw new IllegalArgumentException("Jacobian coordinates must be distinct");
        }
        var entry = randomEntry.map(GraphRngState::tensor).orElse(null);
        var captures = new ArrayList<Tensor>();
        var seen = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        var pending = new ArrayDeque<Tensor>();
        pending.push(output);
        boolean usesRandom = false;
        while (!pending.isEmpty()) {
            var value = pending.pop();
            if (!seen.add(value) || substitutions.containsKey(value)) continue;
            if (value == entry) { usesRandom = true; continue; }
            if (frozen.contains(value)) { captures.add(value); continue; }
            var source = value.provenance().orElseThrow(() -> new IllegalArgumentException(
                    "Jacobian expression depends on a value outside its coordinates and frozen captures"));
            source.producer().inputs().forEach(pending::push);
        }
        if (targets.isEmpty()) return List.of();
        if (usesRandom && originalPoint) {
            for (var value : captures) substitutions.put(value, value);
            substitutions.put(entry, entry);
            return jacobian(output, targets.stream().map(coordinates::get).toList(), substitutions.keySet());
        }
        if (usesRandom) captures.add(entry);
        var formals = new ArrayList<Tensor>(coordinates.size() + captures.size());
        var actuals = new ArrayList<Tensor>(arguments.size() + captures.size());
        for (int i = 0; i < coordinates.size(); i++) {
            var argument = arguments.get(i);
            var formal = Tensor.input(argument.descriptor());
            substitutions.put(coordinates.get(i), formal);
            formals.add(formal);
            actuals.add(argument);
        }
        for (var value : captures) {
            var formal = Tensor.input(value.descriptor());
            substitutions.put(value, formal);
            formals.add(formal);
            actuals.add(value);
        }
        var isolated = TensorExpressions.reinfer(List.of(output), substitutions);
        return jacobianAt(FunctionBody.recomputing(formals, isolated), 0, actuals, targets, declaredRank, runtimeShape);
    }

    private static boolean scanShapes(List<Tensor> formals) {
        DynamicDimension batch = null;
        for (var formal : formals) {
            var shape = formal.descriptor().shape();
            if (!shape.isRanked()) return false;
            boolean named = false;
            for (var axis : shape.dimensions()) {
                if (axis instanceof StaticDimension) continue;
                if (named || !(axis instanceof DynamicDimension dynamic) || batch != null && !batch.equals(dynamic)) return false;
                named = true;
                batch = dynamic;
            }
        }
        return true;
    }

    private static Gradients differentiate(Tensor output) {
        return differentiate(output, null, Set.of());
    }

    private static Gradients differentiate(Tensor output, Tensor cotangent, Set<Tensor> independent) {
        if (Autocast.isEnabled()) {
            return Autocast.disabled().call(() -> differentiate(output, cotangent, independent));
        }
        var sources = List.of(output);
        var order = topologicalOrder(sources, independent);
        var seed = cotangent == null ? CreationOps.onesLike(output) : cotangent;
        if (!output.descriptor().shape().isRanked() || order.stream().anyMatch(Autograd::needsRuntimeAdjoints)) {
            StructuredScopes.validate(sources);
            return new Gradients(output, RuntimeAdjointGraph.vjpAtPrimal(output, seed, independent));
        }
        StructuredScopes.validateForAutograd(sources);
        var gradients = new IdentityHashMap<Tensor, Tensor>();
        gradients.put(output, seed);

        var context = new VjpContext();
        for (TensorProducer producer : order.reversed()) {
            List<Tensor> incoming = producer.outputs().stream()
                    .map(value -> independent.contains(value) ? null : gradients.get(value)).toList();
            List<Tensor> contributions = VjpDispatcher.applyJoint(producer.operation(), producer.inputs(),
                    producer.outputs(), incoming, context);
            for (int index = 0; index < producer.inputs().size(); index++) {
                Tensor operand = producer.inputs().get(index);
                Tensor contribution = contributions.get(index);
                if (contribution == null) continue;
                gradients.merge(operand, contribution, BinaryOps::add);
            }
        }

        gradients.replaceAll((_, gradient) -> context.bind(gradient));
        return new Gradients(output, gradients, context.primalBindings());
    }

    private static boolean needsRuntimeAdjoints(TensorProducer producer) {
        if (RuntimeAdjointGraph.runtimeRegion(producer)) return true;
        for (var input : producer.inputs()) if (unrankedFloat(input)) return true;
        boolean runtimeGeometry = RuntimeAdjointGraph.requiresLaneGeometry(producer);
        for (var output : producer.outputs())
            if (RuntimeAdjointGraph.floating(output) && (runtimeGeometry || !output.descriptor().shape().isRanked())) return true;
        return false;
    }

    private static boolean unrankedFloat(Tensor value) {
        return RuntimeAdjointGraph.floating(value) && !value.descriptor().shape().isRanked();
    }

    private static void requireFloatingScalar(Tensor tensor, String role) {
        requireFloating(tensor, role);
        var descriptor = tensor.descriptor();
        if (descriptor.shape().rank() != 0) {
            throw new IllegalArgumentException(
                    "Autograd " + role + " must be a floating scalar: " + descriptor);
        }
    }

    private static void requireFloating(Tensor tensor, String role) {
        if (!tensor.descriptor().dataType().isFloating()) {
            throw new IllegalArgumentException("Autograd " + role + " must be floating: " + tensor.descriptor());
        }
    }

    private static List<TensorProducer> topologicalOrder(List<Tensor> outputs, Set<Tensor> independent) {
        var visited = Collections.newSetFromMap(new IdentityHashMap<TensorProducer, Boolean>());
        var order = new ArrayList<TensorProducer>();
        var pending = new ArrayDeque<Visit>();
        for (var output : outputs.reversed())
            if (!independent.contains(output))
                output.provenance().ifPresent(provenance -> pending.push(new Visit(provenance.producer(), false)));

        while (!pending.isEmpty()) {
            Visit visit = pending.pop();
            TensorProducer producer = visit.producer();
            if (visit.expanded()) {
                order.add(producer);
            } else if (visited.add(producer)) {
                pending.push(new Visit(producer, true));
                List<Tensor> inputs = producer.inputs();
                for (int index = inputs.size() - 1; index >= 0; index--) {
                    var input = inputs.get(index);
                    if (!independent.contains(input))
                        input.provenance().ifPresent(provenance -> pending.push(new Visit(provenance.producer(), false)));
                }
            }
        }
        return order;
    }

    private record Visit(TensorProducer producer, boolean expanded) {
    }
}
