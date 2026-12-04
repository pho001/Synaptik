package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.RuntimeRandomResiduals;
import io.github.pho001.synaptik.tensor.internal.RuntimeRegionBindings;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.IntFunction;
import java.util.function.IntUnaryOperator;
import java.util.function.UnaryOperator;

import static io.github.pho001.synaptik.tensor.autograd.RuntimeLaneRules.*;

/** Composes local pullbacks, keeping the seed axis separate from each value's flat logical lanes. */
final class RuntimeAdjointGraph {
    private final IntFunction<Shape> runtimeShape;
    private final IdentityHashMap<Tensor, Tensor> primal;
    private final Set<Tensor> retained;
    private final Set<Tensor> active = identitySet();
    private final IdentityHashMap<Tensor, Lanes> layouts = new IdentityHashMap<>();
    private final IdentityHashMap<Tensor, Tensor> adjoints = new IdentityHashMap<>();
    private final boolean scalar;
    private final Tensor seeds;
    private final Tensor rows;

    private RuntimeAdjointGraph(IdentityHashMap<Tensor, Tensor> primal, Tensor seeds, boolean scalar, IntFunction<Shape> runtimeShape) {
        this(primal, seeds, scalar, runtimeShape, Set.of());
    }

    private RuntimeAdjointGraph(IdentityHashMap<Tensor, Tensor> primal, Tensor seeds, boolean scalar,
                                 IntFunction<Shape> runtimeShape, Set<Tensor> retained) {
        this.runtimeShape = runtimeShape;
        this.primal = primal;
        this.retained = retained;
        this.scalar = scalar;
        this.seeds = seeds;
        rows = scalar ? null : range(seeds);
    }

    static boolean needsRuntimeAdjoints(Tensor target) {
        return needsRuntimeAdjoints(target, Set.of());
    }

    static boolean needsRuntimeAdjoints(Tensor target, Set<Tensor> independent) {
        var seen = identitySet();
        var pending = new ArrayDeque<Tensor>();
        pending.push(target);
        while (!pending.isEmpty()) {
            var value = pending.pop();
            if (!seen.add(value)) continue;
            boolean differentiable = floating(value);
            if (differentiable && !shape(value).isRanked()) return true;
            if (independent.contains(value)) continue;
            var source = value.provenance().orElse(null);
            if (source == null) continue;
            var producer = source.producer();
            // A runtime region can participate only through its predicate, index, or RNG
            // cursor. Those results are not differentiated, but static AD cannot evaluate
            // the enclosing primal when it encounters the runtime region.
            if (runtimeRegion(producer) || differentiable && (requiresLaneGeometry(producer)
                    || producer.operation() instanceof Operation.ReshapeFromShape && !shape(value).isFullyStatic())) return true;
            producer.inputs().forEach(pending::push);
        }
        return false;
    }

    static boolean runtimeRegion(TensorProducer producer) {
        return producer.operation() instanceof StructuredOperation.RuntimeIf
                || producer.operation() instanceof StructuredOperation.RuntimeLoop;
    }

    static boolean requiresLaneGeometry(TensorProducer producer) {
        return switch (producer.operation()) {
            case StructuredOperation.RuntimeLoop _, StructuredOperation.RuntimeIf _,
                 Operation.CumulativeWithAxis _, Operation.PadFromSizes _, Operation.ShapeTransformFrom _,
                 Operation.TopKFromK _ -> true;
            case Operation.ReduceWithAxes reduce ->
                    reduce.kind() != Operation.ReduceKind.SUM && reduce.kind() != Operation.ReduceKind.MEAN;
            default -> false;
        };
    }

    static List<Tensor> jacobian(Tensor target, List<Tensor> requested, IdentityHashMap<Tensor, Tensor> arguments,
                                 IntUnaryOperator outputRank, IntFunction<Shape> runtimeShape) {
        return jacobian(target, requested, arguments, Map.of(), outputRank, runtimeShape);
    }

    static List<Tensor> jacobian(Tensor target, List<Tensor> requested, IdentityHashMap<Tensor, Tensor> arguments,
                                 Map<Tensor, Tensor> recorded, IntUnaryOperator outputRank, IntFunction<Shape> runtimeShape) {
        var order = order(List.of(target), arguments.keySet());
        var primal = recorded.isEmpty() ? bindPrimal(order, arguments) : evaluateRegion(order, arguments, recorded);
        boolean scalar = shape(target).equals(Shape.scalar());
        var graph = new RuntimeAdjointGraph(primal, scalar ? integer(1) : elements(primal.get(target)),
                scalar, runtimeShape, recorded.keySet());
        graph.active.addAll(requested);
        graph.activate(order, arguments.keySet());
        if (graph.active.contains(target)) {
            var dtype = target.descriptor().dataType();
            var seed = scalar ? Tensor.full(Shape.of(1, 1), ScalarValue.one(dtype))
                    : graph.rows.expandDims(1).equalTo(graph.rows.expandDims(0)).cast(dtype);
            graph.merge(target, seed);
            graph.reverse(order, arguments.keySet());
        }
        var result = new Tensor[requested.size()];
        var targetLayout = graph.lanes(target);
        for (int i = 0; i < result.length; i++) {
            var input = requested.get(i);
            var inputLayout = graph.lanes(input);
            var inputDims = inputLayout.dimensions();
            var dims = graph.scalar ? inputDims : Tensor.concat(0, targetLayout.dimensions(), inputDims);
            var output = resultShape(outputRank.applyAsInt(i), inputLayout.shape(), targetLayout.shape(), runtimeShape);
            var adjoint = graph.adjoints.get(input);
            result[i] = adjoint == null ? full(dims, output, ScalarValue.zero(input.descriptor().dataType()))
                    : reshape(adjoint, dims, output);
        }
        return List.of(result);
    }

    static List<Tensor> vjp(Tensor root, List<Tensor> requested, IdentityHashMap<Tensor, Tensor> arguments,
                            Tensor cotangent, IntFunction<Shape> runtimeShape) {
        var order = order(List.of(root), arguments.keySet());
        var primal = bindPrimal(order, arguments);
        var actual = primal.get(root);
        var graph = new RuntimeAdjointGraph(primal, integer(1), true, runtimeShape);
        graph.active.addAll(requested);
        graph.activate(order, arguments.keySet());
        var lanes = graph.lanes(root);
        graph.merge(root, graph.view(checkedSeed(actual, cotangent, lanes), graph.seeds, lanes.count()));
        graph.reverse(order, arguments.keySet());
        return requested.stream().map(input -> {
            var layout = graph.lanes(input);
            var adjoint = graph.adjoints.get(input);
            return adjoint == null ? full(layout.dimensions(), layout.shape(), ScalarValue.zero(input.descriptor().dataType()))
                    : reshape(adjoint, layout.dimensions(), layout.shape());
        }).toList();
    }

    static IdentityHashMap<Tensor, Tensor> identityArguments(Tensor root, Set<Tensor> independent) {
        var values = new IdentityHashMap<Tensor, Tensor>();
        for (var cut : independent) values.put(cut, cut);
        var seen = identitySet();
        var pending = new ArrayDeque<Tensor>();
        pending.push(root);
        while (!pending.isEmpty()) {
            var value = pending.pop();
            if (!seen.add(value) || values.containsKey(value)) continue;
            var source = value.provenance().orElse(null);
            if (source == null) values.put(value, value);
            else source.producer().inputs().forEach(pending::push);
        }
        return values;
    }

    static Map<Tensor, Tensor> vjpAtPrimal(Tensor root, Tensor seed, Set<Tensor> independent) {
        var arguments = identityArguments(root, independent);
        var order = order(List.of(root), arguments.keySet());
        // The primal already exists. Keep its producer identities, including unseeded loop outputs.
        var primal = new IdentityHashMap<Tensor, Tensor>(arguments);
        for (var value : order) if (!primal.containsKey(value))
            for (var output : producer(value).outputs()) primal.put(output, output);
        var graph = new RuntimeAdjointGraph(primal, integer(1), true, RuntimeAutograd::runtimeShape);
        for (var value : order) if (floating(value)) graph.active.add(value);
        var lanes = graph.lanes(root);
        var checked = checkedSeed(root, seed, lanes);
        graph.merge(root, graph.view(checked, graph.seeds, lanes.count()));
        graph.reverse(order, arguments.keySet(), true);
        graph.adjoints.replaceAll((target, gradient) -> {
            if (target == root) return checked;
            var layout = graph.lanes(target);
            return reshape(gradient, layout.dimensions(), layout.shape());
        });
        return graph.adjoints;
    }

    private static Tensor checkedSeed(Tensor primal, Tensor seed, Lanes target) {
        var expectedShape = target.shape();
        var seedShape = shape(seed);
        if (!primal.descriptor().hasSameElementType(seed.descriptor())
                || expectedShape.isRanked() && seedShape.isRanked() && expectedShape.rank() != seedShape.rank()
                || expectedShape.isFullyStatic() && seedShape.isFullyStatic() && !expectedShape.equals(seedShape))
            throw new IllegalArgumentException("Runtime cotangent must match output: " + seed.descriptor()
                    + " != " + primal.descriptor());
        if (expectedShape.isFullyStatic() && seedShape.isFullyStatic()) return seed;
        var supplied = dimensions(seed);
        var expected = target.dimensions();
        var sameRank = elements(supplied).equalTo(elements(expected));
        var sameAxes = supplied.equalTo(expected).all();
        var invalid = sameRank.logicalAnd(sameAxes).logicalNot().cast(DataType.INT64);
        var guard = Tensor.full(Shape.of(1), ScalarValue.int64(0)).gather(invalid, 0);
        return reshape(seed, expected.add(guard), shape(primal));
    }

    private static IdentityHashMap<Tensor, Tensor> bindPrimal(List<Tensor> order, Map<Tensor, Tensor> arguments) {
        // Rebind a changed point as a distinct invocation. It can select different result
        // shapes and must not share the predecessor's anonymous observed extents.
        for (var entry : arguments.entrySet())
            if (entry.getKey() != entry.getValue()) return evaluateRegion(order, arguments);
        var primal = new IdentityHashMap<Tensor, Tensor>(arguments);
        for (var value : order) {
            if (primal.containsKey(value)) continue;
            var original = producer(value);
            // Reverse replay may need an unseeded sibling's final carry shape.
            for (int slot = 0; slot < original.outputs().size(); slot++)
                primal.putIfAbsent(original.output(slot), original.output(slot));
        }
        return primal;
    }

    /** Reuses the same local VJP for a closed loop/branch body with concrete-at-runtime primals. */
    static Map<Tensor, Tensor> regionVjp(Tensor root, Map<Tensor, Tensor> bindings, Map<Tensor, Tensor> residuals,
                                         Set<Tensor> requested, Tensor incoming, Tensor seeds, boolean scalar,
                                         IntFunction<Shape> runtimeShape) {
        var order = order(List.of(root), bindings.keySet());
        var graph = new RuntimeAdjointGraph(evaluateRegion(order, bindings, residuals), seeds, scalar, runtimeShape, residuals.keySet());
        graph.active.addAll(requested);
        graph.activate(order, bindings.keySet());
        graph.merge(root, incoming);
        graph.reverse(order, bindings.keySet());
        return graph.adjoints;
    }

    static IdentityHashMap<Tensor, Tensor> evaluateRegion(List<Tensor> order, Map<Tensor, Tensor> arguments) {
        return evaluateRegion(order, arguments, Map.of());
    }

    static IdentityHashMap<Tensor, Tensor> evaluateRegion(List<Tensor> order, Map<Tensor, Tensor> arguments,
                                                          Map<Tensor, Tensor> residuals) {
        var values = new IdentityHashMap<Tensor, Tensor>(arguments);
        values.putAll(residuals);
        for (var value : order) {
            if (values.containsKey(value)) continue;
            var source = producer(value);
            requireUnrecordedScan(source, residuals.keySet());
            var inputs = source.inputs().stream().map(values::get).toList();
            var current = new TensorProducer(RuntimeRegionBindings.rebind(source.operation(), inputs), inputs);
            for (int i = 0; i < source.outputs().size(); i++) values.putIfAbsent(source.output(i), current.output(i));
        }
        return values;
    }

    private static void requireUnrecordedScan(TensorProducer source, Set<Tensor> recorded) {
        if (source.operation() instanceof StructuredOperation.Scan && !recorded.isEmpty()
                && source.outputs().stream().anyMatch(recorded::contains) && RuntimeRandomResiduals.isNestedRegion(source))
            throw new IllegalArgumentException("Recorded stochastic Scan requires all its outputs and residual histories");
    }

    private void activate(List<Tensor> order, Set<Tensor> arguments) {
        for (var value : order)
            if (!arguments.contains(value) && floating(value) && producer(value).inputs().stream().anyMatch(active::contains))
                active.add(value);
    }

    private void reverse(List<Tensor> order, Set<Tensor> arguments) {
        reverse(order, arguments, false);
    }

    private void reverse(List<Tensor> order, Set<Tensor> arguments, boolean retain) {
        // A recurrence is shared across its output carries and histories. Wait for every
        // reachable slot's cotangent so we build one reverse recurrence, not one per root.
        var recurrences = new IdentityHashMap<TensorProducer, RecurrenceUse>();
        for (var value : order) {
            if (arguments.contains(value)) continue;
            var node = producer(value);
            int slots = switch (node.operation()) {
                case StructuredOperation.RuntimeLoop loop -> loop.body().outputs().size() - 1;
                case StructuredOperation.Scan ignored -> node.outputs().size();
                default -> -1;
            };
            if (slots >= 0) recurrences.computeIfAbsent(node, key -> new RecurrenceUse(new Tensor[slots])).remaining++;
        }
        for (var value : order.reversed()) {
            if (arguments.contains(value)) continue;
            var adjoint = retain ? adjoints.get(value) : adjoints.remove(value);
            var node = producer(value);
            var use = recurrences.get(node);
            if (use == null) {
                if (adjoint != null && (!retain || node.inputs().stream().anyMatch(active::contains)))
                    pullback(value, adjoint);
            } else {
                int slot = value.provenance().orElseThrow().outputIndex();
                if (slot < use.seeds.length) use.seeds[slot] = adjoint;
                else if (adjoint != null) throw new UnsupportedOperationException("Cannot differentiate a runtime loop's internal tape");
                if (--use.remaining == 0 && Arrays.stream(use.seeds).anyMatch(java.util.Objects::nonNull)) {
                    if (node.operation() instanceof StructuredOperation.Scan) {
                        rankedPullback(node, use.seeds);
                    } else {
                        var invoked = retained.contains(value) ? node : producer(primal.get(value));
                        mergeInputs(node, RuntimeRegionVjp.loop(invoked, node, primal, active,
                                use.seeds, seeds, scalar, runtimeShape));
                    }
                }
            }
        }
    }

    private static final class RecurrenceUse {
        final Tensor[] seeds;
        int remaining;
        RecurrenceUse(Tensor[] seeds) { this.seeds = seeds; }
    }

    private void mergeInputs(TensorProducer source, List<Tensor> contributions) {
        for (int i = 0; i < contributions.size(); i++) if (contributions.get(i) != null)
            merge(source.inputs().get(i), contributions.get(i));
    }

    private void pullback(Tensor value, Tensor adjoint) {
        var node = producer(value);
        var inputs = node.inputs();
        var operation = node.operation();
        var reduction = laneReduction(value);
        if (reduction != null) {
            reduction(value, adjoint, reduction);
            return;
        }
        switch (operation) {
            case StructuredOperation.RuntimeIf branch -> {
                var invoked = retained.contains(value) ? branch
                        : (StructuredOperation.RuntimeIf) producer(primal.get(value)).operation();
                mergeInputs(node, RuntimeRegionVjp.conditional(invoked.whenTrue(), invoked.whenFalse(), true,
                        node, primal, active, value.provenance().orElseThrow().outputIndex(), adjoint, seeds, scalar, runtimeShape));
            }
            case StructuredOperation.If conditional ->
                    mergeInputs(node, RuntimeRegionVjp.conditional(conditional.whenTrue(), conditional.whenFalse(), false,
                            node, primal, active, value.provenance().orElseThrow().outputIndex(), adjoint, seeds, scalar, runtimeShape));
            case StructuredOperation.Dropout fixed -> {
                var mask = asVector(primal.get(node.output(1)), lanes(value).count()).expandDims(0);
                merge(inputs.getFirst(), StructuredVjpRules.fixedDropoutPullback(adjoint, mask, fixed.probability()));
            }
            case StructuredOperation.DropoutWithMode ignored -> {
                var mask = asVector(primal.get(node.output(1)), lanes(value).count()).expandDims(0);
                merge(inputs.getFirst(), RandomOps.dropoutPullback(adjoint, mask, primal.get(inputs.get(1)), primal.get(inputs.get(2))));
            }
            case StructuredOperation.RandomUniform _, StructuredOperation.RandomNormal _, StructuredOperation.RandomDraw _ -> { }
            case LinearOperation.Matmul ignored -> matmul(value, inputs.getFirst(), inputs.get(1), adjoint);
            case NeuralOperation.Softmax norm -> softmax(value, inputs.getFirst(), norm.axis(), false, adjoint);
            case NeuralOperation.LogSoftmax norm -> softmax(value, inputs.getFirst(), norm.axis(), true, adjoint);
            case SpatialOperation _, NeuralOperation _, LinearOperation _, Operation.RuntimeGridSample _ ->
                    rankedPullback(value, node, adjoint);
            case Operation.CumulativeWithAxis prefix -> cumulative(inputs.getFirst(),
                    primal.get(inputs.get(1)).select(0, 0), prefix.product(), prefix.exclusive(), prefix.reverse(), adjoint);
            case ReductionOperation.CumSum prefix -> cumulative(inputs.getFirst(),
                    integer(prefix.axis()), false, prefix.exclusive(), prefix.reverse(), adjoint);
            case ReductionOperation.CumProd prefix -> cumulative(inputs.getFirst(),
                    integer(prefix.axis()), true, prefix.exclusive(), prefix.reverse(), adjoint);
            case Operation.Reshape ignored -> merge(inputs.getFirst(), adjoint);
            case Operation.ReshapeFromShape ignored -> merge(inputs.getFirst(), adjoint);
            case IndexOperation.ReshapeChecked ignored -> merge(inputs.getFirst(), adjoint);
            case Operation.ExpandDims ignored -> merge(inputs.getFirst(), adjoint);
            case Operation.Squeeze ignored -> merge(inputs.getFirst(), adjoint);
            case IndexOperation.Contiguous ignored -> merge(inputs.getFirst(), adjoint);
            case Operation.ShapeTransformFrom op when op.kind() != Operation.ShapeTransform.TILE -> merge(inputs.getFirst(), adjoint);
            case Operation.ShapeTransformFrom ignored -> indexed(value, node, adjoint);
            case Operation.TopKFromK top -> ordered(value, node, adjoint, top.axis());
            case ReductionOperation.TopK top -> ordered(value, node, adjoint, top.axis());
            case ReductionOperation.Sort sorted -> ordered(value, node, adjoint, sorted.axis());
            case Operation.Expand ignored -> indexed(value, node, adjoint);
            case Operation.ExpandFromShape ignored -> indexed(value, node, adjoint);
            case IndexOperation.ExpandChecked ignored -> indexed(value, node, adjoint);
            case IndexOperation.Permute permutation -> {
                var input = inputs.getFirst();
                if (active.contains(input)) {
                    var inverse = IndexVjpRules.inversePermutation(permutation);
                    bijectiveView(input, value, adjoint, tensor -> tensor.permute(inverse));
                }
            }
            case IndexOperation.Crop _ -> rankedPullback(value, node, adjoint);
            case IndexOperation.Select _ -> indexed(value, node, adjoint);
            case IndexOperation.Slice ignored -> indexed(value, node, adjoint);
            case Operation.SliceFromBounds ignored -> indexed(value, node, adjoint);
            case Operation.SliceByDescriptor slice when VjpDispatcher.fullReverse(slice, inputs.getFirst()) -> {
                var input = inputs.getFirst();
                if (active.contains(input)) {
                    var axes = slice.axes().stream().mapToInt(Operation.SliceAxis::axis).toArray();
                    bijectiveView(input, value, adjoint, tensor -> tensor.flip(axes));
                }
            }
            case Operation.SliceByDescriptor ignored -> indexed(value, node, adjoint);
            case IndexOperation.Pad p -> padded(value, node, adjoint,
                    new IndexOperation.BoundaryPad(p.before(), p.after(), IndexOperation.PadMode.CONSTANT), false);
            case IndexOperation.BoundaryPad p when p.mode() == IndexOperation.PadMode.CONSTANT ->
                    padded(value, node, adjoint, p, true);
            case Operation.PadFromSizes p when p.mode() == IndexOperation.PadMode.CONSTANT ->
                    padded(value, node, adjoint, p, true);
            case IndexOperation.BoundaryPad _, Operation.PadFromSizes _ -> indexed(value, node, adjoint);
            case IndexOperation.Gather ignored -> indexed(value, node, adjoint);
            case IndexOperation.GatherElements ignored -> indexed(value, node, adjoint);
            case IndexOperation.GatherNd ignored -> indexed(value, node, adjoint);
            case IndexOperation.ScatterAdd op -> scatterAdd(inputs, adjoint, new IndexOperation.Gather(op.axis()));
            case IndexOperation.ScatterElements op when op.reduction() == ScatterReduction.ADD ->
                    scatterAdd(inputs, adjoint, new IndexOperation.GatherElements(op.axis()));
            case IndexOperation.ScatterNd op when op.reduction() == ScatterReduction.ADD ->
                    scatterAdd(inputs, adjoint, new IndexOperation.GatherNd(op.batchDimensions()));
            case IndexOperation.ScatterElements op when op.reduction() == ScatterReduction.NONE ->
                    scatterReplacement(inputs, adjoint, op, new IndexOperation.GatherElements(op.axis()));
            case IndexOperation.ScatterNd op when op.reduction() == ScatterReduction.NONE ->
                    scatterReplacement(inputs, adjoint, op, new IndexOperation.GatherNd(op.batchDimensions()));
            case IndexOperation.ScatterElements op when op.reduction() == ScatterReduction.MUL ->
                    scatterProduct(inputs, adjoint, op, new IndexOperation.ScatterElements(op.axis(), ScatterReduction.ADD),
                            new IndexOperation.GatherElements(op.axis()));
            case IndexOperation.ScatterNd op when op.reduction() == ScatterReduction.MUL ->
                    scatterProduct(inputs, adjoint, op, new IndexOperation.ScatterNd(op.batchDimensions(), ScatterReduction.ADD),
                            new IndexOperation.GatherNd(op.batchDimensions()));
            case IndexOperation.ScatterElements op when op.reduction() == ScatterReduction.MIN
                    || op.reduction() == ScatterReduction.MAX ->
                    scatterExtrema(value, inputs, adjoint, new IndexOperation.GatherElements(op.axis()));
            case IndexOperation.ScatterNd op when op.reduction() == ScatterReduction.MIN
                    || op.reduction() == ScatterReduction.MAX ->
                    scatterExtrema(value, inputs, adjoint, new IndexOperation.GatherNd(op.batchDimensions()));
            case IndexOperation.Tile ignored -> indexed(value, node, adjoint);
            case IndexOperation.ReverseSequence ignored -> indexed(value, node, adjoint);
            case IndexOperation.Concat ignored -> concatenate(value, node, adjoint);
            case IndexOperation.Stack ignored -> concatenate(value, node, adjoint);
            default -> {
                if (!RuntimeLaneRules.pointwise(operation))
                    throw new IllegalArgumentException("Gradient with runtime rank cannot differentiate " + operation);
                pointwise(value, node, adjoint);
            }
        }
    }

    /** Reuses a ranked kernel's local VJP when another operation needs runtime lanes. */
    private void rankedPullback(Tensor value, TensorProducer node, Tensor adjoint) {
        var incoming = new Tensor[node.outputs().size()];
        incoming[value.provenance().orElseThrow().outputIndex()] = adjoint;
        rankedPullback(node, incoming);
    }

    private void rankedPullback(TensorProducer node, Tensor[] incoming) {
        var operands = node.inputs().stream().map(primal::get).toList();
        var outputs = node.outputs().stream().map(primal::get).toList();
        if (outputs.stream().anyMatch(java.util.Objects::isNull)) {
            requireUnrecordedScan(node, retained);
            // A retained output may omit an unseeded sibling such as the discrete max-pool winner.
            var replay = new TensorProducer(node.operation(), operands);
            var complete = new ArrayList<>(outputs);
            for (int i = 0; i < complete.size(); i++)
                if (complete.get(i) == null) complete.set(i, replay.output(i));
            outputs = complete;
        }
        if (scalar) {
            var cotangents = new Tensor[incoming.length];
            for (int i = 0; i < incoming.length; i++)
                if (incoming[i] != null) cotangents[i] = indices(lanes(node.output(i)), incoming[i]);
            var contributions = rankedContributions(node.operation(), operands, outputs, cotangents);
            for (int i = 0; i < contributions.size(); i++) {
                var input = node.inputs().get(i);
                var contribution = contributions.get(i);
                if (contribution != null && active.contains(input)) merge(input, view(contribution, seeds, lanes(input).count()));
            }
            return;
        }
        // The leading Jacobian seed axis belongs to the derivative, not the primal operation.
        var captures = new ArrayList<Tensor>(incoming.length + operands.size() + outputs.size());
        int[] positions = new int[incoming.length];
        for (int i = 0; i < incoming.length; i++) if (incoming[i] != null) {
            positions[i] = 2 + captures.size();
            captures.add(incoming[i]);
        }
        int firstInput = 2 + captures.size();
        captures.addAll(operands);
        captures.addAll(outputs);
        var index = Tensor.input(DataType.INT64, Shape.scalar());
        var condition = Tensor.input(DataType.BOOL, Shape.scalar());
        var formals = new ArrayList<Tensor>(2 + captures.size());
        formals.add(index);
        formals.add(condition);
        for (var argument : captures) formals.add(Tensor.input(argument.descriptor()));
        var boundInputs = formals.subList(firstInput, firstInput + operands.size());
        var boundOutputs = formals.subList(firstInput + operands.size(), formals.size());
        var cotangents = new Tensor[incoming.length];
        for (int i = 0; i < positions.length; i++) if (positions[i] != 0) {
            var output = boundOutputs.get(i);
            cotangents[i] = reshape(formals.get(positions[i]).gather(index, 0), dimensions(output), shape(output));
        }
        var rows = rankedContributions(node.operation(), boundInputs, boundOutputs, cotangents);
        var results = new ArrayList<Tensor>(1 + rows.size());
        var requested = new ArrayList<Integer>(rows.size());
        results.add(condition);
        for (int i = 0; i < rows.size(); i++) {
            if (rows.get(i) == null || !active.contains(node.inputs().get(i))) continue;
            requested.add(i);
            results.add(rows.get(i));
        }
        if (requested.isEmpty()) return;
        var body = FunctionBody.recomputing(formals, results);
        if (results.stream().skip(1).anyMatch(result -> !shape(result).isRanked())) {
            // A zero-step loop cannot inspect an unranked emission. Its empty
            // Jacobian rows are determined by the actual input extents instead.
            var arguments = new ArrayList<Tensor>(1 + captures.size());
            arguments.add(seeds);
            arguments.addAll(captures);
            var yes = arguments.stream().map(argument -> Tensor.input(argument.descriptor())).toList();
            var no = arguments.stream().map(argument -> Tensor.input(argument.descriptor())).toList();
            var histories = seedLoop(yes.getFirst(), yes.subList(1, yes.size()), body);
            var enabled = new ArrayList<Tensor>(requested.size());
            var empty = new ArrayList<Tensor>(requested.size());
            for (int i = 0; i < requested.size(); i++) {
                int slot = firstInput - 1 + requested.get(i);
                enabled.add(view(histories.get(i), yes.getFirst(), elements(yes.get(slot))));
                var input = no.get(slot);
                var dimensions = Tensor.stack(0, integer(0), elements(input));
                empty.add(full(dimensions, runtimeShape.apply(2), ScalarValue.zero(input.descriptor().dataType())));
            }
            var joined = RuntimeControlOps.conditional(seeds.greaterThan(integer(0)), arguments,
                    FunctionBody.recomputing(yes, enabled), FunctionBody.recomputing(no, empty));
            for (int i = 0; i < requested.size(); i++) merge(node.inputs().get(requested.get(i)), joined.get(i));
            return;
        }
        var histories = seedLoop(seeds, captures, body);
        for (int i = 0; i < requested.size(); i++) {
            var input = node.inputs().get(requested.get(i));
            merge(input, view(histories.get(i), seeds, lanes(input).count()));
        }
    }

    private static List<Tensor> seedLoop(Tensor count, List<Tensor> captures, FunctionBody body) {
        return RuntimeControlOps.loop(count, Tensor.scalar(ScalarValue.bool(true)), List.of(), captures, body, true, false);
    }

    private static List<Tensor> rankedContributions(Operation operation, List<Tensor> inputs,
                                                     List<Tensor> outputs, Tensor[] cotangents) {
        var context = new VjpContext();
        return VjpDispatcher.applyJoint(operation, inputs, outputs, Arrays.asList(cotangents), context).stream()
                .map(value -> value == null ? null : context.bind(value)).toList();
    }

    private void pointwise(Tensor value, TensorProducer node, Tensor adjoint) {
        var out = lanes(value);
        var flat = runtimeShape.apply(1);
        var formals = new ArrayList<Tensor>(node.inputs().size());
        var bindings = new IdentityHashMap<Tensor, Tensor>();
        for (var input : node.inputs()) {
            var formal = Tensor.input(input.descriptor().withShape(flat));
            formals.add(formal);
            var data = broadcast(primal.get(input), out.dimensions(), out.shape());
            bindings.put(formal, reshape(data, out.count().expandDims(0), flat));
        }
        var laneOp = new TensorProducer(node.operation(), formals).output(value.provenance().orElseThrow().outputIndex());
        var seed = full(out.count().expandDims(0), flat, ScalarValue.one(value.descriptor().dataType()));
        var partials = Autograd.vjp(laneOp, seed).asMap();
        for (int i = 0; i < formals.size(); i++) {
            var input = node.inputs().get(i);
            var partial = partials.get(formals.get(i));
            if (partial == null || !active.contains(input)) continue;
            var local = TensorExpressions.substitute(List.of(partial), bindings).getFirst();
            var weighted = adjoint.cast(local.descriptor().dataType()).mul(local.expandDims(0));
            var in = lanes(input);
            if (formals.size() == 1 || in.shape().isRanked() && in.shape().equals(out.shape())) {
                merge(input, weighted);
            } else {
                var expanded = broadcast(indices(in, range(in.count())), out.dimensions(), out.shape());
                merge(input, collect(weighted, asVector(expanded, out.count()), out.count(), in.count()));
            }
        }
    }

    private void reduction(Tensor value, Tensor adjoint, LaneReduction reduction) {
        var input = reduction.operand();
        if (!active.contains(input)) return;
        if (reduction.fixedAxes() != null && reduction.fixedAxes().isEmpty()
                && switch (reduction.kind()) {
                    case SUM, MEAN, MIN, MAX, PROD, LOG_SUM_EXP -> true;
                    default -> false;
                }) {
            merge(input, adjoint);
            return;
        }
        var in = lanes(input);
        var out = lanes(value);
        Tensor groups = null;
        if (!out.shape().equals(Shape.scalar())) {
            var kept = reduction.keepDimensions() ? primal.get(value)
                    : reduction.keep(primal.get(input), primal, runtimeShape);
            var rows = reshape(range(out.count()), dimensions(kept), shape(kept));
            groups = asVector(broadcast(rows, in.dimensions(), in.shape()), in.count());
        }
        Tensor matches = null;
        if (reduction.extrema()) {
            var output = primal.get(value);
            var winners = groups == null ? output : asVector(output, out.count()).gather(groups, 0);
            matches = asVector(primal.get(input), in.count()).equalTo(winners);
            if (reduction.axes() != null) {
                var unchanged = RuntimeShapeOps.extent(in.dimensions(), 0).equalTo(integer(0));
                if (reduction.noopWithEmptyAxes())
                    unchanged = unchanged.logicalOr(RuntimeShapeOps.extent(primal.get(reduction.axes()), 0).equalTo(integer(0)));
                matches = matches.logicalOr(unchanged);
            }
            var countType = ExtendedReductionVjpRules.countType(in.shape(), false);
            var votes = matches.cast(countType);
            var ties = groups == null ? votes.sum()
                    : full(out.count().expandDims(0), runtimeShape.apply(1), ScalarValue.zero(countType))
                            .scatterElements(groups, votes, 0, ScatterReduction.ADD).expandDims(0);
            adjoint = ExtendedReductionVjpRules.shareCotangent(adjoint, ties);
        }
        var expanded = groups == null ? broadcast(adjoint, Tensor.stack(0, seeds, in.count()), runtimeShape.apply(2))
                : adjoint.gather(groups, 1);
        switch (reduction.kind()) {
            case SUM -> { }
            case MEAN -> {
                var work = ExtendedReductionVjpRules.workingType(input);
                expanded = expanded.cast(work).div(reductionWidth(in, out).maximum(ScalarValue.int64(1)).cast(work));
            }
            case PROD -> expanded = expanded.mul(excludingProduct(primal.get(input), in, out, groups).expandDims(0));
            case MIN, MAX -> expanded = Tensor.where(matches.expandDims(0), expanded,
                    Tensor.scalar(ScalarValue.zero(expanded.descriptor().dataType())));
            case L1, L2, LOG_SUM, LOG_SUM_EXP, SUM_SQUARE ->
                    expanded = compositeReduction(value, expanded, reduction, in, out, groups);
        }
        merge(input, expanded);
    }

    private static Tensor reductionWidth(Lanes in, Lanes out) {
        return divide(in.count(), out.count().maximum(ScalarValue.int64(1)));
    }

    private Tensor compositeReduction(Tensor value, Tensor gradient, LaneReduction reduction, Lanes in, Lanes out, Tensor groups) {
        var source = primal.get(reduction.operand());
        var kind = reduction.kind();
        var type = source.descriptor().dataType();
        var work = switch (kind) {
            case L2, LOG_SUM, LOG_SUM_EXP -> ExtendedReductionVjpRules.workingType(source);
            default -> type;
        };
        var input = work == type ? source : source.cast(work);
        var upstream = gradient.cast(work);
        Tensor statistic = null;
        if (kind == Operation.ReduceKind.L2 || kind == Operation.ReduceKind.LOG_SUM || kind == Operation.ReduceKind.LOG_SUM_EXP) {
            if (kind == Operation.ReduceKind.LOG_SUM || input != source) {
                var axes = reduction.axes() == null ? null : primal.get(reduction.axes());
                var law = kind == Operation.ReduceKind.LOG_SUM ? Operation.ReduceKind.SUM : kind;
                statistic = reduction.reduce(input, axes, law, reduction.keepDimensions(), out.shape());
            } else {
                statistic = primal.get(value);
            }
            if (groups != null) statistic = asVector(statistic, out.count()).gather(groups, 0);
        }
        var local = kind == Operation.ReduceKind.LOG_SUM ? null : asVector(input, in.count());
        var derivative = ExtendedReductionVjpRules.compositeCotangent(kind, local, statistic, upstream);
        // A singleton log-sum-exp is exactly the input, even at either infinity.
        return kind == Operation.ReduceKind.LOG_SUM_EXP
                ? Tensor.where(reductionWidth(in, out).equalTo(integer(1)), upstream, derivative) : derivative;
    }

    private Tensor excludingProduct(Tensor input, Lanes source, Lanes target, Tensor groups) {
        var values = asVector(input, source.count());
        if (groups == null) return values.cumProd(0, true, false).mul(values.cumProd(0, true, true));
        // Every reduced group has the same cardinality. A stable order lets the two
        // exclusive scans multiply the other factors without division (including 0 and infinities).
        var order = groups.argsort(0);
        var width = divide(source.count(), target.count().maximum(ScalarValue.int64(1)));
        var packed = view(values.gather(order, 0), target.count(), width);
        var others = packed.cumProd(1, true, false).mul(packed.cumProd(1, true, true));
        var zero = ScalarValue.zero(input.descriptor().dataType());
        return full(source.count().expandDims(0), runtimeShape.apply(1), zero)
                .scatterElements(order, asVector(others, source.count()), 0, ScatterReduction.NONE);
    }

    private void matmul(Tensor value, Tensor a, Tensor b, Tensor adjoint) {
        var actualA = primal.get(a);
        var actualB = primal.get(b);
        var aShape = shape(actualA);
        var bShape = shape(actualB);
        int rank = aShape.isRanked() ? aShape.rank() : -1;
        boolean sharedBatch = rank >= 2 && bShape.isRanked() && bShape.rank() == rank
                && aShape.dimensions().subList(0, rank - 2).equals(bShape.dimensions().subList(0, rank - 2));
        if (scalar && sharedBatch) {
            var output = lanes(value);
            var gradient = reshape(adjoint, output.dimensions(), output.shape());
            if (active.contains(a)) merge(a, view(gradient.matmul(transposeMatrix(actualB)), seeds, lanes(a).count()));
            if (active.contains(b)) merge(b, view(transposeMatrix(actualA).matmul(gradient), seeds, lanes(b).count()));
            return;
        }
        var left = matrix(actualA, false);
        var right = matrix(actualB, true);
        var batch = sharedBatch ? RuntimeShapeOps.shape(actualA, 0, rank - 2)
                : prefix(lanes(value).dimensions(), left.batchRank().maximum(right.batchRank()), runtimeShape);
        var batches = batch.prod();
        // Collapse the broadcast batch prefix, keeping the Jacobian seed axis outside the product.
        var gradient = view(adjoint, seeds, batches, left.rows(), right.columns());
        if (active.contains(a)) {
            var coefficients = view(sharedBatch ? actualB : right.expand(right.value(), batch, batches, runtimeShape),
                    batches, right.rows(), right.columns());
            var updates = gradient.matmul(coefficients.permute(0, 2, 1));
            var count = lanes(a).count();
            merge(a, sharedBatch ? view(updates, seeds, count)
                    : collect(updates, left.indices(batch, batches, runtimeShape), batches.mul(left.rows()).mul(left.columns()), count));
        }
        if (active.contains(b)) {
            var coefficients = view(sharedBatch ? actualA : left.expand(left.value(), batch, batches, runtimeShape),
                    batches, left.rows(), left.columns());
            var updates = coefficients.permute(0, 2, 1).matmul(gradient);
            var count = lanes(b).count();
            merge(b, sharedBatch ? view(updates, seeds, count)
                    : collect(updates, right.indices(batch, batches, runtimeShape), batches.mul(right.rows()).mul(right.columns()), count));
        }
    }

    private static Tensor transposeMatrix(Tensor tensor) {
        var rank = shape(tensor).rank();
        var axes = new int[rank];
        for (int i = 0; i < rank - 2; i++) axes[i] = i;
        axes[rank - 2] = rank - 1;
        axes[rank - 1] = rank - 2;
        return tensor.permute(axes);
    }

    private void softmax(Tensor value, Tensor input, int axis, boolean logarithm, Tensor adjoint) {
        if (!active.contains(input)) return;
        var layout = lanes(input);
        var parts = axisParts(layout.dimensions(), integer(axis));
        var saved = view(primal.get(value), integer(1), parts.before(), parts.width(), parts.after());
        var weights = view(adjoint, seeds, parts.before(), parts.width(), parts.after());
        var update = NeuralVjpRules.softmaxCotangent(saved, weights, 2, logarithm);
        merge(input, view(update, seeds, layout.count()));
    }

    private void cumulative(Tensor input, Tensor rawAxis, boolean product, boolean exclusive, boolean reverse, Tensor adjoint) {
        if (!active.contains(input)) return;
        var layout = lanes(input);
        var parts = axisParts(layout.dimensions(), rawAxis);
        var weights = view(adjoint, seeds, parts.before(), parts.width(), parts.after());
        var update = product
                ? ExtendedReductionVjpRules.cumulativeProduct(
                        view(primal.get(input), integer(1), parts.before(), parts.width(), parts.after()),
                        weights, 2, exclusive, reverse)
                : weights.cumSum(2, exclusive, !reverse);
        merge(input, view(update, seeds, layout.count()));
    }

    private record AxisParts(Tensor before, Tensor width, Tensor after) {}

    private AxisParts axisParts(Tensor dims, Tensor rawAxis) {
        var rank = RuntimeShapeOps.extent(dims, 0);
        var zero = integer(0);
        var one = integer(1);
        var invalid = rawAxis.lessThan(rank.neg()).logicalOr(rawAxis.greaterOrEqual(rank));
        // Invalid negative axes must not wrap a second time in Gather.
        var axis = Tensor.where(invalid, rank, Tensor.where(rawAxis.lessThan(zero), rawAxis.add(rank), rawAxis));
        var width = dims.gather(axis, 0);
        // Keep leading cotangent lanes and the selected numerical axis independent,
        // without requiring a rank larger than four even when the primal rank is 32.
        var before = prefix(dims, axis, runtimeShape).prod();
        var after = RuntimeShapeOps.slice(dims, axis.add(one).expandDims(0), rank.expandDims(0), null, null).prod();
        return new AxisParts(before, width, after);
    }

    private void bijectiveView(Tensor input, Tensor value, Tensor adjoint, UnaryOperator<Tensor> inverse) {
        var output = lanes(value);
        var source = lanes(input);
        if (scalar) {
            var seed = reshape(adjoint, output.dimensions(), output.shape());
            merge(input, view(inverse.apply(seed), seeds, source.count()));
        } else {
            // Do not append a seed axis to a rank-32 primal. Only permute a single
            // lane-address field, then read that permutation from each seed row.
            var addresses = inverse.apply(indices(output, range(output.count())));
            merge(input, adjoint.gather(asVector(addresses, source.count()), 1));
        }
    }

    private void indexed(Tensor value, TensorProducer node, Tensor adjoint) {
        var input = node.inputs().getFirst();
        if (!active.contains(input)) return;
        var in = lanes(input);
        var out = lanes(value);
        var operands = new ArrayList<Tensor>(node.inputs().size());
        operands.add(indices(in, range(in.count())));
        for (int i = 1; i < node.inputs().size(); i++) operands.add(primal.get(node.inputs().get(i)));
        var locations = new TensorProducer(node.operation(), operands).output(0);
        merge(input, collect(adjoint, asVector(locations, out.count()), out.count(), in.count()));
    }

    private void ordered(Tensor value, TensorProducer node, Tensor adjoint, int axis) {
        var input = node.inputs().getFirst();
        if (!active.contains(input)) return;
        var selected = primal.get(node.output(1));
        if (selected == null) {
            // The value can be retained without its discrete sibling. Replay only this pure
            // ordering instruction, not its producers or any stochastic state.
            selected = new TensorProducer(node.operation(), node.inputs().stream().map(primal::get).toList()).output(1);
        }
        var in = lanes(input);
        var out = lanes(value);
        var locations = indices(in, range(in.count())).gatherElements(selected, axis);
        merge(input, collect(adjoint, asVector(locations, out.count()), out.count(), in.count()));
    }

    private void padded(Tensor value, TensorProducer node, Tensor adjoint, Operation pad, boolean fillOperand) {
        var input = node.inputs().getFirst();
        var fill = fillOperand ? node.inputs().get(1) : null;
        var wantsData = active.contains(input);
        var wantsFill = fill != null && active.contains(fill);
        if (!wantsData && !wantsFill) return;
        var in = lanes(input);
        var out = lanes(value);
        var ordinals = wantsData ? range(in.count()) : null;
        var operands = new ArrayList<Tensor>(node.inputs().size() + (fillOperand ? 0 : 1));
        operands.add(wantsData ? indices(in, ordinals)
                : full(in.dimensions(), in.shape(), ScalarValue.int64(0)));
        // A separate address receives padding. Cropped source addresses receive no updates.
        var sentinel = wantsData ? in.count() : integer(1);
        operands.add(sentinel);
        for (int i = 2; i < node.inputs().size(); i++) operands.add(primal.get(node.inputs().get(i)));
        var locations = asVector(new TensorProducer(pad, operands).output(0), out.count());
        if (wantsData) {
            var collected = collect(adjoint, locations, out.count(), in.count().add(ScalarValue.int64(1)));
            merge(input, collected.gather(ordinals, 1));
            if (wantsFill) merge(fill, collected.gather(sentinel.expandDims(0), 1));
        } else {
            var selected = locations.equalTo(sentinel).expandDims(0);
            var zero = Tensor.scalar(ScalarValue.zero(adjoint.descriptor().dataType()));
            merge(fill, Tensor.where(selected, adjoint, zero).sum(1, true));
        }
    }

    private void scatterAdd(List<Tensor> inputs, Tensor adjoint, IndexOperation gather) {
        var base = inputs.getFirst();
        var updates = inputs.get(2);
        merge(base, adjoint);
        if (active.contains(updates)) merge(updates, adjoint.gather(scatterAddresses(inputs, gather), 1));
    }

    private Tensor scatterAddresses(List<Tensor> inputs, IndexOperation gather) {
        var layout = lanes(inputs.getFirst());
        var addresses = indices(layout, range(layout.count()));
        var coordinates = primal.get(inputs.get(1));
        var offsets = gather instanceof IndexOperation.GatherNd nd
                ? IndexVjpRules.gatherScatterNd(addresses, coordinates, nd.batchDimensions())
                : new TensorProducer(gather, List.of(addresses, coordinates)).output(0);
        return asVector(offsets, lanes(inputs.get(2)).count());
    }

    private void scatterReplacement(List<Tensor> inputs, Tensor adjoint, IndexOperation scatter, IndexOperation gather) {
        var base = inputs.getFirst();
        var patch = inputs.get(2);
        var destination = lanes(base);
        var source = lanes(patch);
        // Run the same native replacement checks as the primal, including duplicate whole
        // tuples when the updates have no lanes. The marker retains the original geometry.
        var mask = new TensorProducer(scatter, List.of(
                full(destination.dimensions(), destination.shape(), ScalarValue.bool(false)),
                primal.get(inputs.get(1)), full(source.dimensions(), source.shape(), ScalarValue.bool(true)))).output(0);
        var written = asVector(mask, destination.count());
        var zero = Tensor.scalar(ScalarValue.zero(adjoint.descriptor().dataType()));
        if (active.contains(base)) merge(base, Tensor.where(written.expandDims(0), zero, adjoint));
        if (active.contains(patch)) {
            var locations = scatterAddresses(inputs, gather);
            // Keep validation live even if the consumer only publishes the patch derivative.
            merge(patch, Tensor.where(written.gather(locations, 0).expandDims(0), adjoint.gather(locations, 1), zero));
        }
    }

    private void scatterExtrema(Tensor result, List<Tensor> inputs, Tensor adjoint, IndexOperation gather) {
        var base = inputs.getFirst();
        var updates = inputs.get(2);
        var baseCount = lanes(base).count();
        var updateLayout = lanes(updates);
        var destinations = scatterAddresses(inputs, gather);
        var winners = asVector(primal.get(result), baseCount);
        var baseMatches = asVector(primal.get(base), baseCount).equalTo(winners);
        var updateMatches = asVector(primal.get(updates), updateLayout.count()).equalTo(winners.gather(destinations, 0));
        var countType = ExtendedReductionVjpRules.countType(updateLayout.shape(), true);
        // All Jacobian rows share one tally at each destination, not one scatter per row.
        var tieCount = baseMatches.cast(countType).scatterElements(destinations, updateMatches.cast(countType), 0,
                ScatterReduction.ADD);
        var shared = ExtendedReductionVjpRules.shareCotangent(adjoint, tieCount.expandDims(0));
        var zero = Tensor.scalar(ScalarValue.zero(shared.descriptor().dataType()));
        if (active.contains(base)) merge(base, Tensor.where(baseMatches.expandDims(0), shared, zero));
        if (active.contains(updates))
            merge(updates, Tensor.where(updateMatches.expandDims(0), shared.gather(destinations, 1), zero));
    }

    private void scatterProduct(List<Tensor> inputs, Tensor adjoint, IndexOperation multiply,
                                IndexOperation countAtDestination, IndexOperation gather) {
        var base = inputs.getFirst();
        var patch = inputs.get(2);
        var baseLayout = lanes(base);
        var type = patch.descriptor().dataType();
        var updateValues = primal.get(patch);
        var coordinates = primal.get(inputs.get(1));
        var one = ScalarValue.one(type);
        var unitBase = full(baseLayout.dimensions(), baseLayout.shape(), one);
        if (active.contains(base)) {
            var product = new TensorProducer(multiply, List.of(unitBase, coordinates, updateValues)).output(0);
            merge(base, adjoint.mul(asVector(product, baseLayout.count()).expandDims(0)));
        }
        if (active.contains(patch)) {
            var patchLayout = lanes(patch);
            var isZero = updateValues.equalTo(Tensor.scalar(ScalarValue.zero(type)));
            var safe = Tensor.where(isZero, Tensor.scalar(one), updateValues);
            var countType = ExtendedReductionVjpRules.countType(patchLayout.shape(), false);
            var zeroBase = full(baseLayout.dimensions(), baseLayout.shape(), ScalarValue.zero(countType));
            var count = new TensorProducer(countAtDestination, List.of(zeroBase, coordinates, isZero.cast(countType))).output(0);
            var product = new TensorProducer(multiply, List.of(unitBase, coordinates, safe)).output(0);
            var locations = scatterAddresses(inputs, gather);
            var factors = new IndexVjpRules.ProductFactors(
                    asVector(product, baseLayout.count()).gather(locations, 0), asVector(safe, patchLayout.count()),
                    asVector(count, baseLayout.count()).gather(locations, 0), asVector(isZero, patchLayout.count()));
            var values = asVector(primal.get(base), baseLayout.count()).gather(locations, 0);
            merge(patch, factors.pullback(adjoint.gather(locations, 1), values));
        }
    }

    private void concatenate(Tensor value, TensorProducer node, Tensor adjoint) {
        var inputs = node.inputs();
        int axis = switch ((IndexOperation) node.operation()) {
            case IndexOperation.Concat concat -> concat.axis();
            case IndexOperation.Stack stack -> stack.axis();
            default -> throw new AssertionError(node.operation());
        };
        var shape = lanes(value).shape();
        if (axis == 0 || shape.isRanked() && shape.normalizeAxis(axis) == 0) {
            // Leading-axis concatenation and stacking are contiguous in logical lane order.
            // Each operand already has a disjoint cotangent slice, including empty operands.
            var start = integer(0);
            for (var input : inputs) {
                var width = lanes(input).count();
                if (active.contains(input)) merge(input, adjoint.gather(range(width).add(start), 1));
                start = start.add(width);
            }
            return;
        }
        // Along an inner axis the cotangent is still a collection of disjoint slices,
        // not an additive scatter. Keep the seed and outer prefix in separate axes.
        AxisParts parts;
        if (shape.isRanked()) {
            // ShapeOf intervals are known to be in bounds by rank. Avoid the
            // checked Gather and data-dependent Slice used for a dynamic axis.
            int at = shape.normalizeAxis(axis);
            var output = primal.get(value);
            parts = new AxisParts(RuntimeShapeOps.shape(output, 0, at).prod(),
                    RuntimeShapeOps.extent(output, at), RuntimeShapeOps.shape(output, at + 1, shape.rank()).prod());
        } else {
            parts = axisParts(lanes(value).dimensions(), integer(axis));
        }
        var gradient = view(adjoint, seeds, parts.before(), parts.width(), parts.after());
        var start = integer(0);
        boolean stack = node.operation() instanceof IndexOperation.Stack;
        for (var input : inputs) {
            var in = lanes(input);
            var width = stack ? integer(1) : RuntimeShapeOps.extent(primal.get(input), axis);
            if (active.contains(input))
                merge(input, view(gradient.gather(range(width).add(start), 2), seeds, in.count()));
            start = start.add(width);
        }
    }

    private Tensor collect(Tensor updates, Tensor locations, Tensor sourceCount, Tensor destinationCount) {
        var address = scalar ? locations : rows.expandDims(1).mul(destinationCount).add(locations.expandDims(0));
        var sourceSize = scalar ? sourceCount : seeds.mul(sourceCount);
        var destinationSize = scalar ? destinationCount : seeds.mul(destinationCount);
        var indices = scalar ? address : asVector(address, sourceSize);
        var zero = ScalarValue.zero(updates.descriptor().dataType());
        var flat = full(destinationSize.expandDims(0), runtimeShape.apply(1), zero)
                .scatterNd(indices.expandDims(1), asVector(updates, sourceSize), ScatterReduction.ADD);
        return view(flat, seeds, destinationCount);
    }

    private void merge(Tensor value, Tensor adjoint) {
        if (active.contains(value)) adjoints.merge(value, adjoint.cast(value.descriptor().dataType()), Tensor::add);
    }

    private record Lanes(Shape shape, Tensor dimensions, Tensor count) {}

    private Lanes lanes(Tensor value) {
        return layouts.computeIfAbsent(value, key -> {
            var tensor = primal.get(key);
            var shape = shape(tensor);
            var dims = dimensions(tensor);
            var count = shape.knownElementCount();
            return new Lanes(shape, dims, count.isPresent() ? integer(count.getAsLong()) : dims.prod());
        });
    }

    private Tensor range(Tensor count) { return iota(count.expandDims(0), runtimeShape.apply(1)); }
    private Tensor asVector(Tensor value, Tensor count) { return reshape(value, count.expandDims(0), runtimeShape.apply(1)); }
    private Tensor view(Tensor value, Tensor... dimensions) {
        return reshape(value, Tensor.stack(0, dimensions), runtimeShape.apply(dimensions.length));
    }
    private static Tensor indices(Lanes layout, Tensor addresses) { return reshape(addresses, layout.dimensions(), layout.shape()); }
    static Tensor elements(Tensor value) {
        var count = shape(value).knownElementCount();
        return count.isPresent() ? integer(count.getAsLong()) : dimensions(value).prod();
    }

    static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    private static TensorProducer producer(Tensor value) { return value.provenance().orElseThrow().producer(); }
    static boolean floating(Tensor value) {
        var d = value.descriptor();
        return d.dataType().isFloating() && !d.hasLogicalFormat();
    }
    static Set<Tensor> identitySet() { return Collections.newSetFromMap(new IdentityHashMap<>()); }

    private record Visit(Tensor value, boolean ready) {}

    static List<Tensor> order(List<Tensor> roots, Set<Tensor> arguments) {
        var visited = identitySet();
        var order = new ArrayList<Tensor>();
        var pending = new ArrayDeque<Visit>();
        for (var root : roots.reversed()) pending.push(new Visit(root, false));
        while (!pending.isEmpty()) {
            var visit = pending.pop();
            var value = visit.value();
            if (visit.ready()) order.add(value);
            else if (visited.add(value)) {
                if (arguments.contains(value)) order.add(value);
                else {
                    pending.push(new Visit(value, true));
                    for (var input : producer(value).inputs().reversed()) pending.push(new Visit(input, false));
                }
            }
        }
        return order;
    }
}
