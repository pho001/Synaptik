package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Loop;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.SequenceMap;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.autograd.RuntimeAutograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.function.Function;
import java.util.function.IntFunction;
import java.util.function.IntUnaryOperator;
import java.util.function.Supplier;
import java.util.stream.IntStream;

/** Lowers collection adjoints into fixed host routing and a closed, differentiable tensor region. */
public final class StructuredAdjoints {
    private StructuredAdjoints() {}

    /** A pure row recipe and the lexical operands needed to re-evaluate it at another point. */
    public interface DenseRow {
        /** Lexical operand names in the order required after the explicit row formals. */
        List<String> captures();

        /**
         * Read-only tensor state needed after {@link #captures()} in the argument list.
         * Schedule this single read in the forward scope before the row and reuse its
         * outputs as fixed operands during local replay. Empty for a row without reads.
         * @param outputName supplier of fresh names in the caller's scope
         * @return the read-only step and its ordered output ports
         */
        default Optional<Kernel> readState(Supplier<String> outputName) { return Optional.empty(); }

        /** Rebuilds a closed tensor region from the descriptors of formals, lexical captures and state reads, in that order. */
        FunctionBody bind(List<TensorDescriptor> arguments);
    }

    /**
     * Closes a typed dense row for symbolic differentiation or packed execution. The supplied
     * names reorder the explicit row formals; lexical captures are discovered from its steps.
     * Returns empty for collection steps, implicit RNG use or state updates, unrepresentable
     * dimension pins, or unsupported saved tapes.
     */
    public static Optional<DenseRow> denseRow(Block row, List<String> formalOrder) {
        return DenseRowReplay.close(row, formalOrder);
    }

    /**
     * Closes a typed {@code SequenceMap} row for packed differentiation. Member formals precede
     * unchanged tensor inputs, followed by the explicit cursor when random effects were threaded.
     * The returned recipe retains lexical captures and read-only tensor state.
     *
     * @param map typed map that defines the original input order
     * @param body row body, with the optional cursor already explicit
     * @param explicitCursor whether the last formal and result are the RNG cursor
     * @param type resolves the map operands and lexical captures
     * @return closed row, or empty for a body or operand type not supported by packed differentiation
     */
    public static Optional<DenseRow> sequenceMapRow(SequenceMap map, Block body, boolean explicitCursor,
                                                    Function<String, ValueType> type) {
        if (body.inputs().size() != map.inputs().size() + (explicitCursor ? 1 : 0)
                || body.outputs().stream().anyMatch(port -> !(port.type() instanceof ValueType.Tensor)))
            return Optional.empty();
        var members = new ArrayList<Port>();
        var invariants = new ArrayList<Port>();
        for (int i = 0; i < map.inputs().size(); i++) {
            var port = body.inputs().get(i);
            if (!(port.type() instanceof ValueType.Tensor)) return Optional.empty();
            var input = type.apply(map.inputs().get(i));
            if (input instanceof ValueType.Sequence) members.add(port);
            else if (input instanceof ValueType.Tensor) invariants.add(port);
            else return Optional.empty();
        }
        if (members.isEmpty()) return Optional.empty();
        members.addAll(invariants);
        if (explicitCursor) members.add(body.inputs().getLast());
        return denseRow(body, members.stream().map(Port::name).toList())
                .or(() -> packedSequenceRow(new Block(members, body.steps(), body.outputs()),
                        name -> type.apply(name) instanceof ValueType.Tensor tensor ? tensor : null, List::of));
    }

    /**
     * Binds a closed map row to the packed executor's order: members, shared operands, then
     * the optional RNG cursor. Shared operands are explicit invariants, then lexical captures
     * and read-only state, in the order reported by the recipe.
     */
    public static FunctionBody bindSequenceMapRow(DenseRow row, List<TensorDescriptor> members, List<Tensor> shared,
                                                  int invariantCount, boolean explicitCursor) {
        if (invariantCount < 0 || invariantCount > shared.size())
            throw new IllegalArgumentException("SequenceMap invariant count differs from shared operands");
        int cursor = members.size() + invariantCount;
        var signature = new ArrayList<TensorDescriptor>(members.size() + shared.size() + (explicitCursor ? 1 : 0));
        signature.addAll(members);
        for (int i = 0; i < invariantCount; i++) signature.add(shared.get(i).descriptor());
        if (explicitCursor) signature.add(StructuredInference.state());
        for (int i = invariantCount; i < shared.size(); i++) signature.add(shared.get(i).descriptor());
        var body = row.bind(signature);
        if (!explicitCursor || cursor == signature.size() - 1) return body;
        var formals = new ArrayList<>(body.formals());
        formals.add(formals.remove(cursor));
        return FunctionBody.recomputing(formals, body.outputs());
    }

    /**
     * Closes a pure structured block with dense tensors and sequences or optionals of
     * dense tensors. A tensor keeps its logical format in one field. A sequence uses
     * packed data, offsets, dimensions and shape offsets. An optional appends a
     * scalar presence bit and uses a singleton layout for a present tensor.
     * Input and output groups retain port order. Replay follows the requested result cone,
     * including every carry that affects a selected value or the termination condition.
     * Only lexical fields needed by that cone are bound; an RNG update is never pruned.
     * @param row typed native region
     * @param lexicalType type of a free value, or null when it is not in the enclosing scope
     * @param captureFields ordered names of the packed fields in the caller
     * @return closed recipe, or empty when the operation requires other value formats or effects
     */
    public static Optional<DenseRow> packedSequenceRow(Block row, Function<String, ValueType> lexicalType,
                                                      Function<String, List<String>> captureFields) {
        return PackedRowReplay.close(row, lexicalType, captureFields);
    }

    /**
     * Replaces a pure loop's initially empty, append-only sequence result with a
     * time-major tensor history. Retains the condition and every transitively used
     * carry. Returns empty if the body reads that sequence outside the append, has
     * an implicit random update, or cannot guarantee one static member shape.
     *
     * @param loop typed native loop
     * @param initial definition of the selected carry at the evaluation point
     * @param sequence name of the carried sequence result
     * @param history fresh name of the tensor history result
     * @return projected loop, with the history as its last result, or empty
     */
    public static Optional<Loop> appendedSequenceHistory(Loop loop, Builtin initial, String sequence, String history) {
        return PackedReplaySlice.appendedHistory(loop, initial, sequence, history);
    }

    /** A map's dense value expression and, for indexed projections, its fixed key-routing instruction. */
    public record MapProjection(Port lanes, Optional<ValueOperation> indices, Port output) {
        /** Evaluates the dense expression in the current region. Only the packed lanes receive cotangents. */
        public Tensor evaluate(Function<String, Tensor> bind) {
            var packed = bind.apply(lanes.name());
            if (indices.isEmpty()) return packed;
            var coordinates = bind.apply(indices.orElseThrow().outputs().getFirst().name());
            // Absent keys point at the extra lane, not at any differentiable map entry.
            var zero = Tensor.full(Shape.of(1), ScalarValue.zero(packed.descriptor().dataType()));
            var projected = Tensor.concat(0, packed, zero).gatherNd(coordinates);
            return ValueTypes.shape(output.type()).rank() == 1 ? projected : projected.expandDims(0);
        }
    }

    /** Projects a packed map without differentiating keys. The host index instruction validates the replacement map. */
    public static MapProjection projectMap(Port point, Port lanes, ValueOperation projection, Supplier<String> indexName) {
        var map = mapInput(point, projection);
        var output = projection.outputs().getFirst();
        if (!(output.type() instanceof ValueType.Tensor tensor) || !(lanes.type() instanceof ValueType.Tensor packed)
                || !tensor.descriptor().dataType().isFloating() || !tensor.descriptor().hasSameElementType(packed.descriptor())
                || !packed.descriptor().shape().isRanked() || packed.descriptor().shape().rank() != 1)
            throw new IllegalArgumentException("Map projection needs matching floating output and packed lanes");
        var indices = switch (projection.kind()) {
            case ML_CAST_MAP -> projection.integers().getFirst() < 0 ? Optional.<ValueOperation>empty()
                    : Optional.of(CollectionAdjoints.projectionIndices(point.name(), map, indexName.get(), projection));
            case ML_DICT_VECTORIZER -> Optional.of(CollectionAdjoints.projectionIndices(point.name(), map, indexName.get(), projection));
            default -> throw new AssertionError(projection.kind());
        };
        return new MapProjection(lanes, indices, output);
    }

    /** Replays a fixed projection on a replacement map, retaining its vocabulary, output layout and checks. */
    public static ValueOperation replayMapProjection(Port formal, Port point, ValueOperation projection, String output) {
        var map = mapInput(formal, projection);
        if (!formal.name().equals(projection.inputs().getFirst()) || !map.accepts(point.type()))
            throw new IllegalArgumentException("Replacement does not match the map projection's formal input");
        return new ValueOperation(projection.kind(), List.of(point.name()),
                List.of(new Port(output, projection.outputs().getFirst().type())), projection.integers(), projection.text());
    }

    private static ValueType.Associative mapInput(Port point, ValueOperation projection) {
        if (!(point.type() instanceof ValueType.Associative map) || projection.inputs().size() != 1 || projection.outputs().size() != 1
                || switch (projection.kind()) {
                    case ML_DICT_VECTORIZER, ML_CAST_MAP -> false;
                    default -> true;
                }) throw new IllegalArgumentException("Expected a typed map projection");
        return map;
    }

    /** One map operand; an empty projection list exposes its packed member lanes. */
    public record MapPoint(Port point, List<ValueOperation> projections) {
        public MapPoint {
            if (!(point.type() instanceof ValueType.Associative))
                throw new IllegalArgumentException("Expected an associative evaluation point: " + point.name());
            projections = List.copyOf(projections);
        }
    }

    /**
     * Builds a closed Jacobian region over runtime maps and ordinary tensors. The objective receives
     * each map's fitted projections in declaration order, or a single packed member vector
     * when no projections are supplied, and the ordinary tensor formals. Targets index map
     * points followed by tensor formals. Each map result retains the replacement keys, with
     * the objective's actual axes prefixed to each entry. Keys and fitted routing are discrete.
     */
    public static Block mapJacobianAt(List<MapPoint> maps, List<Port> tensors, List<Integer> targets, List<String> results,
                                      BiFunction<List<List<Tensor>>, List<Tensor>, Tensor> objective, Supplier<String> temporary) {
        if (maps.isEmpty() || targets.isEmpty() || targets.size() != results.size())
            throw new IllegalArgumentException("Map Jacobian needs map inputs and named targets");
        var points = new ArrayList<Port>(maps.size() + tensors.size());
        var steps = new ArrayList<Step>();
        var formals = new ArrayList<Port>();
        var groups = new ArrayList<List<MapProjection>>(maps.size());
        var packedSlots = new int[maps.size()];
        for (int i = 0; i < maps.size(); i++) {
            var argument = maps.get(i);
            var point = argument.point();
            points.add(point);
            var pack = CollectionAdjoints.packMap(point.name(), (ValueType.Associative) point.type(), temporary.get());
            steps.add(pack);
            var lanes = pack.outputs().getFirst();
            packedSlots[i] = formals.size();
            formals.add(lanes);
            var group = new ArrayList<MapProjection>(argument.projections().size());
            for (var projection : argument.projections()) {
                var routed = projectMap(point, lanes, projection, temporary);
                group.add(routed);
                routed.indices().ifPresent(indices -> {
                    steps.add(indices);
                    formals.add(indices.outputs().getFirst());
                });
            }
            groups.add(group);
        }
        int tensorStart = formals.size();
        points.addAll(tensors);
        formals.addAll(tensors);
        var slots = new HashMap<String, Integer>(tensorStart);
        for (int i = 0; i < tensorStart; i++) slots.put(formals.get(i).name(), i);
        var requested = new ArrayList<Integer>(targets.size());
        var denseResults = new ArrayList<String>(results.size());
        for (int i = 0; i < targets.size(); i++) {
            int at = targets.get(i);
            if (at < 0 || at >= points.size()) throw new IllegalArgumentException("Map Jacobian target outside the input ports: " + at);
            boolean map = at < maps.size();
            requested.add(map ? packedSlots[at] : tensorStart + at - maps.size());
            denseResults.add(map ? temporary.get() : results.get(i));
        }
        var kernel = StructuredOps.kernel(formals, denseResults, operands -> {
            Function<String, Tensor> bind = name -> operands.get(slots.get(name));
            var projected = IntStream.range(0, groups.size()).mapToObj(i -> {
                var group = groups.get(i);
                return group.isEmpty() ? List.of(operands.get(packedSlots[i]))
                        : group.stream().map(route -> route.evaluate(bind)).toList();
            }).toList();
            var target = objective.apply(projected, operands.subList(tensorStart, operands.size()));
            return Autograd.jacobianAt(FunctionBody.recomputing(operands, List.of(target)), 0, operands, requested);
        });
        steps.add(kernel);
        var outputs = new ArrayList<Port>(results.size());
        for (int i = 0; i < targets.size(); i++) {
            int at = targets.get(i);
            var dense = kernel.outputs().get(i);
            if (at >= maps.size()) {
                outputs.add(dense);
            } else {
                var point = points.get(at);
                var restore = CollectionAdjoints.unpackMap(point.name(), (ValueType.Associative) point.type(),
                        dense.name(), (ValueType.Tensor) dense.type(), results.get(i));
                steps.add(restore);
                outputs.add(restore.outputs().getFirst());
            }
        }
        return StructuredOps.region(points, List.of(), steps, outputs);
    }

    /**
     * Projects one row of scores through fitted map column routing. A nonnegative sparse
     * width treats columns as destinations; otherwise they are source columns in projection
     * order. The row position may be a scalar or one-element vector. Its rank and the
     * rank of the score tensor may be runtime values. Coordinates receive no cotangents.
     */
    public static Tensor projectZipMap(Tensor scores, Tensor position, Tensor columns, long sparseWidth,
                                       boolean appendZero, boolean leadingAxis) {
        var descriptor = scores.descriptor();
        var shape = descriptor.shape();
        if (shape.isRanked() && (shape.rank() < 1 || shape.rank() > 2)
                || descriptor.hasLogicalFormat() || !descriptor.dataType().isFloating())
            throw new IllegalArgumentException("ZipMap projection requires a floating score vector or matrix");
        var rows = zipMapRows(scores, shape);
        var index = PackedSequenceOps.position(position, RuntimeShapeOps.extent(rows, 0), false);
        var row = rows.gather(index, 0);
        if (sparseWidth >= 0) {
            // Scatter positions, not floats: missing destinations read the appended zero;
            // selected lanes keep their bits and receive the pullback through Gather.
            var count = RuntimeShapeOps.extent(row, 0);
            var sentinel = Tensor.full(Shape.of(sparseWidth), ScalarValue.int64(0)).add(count);
            columns = sentinel.scatterElements(columns, RuntimeShapeOps.iota(count), 0);
        }
        if (appendZero || sparseWidth >= 0)
            row = Tensor.concat(0, row, Tensor.full(Shape.of(1), ScalarValue.zero(descriptor.dataType())));
        var result = row.gather(columns, 0);
        return leadingAxis ? result.expandDims(0) : result;
    }

    /** Applies a typed route from {@link CollectionAdjoints#zipMapColumns}, with the planned coordinates as a tensor. */
    public static Tensor projectZipMap(Tensor scores, Tensor position, Tensor columns,
                                       CollectionAdjoints.MapColumns route, boolean leadingAxis) {
        return switch (route) {
            case CollectionAdjoints.GatherColumns gather -> projectZipMap(scores, position, columns, -1, gather.appendZero(), leadingAxis);
            case CollectionAdjoints.ScatterColumns scatter -> projectZipMap(scores, position, columns, scatter.width(), false, leadingAxis);
        };
    }

    private static Tensor zipMapRows(Tensor scores, Shape shape) {
        if (shape.isRanked()) return shape.rank() == 1 ? scores.expandDims(0) : scores;
        var extents = RuntimeShapeOps.shape(scores);
        var rank = RuntimeAutograd.elements(extents);
        var one = Tensor.scalar(ScalarValue.int64(1));
        var first = Tensor.scalar(ScalarValue.int64(0));
        var invalid = rank.lessThan(one).logicalOr(rank.greaterThan(Tensor.scalar(ScalarValue.int64(2))));
        var rows = Tensor.where(rank.equalTo(one), one, extents.gather(first, 0));
        var columns = extents.gather(rank.sub(one), 0);
        return RuntimeShapeOps.reshape(scores, Tensor.stack(0, rows.add(PackedSequenceOps.checkedZero(invalid)), columns), true);
    }

    /**
     * Builds the Jacobian of selecting one runtime sequence member. The result has one member
     * per element at the supplied point. Its axes are the selected tensor's axes followed by
     * the operand member's axes. Only the selected member receives identity lanes.
     * @param point typed floating sequence at the evaluation point
     * @param position signed scalar or one-element position at that point
     * @param result name of the returned sequence
     * @param temporary supplies distinct, otherwise unused names for intermediate ports
     * @return ordered instructions, with the final instruction publishing the Jacobian
     */
    public static List<Step> sequenceAtJacobian(Port point, Port position, String result, Supplier<String> temporary) {
        if (!(position.type() instanceof ValueType.Tensor index) || index.descriptor().hasLogicalFormat()
                || (index.descriptor().dataType() != DataType.INT32 && index.descriptor().dataType() != DataType.INT64))
            throw new IllegalArgumentException("SequenceAt adjoint requires signed integer coordinates");
        return sequenceJacobian(point, (sequence, name) -> StructuredOps.sequenceAt(name, sequence, position), result, temporary);
    }

    /**
     * Builds the Jacobian of concatenating or stacking all members at the supplied point.
     * The sequence follows the operand member order; each tensor has the actual joined axes
     * followed by that member's axes. The ordinary concatenate checks apply to the joined axes.
     * @param point typed floating sequence at the evaluation point
     * @param axis existing axis for concatenation, or new axis for stacking
     * @param stack whether to insert the axis rather than joining an existing axis
     * @param result name of the returned sequence
     * @param temporary supplies distinct, otherwise unused port names
     * @return ordered instructions, with the final instruction publishing the Jacobian
     */
    public static List<Step> sequenceConcatenateJacobian(Port point, int axis, boolean stack, String result, Supplier<String> temporary) {
        return sequenceJacobian(point, (sequence, name) -> StructuredOps.concatenate(name, sequence, axis, stack), result, temporary);
    }

    private static List<Step> sequenceJacobian(Port point, BiFunction<Port, String, Step> project,
                                               String result, Supplier<String> temporary) {
        if (!(point.type() instanceof ValueType.Sequence sequence) || !CollectionAdjoints.hasFloatingMembers(sequence))
            throw new IllegalArgumentException("Sequence adjoint requires a floating tensor sequence");
        var element = ((ValueType.Tensor) sequence.element()).descriptor();
        var zero = StructuredOps.kernel(List.of(), List.of(temporary.get()), _ -> List.of(Tensor.scalar(ScalarValue.int64(0))));
        var addresses = CollectionAdjoints.sequenceAddresses(point.name(), sequence, zero.outputs().getFirst(), temporary.get());
        var selected = project.apply(addresses.outputs().getFirst(), temporary.get());
        var layout = CollectionAdjoints.sequenceLayout(point.name(), sequence,
                List.of(temporary.get(), temporary.get(), temporary.get()));
        var kernel = StructuredOps.kernel(List.of(selected.outputs().getFirst(), layout.outputs().getFirst()),
                List.of(temporary.get()), operands -> {
                    var rows = operands.getFirst();
                    var offsets = operands.getLast();
                    var width = offsets.gather(RuntimeShapeOps.extent(offsets, 0).sub(ScalarValue.int64(1)), 0);
                    var flat = RuntimeShapeOps.reshape(rows, RuntimeAutograd.elements(rows).expandDims(0), true);
                    var jacobian = flat.expandDims(1).equalTo(RuntimeShapeOps.iota(width).expandDims(0)).cast(element.dataType());
                    var shape = Tensor.concat(0, RuntimeShapeOps.shape(rows), width.expandDims(0));
                    Shape descriptor = Shape.unranked();
                    var joined = rows.descriptor().shape();
                    if (joined.isRanked()) {
                        var axes = new Dimension[joined.rank() + 1];
                        for (int i = 0; i < joined.rank(); i++) axes[i] = joined.dimension(i);
                        axes[joined.rank()] = DimensionExpressions.unknown(0, Optional.empty());
                        descriptor = Shape.ofDimensions(axes);
                    }
                    return List.of(RuntimeShapeOps.reshape(jacobian, shape, true, descriptor));
                });
        var dense = kernel.outputs().getFirst();
        return List.of(zero, addresses, selected, layout, kernel,
                CollectionAdjoints.unpackSequence(point.name(), sequence, dense.name(), (ValueType.Tensor) dense.type(), result));
    }

    /**
     * Builds a Jacobian fragment from the closed result cone of a typed objective at compatible
     * lexical operands. Tensor, tensor-sequence, and supported map formals may be targeted;
     * optionals and read-only tensor state are fixed. An RNG cursor must be an explicit tensor operand.
     * The fragment's inputs list the distinct operand names, but its targets index the
     * objective's formal slots, which stay independent even when their operands alias.
     *
     * @param objective typed block with one ordinary floating tensor result
     * @param point one actual port per formal, in formal order
     * @param targets differentiable formal slots
     * @param results one fresh output name per target
     * @param temporary supplies fresh names in the caller's lexical scope
     * @return the fragment, or empty if the result cone cannot be closed and replayed
     */
    public static Optional<Block> jacobianAt(Block objective, List<Port> point, List<Integer> targets,
                                             List<String> results, Supplier<String> temporary) {
        return jacobianAt(objective, point, targets, results, objective.inputs().size(), PackedReplaySlice.Replay.NONE, temporary);
    }

    private static Optional<Block> jacobianAt(Block objective, List<Port> point, List<Integer> targets,
                                              List<String> results, int userInputs, PackedReplaySlice.Replay replay,
                                              Supplier<String> temporary) {
        if (!floatingResult(objective)) return Optional.empty();
        if (point.size() != objective.inputs().size())
            throw new IllegalArgumentException("Jacobian needs one evaluation port per formal");
        var differentiated = targetSlots(userInputs, targets);
        var actuals = LinkedHashMap.<String, Port>newLinkedHashMap(point.size());
        for (int i = 0; i < point.size(); i++) {
            var formal = objective.inputs().get(i);
            var actual = point.get(i);
            if (differentiated.get(i) && !supportedPoint(formal.type())) return Optional.empty();
            if (!formal.type().accepts(actual.type()))
                throw new IllegalArgumentException("Jacobian evaluation port type differs for " + formal.name());
            var previous = actuals.putIfAbsent(actual.name(), actual);
            if (previous != null && !previous.type().equals(actual.type()))
                throw new IllegalArgumentException("Jacobian operand aliases have different types: " + actual.name());
        }
        var names = new HashSet<>(actuals.keySet());
        for (var name : results)
            if (!names.add(name)) throw new IllegalArgumentException("Duplicate Jacobian result name: " + name);
        Supplier<String> fresh = () -> {
            var name = temporary.get();
            if (!names.add(name)) throw new IllegalArgumentException("Duplicate Jacobian temporary name: " + name);
            return name;
        };
        var program = PackedReplaySlice.gradient(objective, userInputs, replay, fresh).orElse(null);
        if (program == null || replay != PackedReplaySlice.Replay.NONE
                && program.steps().stream().anyMatch(StructuredAdjoints::containsDraw))
            return Optional.empty();
        // Only same-point callers append fixed tape inputs, so no rebinding is lost.
        if (program.inputs().size() != point.size()) {
            point = program.inputs();
            return objectiveJacobian(program, point, point, targets, differentiated, results, List.of(), fresh);
        }
        return objectiveJacobian(program, List.copyOf(actuals.values()), point, targets, differentiated, results, List.of(), fresh);
    }

    /**
     * Plans private stochastic observations for a structured loop. Fixed-shape samples,
     * masks and branch selections use stacked histories, including in conditional arms
     * and fixed-length unbatched recurrences. Samples and masks with varying extents and nested loop
     * histories of varying length use sequences of exact rows. Use {@link LoopMasks#forward()} and its
     * {@link LoopMasks#initializers(Loop) initializers} to construct a
     * {@link #jacobianFromLoopMasks}, then publish only the needed histories.
     * An unsupported loop has no new observations.
     *
     * @param loop forward loop to observe
     * @param temporary supplies fresh names in the enclosing scope
     * @return the candidate observations, with stable names for repeated derivative requests
     */
    public static LoopMasks recordLoopMasks(Loop loop, Supplier<String> temporary) {
        return recordLoopMasks(loop, _ -> null, temporary);
    }

    /**
     * Plans loop observations using types already visible at the loop site, including lexical captures.
     * @param loop forward loop to observe
     * @param enclosingType resolves enclosing value names, or returns {@code null} if unknown
     * @param temporary supplies fresh names in the enclosing scope
     * @return the candidate observations
     */
    public static LoopMasks recordLoopMasks(Loop loop, Function<String, ValueType> enclosingType, Supplier<String> temporary) {
        return new LoopMasks(RecordedLoopMasks.recordLoop(loop, enclosingType, temporary));
    }

    /** Candidate observations of a typed loop; only retained histories need be published by the forward. */
    public static final class LoopMasks {
        private final RecordedLoopMasks.Plan plan;
        private final Loop observed;

        private LoopMasks(RecordedLoopMasks.Plan plan) {
            this.plan = plan;
            this.observed = plan.select(_ -> true);
        }

        /**
         * Returns the original loop plus all eligible histories, for planning a derivative.
         * @return the loop with all candidate histories
         */
        public Loop forward() {
            return observed;
        }

        /**
         * Returns the empty sequence declarations required immediately before a selected loop.
         * @param loop the candidate from {@link #forward()} or {@link #retaining(Set)}
         * @return the declarations, empty when all selected histories are stacked
         */
        public List<Step> initializers(Loop loop) {
            return plan.initializers(loop);
        }

        /**
         * Keeps the original outputs and only the named private histories, without changing the draws.
         * @param names requested history names from {@link #forward()}
         * @return the loop to publish at the forward site
         */
        public Loop retaining(Set<String> names) {
            return plan.retain(observed, names);
        }
    }

    /**
     * Plans private streams for samples, dropout masks and branch selections, including
     * within nested conditional arms. Batched scans stack fixed-shape observations;
     * unbatched scans can keep varying extents as a sequence in traversal order.
     * @param scan forward scan to observe
     * @param temporary supplies fresh names in the enclosing scope
     * @return the candidate observations, with stable names for repeated derivative requests
     */
    public static ScanMasks recordScanMasks(Scan scan, Supplier<String> temporary) {
        return recordScanMasks(scan, _ -> null, temporary);
    }

    /**
     * Plans scan observations using types already visible at the scan site, including lexical captures.
     * @param scan forward scan to observe
     * @param enclosingType resolves enclosing value names, or returns {@code null} if unknown
     * @param temporary supplies fresh names in the enclosing scope
     * @return the candidate observations
     */
    public static ScanMasks recordScanMasks(Scan scan, Function<String, ValueType> enclosingType, Supplier<String> temporary) {
        return new ScanMasks(scan, RecordedScanMasks.record(scan, enclosingType, temporary));
    }

    /** Candidate observations of a scan, in traversal order within each row. */
    public static final class ScanMasks {
        private final Scan original;
        private final Scan observed;

        private ScanMasks(Scan original, Scan observed) {
            this.original = original;
            this.observed = observed;
        }

        /** @return the original scan plus all candidate observation histories */
        public Scan forward() {
            return observed;
        }

        /**
         * Preserves all original results and publishes only the requested observation streams.
         * @param names requested history names from {@link #forward()}
         * @return the scan to publish at the forward site
         */
        public Scan retaining(Set<String> names) {
            return RecordedScanMasks.retain(original, observed, names);
        }
    }

    /**
     * Builds a same-point Jacobian using dropout masks, branch selections or samples already
     * published by the executed loops or scans. The fragment reads their histories in the
     * enclosing scope, stacked or as sequences for observations with varying extents.
     * It never reads or advances the private stream. Unsupported effects or unavailable
     * observations produce an empty result.
     */
    public static Optional<Block> jacobianFromLoopMasks(Block objective, List<Integer> targets,
                                                        List<String> results, Supplier<String> temporary) {
        var frozen = RecordedLoopMasks.freeze(objective, temporary);
        return frozen == null ? Optional.empty() : jacobianAt(frozen.block(), frozen.block().inputs(), targets, results,
                objective.inputs().size(), frozen.replay(), temporary);
    }

    /**
     * Builds a same-point Jacobian from a typed graph with an explicit RNG cursor. Tensors,
     * tensor sequences and supported floating map values can be differentiated. The objective
     * publishes the target followed by the tensor producer results corresponding to {@code recorded},
     * captured from this invocation. Returns empty if the graph cannot use the observations without
     * drawing again. The observations, optional inputs, read-only state and supported host dependencies are fixed.
     */
    public static Optional<Block> recordedJacobian(Block objective, List<Port> recorded, List<Integer> targets,
                                                   List<String> results, Supplier<String> temporary) {
        if (recorded.isEmpty() || objective.outputs().size() != recorded.size() + 1
                || !(objective.outputs().getFirst().type() instanceof ValueType.Tensor target)
                || target.descriptor().hasLogicalFormat() || !target.descriptor().dataType().isFloating()
                || targets.isEmpty() || targets.size() != results.size()
                || targets.stream().anyMatch(slot -> slot < 0 || slot >= objective.inputs().size()
                        || !supportedPoint(objective.inputs().get(slot).type()))
                || recorded.stream().anyMatch(port -> !(port.type() instanceof ValueType.Tensor))
                || objective.outputs().stream().anyMatch(port -> !(port.type() instanceof ValueType.Tensor)))
            return Optional.empty();
        var inputs = new LinkedHashMap<String, Port>();
        for (var input : objective.inputs()) inputs.put(input.name(), input);
        for (var input : recorded) inputs.putIfAbsent(input.name(), input);
        return PackedReplaySlice.gradient(objective, temporary).flatMap(program ->
                objectiveJacobian(program, List.copyOf(inputs.values()), objective.inputs(), targets,
                        targetSlots(objective.inputs().size(), targets), results, recorded, temporary));
    }

    private static BitSet targetSlots(int count, List<Integer> targets) {
        var differentiated = new BitSet(count);
        for (int target : targets) {
            if (target < 0 || target >= count)
                throw new IllegalArgumentException("Jacobian target outside the input ports: " + target);
            differentiated.set(target);
        }
        return differentiated;
    }

    private static Optional<Block> objectiveJacobian(Block program, List<Port> inputs, List<Port> point,
            List<Integer> targets, BitSet differentiated, List<String> results, List<Port> recorded, Supplier<String> fresh) {
        boolean samePoint = !recorded.isEmpty();
        var steps = new ArrayList<Step>();
        while (true) {
            if (!samePoint) {
                var direct = directSequenceProjection(program, point, targets, results, fresh);
                if (direct != null) {
                    if (steps.isEmpty()) return Optional.of(new Block(inputs, direct, direct.getLast().outputs()));
                    steps.addAll(direct);
                    return Optional.of(new Block(inputs, steps, direct.getLast().outputs()));
                }
            }
            if (program.inputs().stream().allMatch(port -> supportedPoint(port.type()))
                    && program.steps().stream().noneMatch(ValueOperation.class::isInstance)) break;
            var fixed = StructuredValueReplay.prepare(program, point, targets, differentiated, StructuredAdjoints::supportedPoint, fresh);
            var required = targetSlots(fixed.point().size(), fixed.targets());
            var projected = PackedReplaySlice.gradient(fixed.block(), required, fresh).orElse(null);
            if (projected == null) return Optional.empty();
            if (fixed.steps().isEmpty() && projected.inputs().size() == program.inputs().size()) break;
            program = projected;
            steps.addAll(fixed.steps());
            if (program.inputs().size() == fixed.point().size()) {
                point = fixed.point();
                targets = fixed.targets();
            } else {
                var actuals = new ArrayList<Port>(program.inputs().size());
                var ordinals = new int[fixed.point().size()];
                for (int i = 0; i < fixed.point().size() && actuals.size() < program.inputs().size(); i++) {
                    if (!fixed.block().inputs().get(i).name().equals(program.inputs().get(actuals.size()).name())) continue;
                    ordinals[i] = actuals.size();
                    actuals.add(fixed.point().get(i));
                }
                point = actuals;
                targets = fixed.targets().stream().map(index -> ordinals[index]).toList();
            }
            differentiated = targetSlots(point.size(), targets);
        }
        if (PackedReplaySlice.hasEditedSelection(program)) {
            var selection = EditedSequenceObjective.prepare(program, point, fresh).orElse(null);
            if (selection == null) return Optional.empty();
            program = PackedReplaySlice.gradient(selection.block(), fresh).orElse(null);
            if (program == null) return Optional.empty();
            point = selection.point();
            steps.addAll(selection.prelude());
        }
        var maps = projectMapInputs(program);
        if (maps != null) {
            program = PackedReplaySlice.gradient(maps.body(), fresh).orElse(null);
            if (program == null) return Optional.empty();
        }
        var row = jacobianRow(program);
        if (row == null) return Optional.empty();
        var formals = new ArrayList<Port>();
        var offsets = new int[point.size()];
        for (int i = 0; i < offsets.length; i++) {
            var actual = point.get(i);
            offsets[i] = actual.type() instanceof ValueType.Associative && !differentiated.get(i)
                    ? -1 : addPointFields(actual, formals, steps, fresh);
        }
        int stateStart = formals.size();
        row.readState(fresh).ifPresent(read -> {
            steps.add(read);
            formals.addAll(read.outputs());
        });
        var mapOperands = maps == null ? null : bindMapPorts(maps, point, offsets, formals, steps, stateStart, fresh);
        if (samePoint && steps.stream().anyMatch(StructuredAdjoints::containsDraw)) return Optional.empty();
        int primalCount = formals.size();
        formals.addAll(recorded);
        int adjoint = steps.size();
        var outputs = sequenceJacobians(point, formals, offsets, steps, targets, results, (args, slots) -> {
            var primal = samePoint ? args.subList(0, primalCount) : args;
            var rowArgs = mapOperands == null ? primal : mapOperands.apply(primal);
            var body = bindRow(row, rowArgs);
            Map<Tensor, Tensor> saved = null;
            if (samePoint || mapOperands != null) {
                // Inline all publications together, so observations name the very
                // producer results referenced by the target, including after map projection.
                var values = TensorExpressions.inline(body, rowArgs);
                if (samePoint) {
                    saved = new IdentityHashMap<>(recorded.size());
                    for (int i = 0; i < recorded.size(); i++) {
                        var producerResult = values.get(i + 1);
                        if (producerResult.provenance().isPresent()) saved.put(producerResult, args.get(primalCount + i));
                    }
                }
                body = FunctionBody.recomputing(args, values);
            }
            return evaluateJacobian(body, args, slots, saved, _ -> -1, StructuredAdjoints::runtimeShape);
        }, fresh);
        if (samePoint && containsDraw(steps.get(adjoint))) return Optional.empty();
        // State links resolve only in the enclosing graph. Repeated actuals keep separate kernel slots.
        return Optional.of(new Block(inputs, steps, outputs));
    }

    private static List<Step> directSequenceProjection(Block block, List<Port> point, List<Integer> targets,
                                                        List<String> results, Supplier<String> temporary) {
        if (targets.size() != 1 || results.size() != 1 || block.steps().size() != 1
                || !(block.steps().getFirst() instanceof Builtin projection) || projection.inputs().isEmpty()) return null;
        int slot = targets.getFirst();
        var sequence = point.get(slot);
        if (!projection.inputs().getFirst().equals(block.inputs().get(slot).name())
                || !(sequence.type() instanceof ValueType.Sequence type) || !CollectionAdjoints.hasFloatingMembers(type)) return null;
        if (projection.kind() == Kind.CONCAT_FROM_SEQUENCE)
            return sequenceConcatenateJacobian(sequence, projection.axis(), projection.flag(), results.getFirst(), temporary);
        if (projection.kind() == Kind.SEQUENCE_AT) {
            var position = projection.inputs().get(1);
            for (int i = 0; i < block.inputs().size(); i++) if (position.equals(block.inputs().get(i).name()))
                return sequenceAtJacobian(sequence, point.get(i), results.getFirst(), temporary);
        }
        return null;
    }

    private static DenseRow jacobianRow(Block block) {
        var row = DenseRowReplay.close(block, block.inputs().stream().map(Port::name).toList())
                .or(() -> PackedRowReplay.close(block, name -> null, List::of)).orElse(null);
        return row != null && row.captures().isEmpty() ? row : null;
    }

    static boolean containsDraw(Step step) {
        var pending = new ArrayDeque<Step>();
        var seen = new IdentityHashMap<Step, Boolean>();
        pending.push(step);
        while (!pending.isEmpty()) {
            var next = pending.pop();
            if (seen.put(next, true) != null) continue;
            switch (next) {
                case Annotated annotated -> pending.push(annotated.operation());
                case Kernel kernel -> {
                    if (containsDraw(kernel.graph().graph().graph())) return true;
                }
                case If branch -> {
                    pending.addAll(branch.whenTrue().steps());
                    pending.addAll(branch.whenFalse().steps());
                }
                case Loop loop -> pending.addAll(loop.body().steps());
                case Scan scan -> pending.addAll(scan.body().steps());
                case SequenceMap map -> pending.addAll(map.body().steps());
                default -> { }
            }
        }
        return false;
    }

    static boolean containsDraw(Graph root) {
        var pending = new ArrayDeque<Graph>();
        var seen = new IdentityHashMap<Graph, Boolean>();
        pending.push(root);
        while (!pending.isEmpty()) {
            var graph = pending.pop();
            if (seen.put(graph, true) != null) continue;
            for (var node : graph.nodes()) switch (node.operation()) {
                case GraphOperation.Primitive p when p.operation() instanceof StructuredOperation.Dropout
                        || p.operation() instanceof StructuredOperation.DropoutWithMode
                        || p.operation() instanceof StructuredOperation.RandomDraw
                        || p.operation() instanceof StructuredOperation.RandomUniform
                        || p.operation() instanceof StructuredOperation.RandomNormal -> { return true; }
                case GraphOperation.RuntimeIf branch -> {
                    pending.push(branch.whenTrue().graph());
                    pending.push(branch.whenFalse().graph());
                }
                case GraphOperation.If branch -> {
                    pending.push(branch.whenTrue().graph());
                    pending.push(branch.whenFalse().graph());
                }
                case GraphOperation.RuntimeLoop loop -> pending.push(loop.body().graph());
                case GraphOperation.While repeat -> {
                    pending.push(repeat.condition().graph());
                    pending.push(repeat.body().graph());
                }
                case GraphOperation.Scan scan -> pending.push(scan.body().graph());
                case GraphOperation.Primitive ignored -> { }
                case GraphOperation.Alias ignored -> throw new IllegalArgumentException("Bind authored aliases before differentiation");
            }
        }
        return false;
    }

    private record MapUse(int point, ValueOperation operation) {}
    private record MapInputs(Block body, List<MapUse> projections) {}

    private static MapInputs projectMapInputs(Block block) {
        var mapSlots = new HashMap<String, Integer>();
        var inputs = new ArrayList<Port>();
        for (int i = 0; i < block.inputs().size(); i++) {
            var input = block.inputs().get(i);
            if (input.type() instanceof ValueType.Associative) mapSlots.put(input.name(), i);
            else inputs.add(input);
        }
        if (mapSlots.isEmpty()) return null;
        var producers = new HashMap<String, Step>();
        var steps = new ArrayList<Step>();
        var projections = new ArrayList<MapUse>();
        for (var step : block.steps()) {
            boolean projected = false;
            if (step instanceof ValueOperation value && (value.kind() == ValueKind.ML_DICT_VECTORIZER
                    || value.kind() == ValueKind.ML_CAST_MAP || value.kind() == ValueKind.MAP_PACK)) {
                var name = CollectionAdjoints.mapSource(value.inputs().getFirst(), producers::get);
                var slot = mapSlots.get(name);
                if (slot != null && value.outputs().getFirst().type() instanceof ValueType.Tensor output) {
                    var member = (ValueType.Tensor) ((ValueType.Associative) block.inputs().get(slot).type()).element();
                    if (output.descriptor().hasSameElementType(member.descriptor())) {
                        projections.add(new MapUse(slot, value));
                        inputs.add(value.outputs().getFirst());
                        projected = true;
                    }
                }
            }
            if (!projected) steps.add(step);
            for (var port : step.outputs()) producers.put(port.name(), step);
        }
        return new MapInputs(new Block(inputs, steps, block.outputs()), projections);
    }

    private static Function<List<Tensor>, List<Tensor>> bindMapPorts(MapInputs maps, List<Port> points,
            int[] offsets, List<Port> formals, List<Step> steps, int stateStart, Supplier<String> temporary) {
        int stateEnd = formals.size();
        var laneSlots = new BitSet(stateStart);
        var bound = new ArrayList<Function<List<Tensor>, Tensor>>(maps.projections().size());
        for (var use : maps.projections()) {
            int lane = offsets[use.point()];
            var point = points.get(use.point());
            var operation = use.operation();
            if (lane < 0) {
                // A fixed map projection is a host operation, not a lane bridge. In
                // particular, standard DictVectorizer stays portable in this case.
                var name = temporary.get();
                var projected = operation.kind() == ValueKind.MAP_PACK
                        ? CollectionAdjoints.packMap(point.name(), (ValueType.Associative) point.type(), name)
                        : replayMapProjection(new Port(operation.inputs().getFirst(), point.type()), point, operation, name);
                int slot = formals.size();
                steps.add(projected);
                formals.add(projected.outputs().getFirst());
                bound.add(args -> args.get(slot));
                continue;
            }
            var lanes = formals.get(lane);
            MapProjection projection;
            if (operation.kind() == ValueKind.MAP_PACK) {
                projection = new MapProjection(lanes, Optional.empty(), operation.outputs().getFirst());
            } else projection = projectMap(point, lanes, operation, temporary);
            int coordinates = formals.size();
            projection.indices().ifPresent(indices -> {
                steps.add(indices);
                formals.add(indices.outputs().getFirst());
            });
            bound.add(args -> projection.evaluate(name -> args.get(name.equals(lanes.name()) ? lane : coordinates)));
        }
        // A packed map contributes to the target list even when the objective ignores it.
        for (int i = 0; i < points.size(); i++)
            if (offsets[i] >= 0 && points.get(i).type() instanceof ValueType.Associative) laneSlots.set(offsets[i]);
        return args -> {
            var operands = new ArrayList<Tensor>(stateEnd - laneSlots.cardinality() + bound.size());
            for (int i = 0; i < stateStart; i++) if (!laneSlots.get(i)) operands.add(args.get(i));
            for (var use : bound) operands.add(use.apply(args));
            operands.addAll(args.subList(stateStart, stateEnd));
            return operands;
        };
    }

    private static FunctionBody bindRow(DenseRow row, List<Tensor> args) {
        return row.bind(args.stream().map(Tensor::descriptor).toList());
    }

    private static boolean floatingResult(Block objective) {
        return objective.outputs().size() == 1 && objective.outputs().getFirst().type() instanceof ValueType.Tensor output
                && !output.descriptor().hasLogicalFormat() && output.descriptor().dataType().isFloating();
    }

    private static boolean supportedPoint(ValueType type) {
        if (type instanceof ValueType.Associative map) return CollectionAdjoints.hasFloatingMapValues(map);
        if (type instanceof ValueType.OptionalValue optional) type = optional.element();
        if (type instanceof ValueType.Sequence sequence) type = sequence.element();
        return type instanceof ValueType.Tensor;
    }

    /**
     * Builds a Jacobian directly from a typed block, without requiring its caller to pack sequences
     * or lower control flow. An RNG token, if needed, is an explicit tensor input. The local primal
     * retains the actual executed steps and masks for its own backward pass and publishes no state.
     *
     * @param objective closed block with one floating tensor result, dense or sequence inputs,
     *                  optional tensor or tensor-sequence inputs treated as fixed, and no implicit state
     * @param targets differentiable input slots in the block's original input order
     * @param results one public output name per target
     * @param temporary supplies distinct intermediate names
     * @return a block with the original input order and a Jacobian per target
     */
    public static Block sequenceJacobianAt(Block objective, List<Integer> targets, List<String> results,
                                           Supplier<String> temporary) {
        if (!floatingResult(objective))
            throw new IllegalArgumentException("Sequence Jacobian objective must have one floating tensor result");
        var points = objective.inputs();
        var formals = new ArrayList<Port>();
        var steps = new ArrayList<Step>();
        var offsets = new int[points.size()];
        boolean structured = false;
        for (int i = 0; i < offsets.length; i++) {
            var input = points.get(i);
            offsets[i] = addPointFields(input, formals, steps, temporary);
            structured |= !(input.type() instanceof ValueType.Tensor);
        }
        if (!structured) throw new IllegalArgumentException("Sequence Jacobian needs a sequence or optional input");
        var row = PackedRowReplay.close(objective, name -> null, List::of).orElseThrow(
                () -> new IllegalArgumentException("Sequence Jacobian requires a closed block with explicit state and supported operations"));
        if (row.readState(temporary).isPresent())
            throw new IllegalArgumentException("Sequence Jacobian state must be supplied as explicit inputs");
        var outputs = sequenceJacobians(points, formals, offsets, steps, targets, results,
                (operands, slots) -> Autograd.jacobianAt(bindRow(row, operands), 0, operands, slots), temporary);
        return StructuredOps.region(points, List.of(), steps, outputs);
    }

    /**
     * Builds a closed Jacobian region over runtime dense sequences and shared tensors.
     * The objective operates on member-major lanes and explicit runtime layouts; only
     * lane values have cotangents. Targets index the sequence ports followed by tensor
     * ports. Each reported sequence Jacobian has the evaluation point's member order
     * and shapes, prefixed by the objective axes. The objective must be a pure closed
     * expression, with immutable layouts and no implicit state updates.
     */
    public static Block sequenceJacobianAt(List<Port> sequences, List<Port> tensors, List<Integer> targets,
                                           List<String> results,
                                           BiFunction<List<SplitSequenceAdjoints.Packed>, List<Tensor>, Tensor> objective,
                                           Supplier<String> temporary) {
        if (sequences.isEmpty()) throw new IllegalArgumentException("Sequence Jacobian needs sequence inputs");
        var points = new ArrayList<>(sequences);
        points.addAll(tensors);
        var formals = new ArrayList<Port>(4 * sequences.size() + tensors.size());
        var steps = new ArrayList<Step>();
        var offsets = new int[points.size()];
        for (int i = 0; i < sequences.size(); i++) {
            var sequence = sequences.get(i);
            if (CollectionAdjoints.sequenceDepth(sequence.type()) != 1)
                throw new IllegalArgumentException("The packed Jacobian callback requires sequences of dense tensors");
            offsets[i] = formals.size();
            addSequenceFields(sequence, formals, steps, temporary);
        }
        int fields = formals.size();
        for (int i = 0; i < tensors.size(); i++) {
            offsets[i + sequences.size()] = formals.size();
            formals.add(tensors.get(i));
        }
        var outputs = sequenceJacobians(points, formals, offsets, steps, targets, results, (args, slots) -> {
            var packed = new ArrayList<SplitSequenceAdjoints.Packed>(sequences.size());
            for (int i = 0; i < fields; i += 4)
                packed.add(new SplitSequenceAdjoints.Packed(args.get(i), args.get(i + 1), args.get(i + 2), args.get(i + 3)));
            var value = objective.apply(List.copyOf(packed), args.subList(fields, args.size()));
            return Autograd.jacobianAt(FunctionBody.recomputing(args, List.of(value)), 0, args, slots);
        }, temporary);
        return StructuredOps.region(points, List.of(), steps, outputs);
    }

    private static int addPointFields(Port point, List<Port> formals, List<Step> steps, Supplier<String> temporary) {
        int slot = formals.size();
        switch (point.type()) {
            case ValueType.Tensor ignored -> formals.add(point);
            case ValueType.Sequence ignored -> addSequenceFields(point, formals, steps, temporary);
            case ValueType.Associative map -> {
                var packed = CollectionAdjoints.packMap(point.name(), map, temporary.get());
                steps.add(packed);
                formals.add(packed.outputs().getFirst());
            }
            case ValueType.OptionalValue ignored -> {
                addOptionalFields(point, formals, steps, temporary);
                return -1;
            }
            default -> throw new IllegalArgumentException("Unsupported Sequence Jacobian input " + point.name());
        }
        return slot;
    }

    private static void addSequenceFields(Port input, List<Port> formals, List<Step> steps, Supplier<String> temporary) {
        if (!(input.type() instanceof ValueType.Sequence type))
            throw new IllegalArgumentException("Expected a dense sequence: " + input.name());
        var data = CollectionAdjoints.packSequence(input.name(), type, temporary.get());
        int fields = CollectionAdjoints.sequenceDepth(type) + 2;
        var names = new ArrayList<String>(fields);
        for (int i = 0; i < fields; i++) names.add(temporary.get());
        var layout = CollectionAdjoints.sequenceLayout(input.name(), type, names);
        steps.add(data);
        steps.add(layout);
        formals.add(data.outputs().getFirst());
        formals.addAll(layout.outputs());
    }

    private static void addOptionalFields(Port input, List<Port> formals, List<Step> steps, Supplier<String> temporary) {
        var presence = StructuredOps.hasElement(temporary.get(), Optional.of(input));
        var present = presence.outputs().getFirst();
        var packed = CollectionAdjoints.packPresentSequence(input, present,
                List.of(temporary.get(), temporary.get(), temporary.get(), temporary.get()), temporary);
        steps.add(presence);
        steps.add(packed);
        formals.addAll(packed.outputs());
        formals.add(present);
    }

    private static List<Port> sequenceJacobians(List<Port> points, List<Port> formals, int[] offsets, List<Step> steps,
                                               List<Integer> targets, List<String> results,
                                               BiFunction<List<Tensor>, List<Integer>, List<Tensor>> differentiate,
                                               Supplier<String> temporary) {
        if (targets.isEmpty() || targets.size() != results.size())
            throw new IllegalArgumentException("Sequence Jacobian needs named targets");
        var slots = new ArrayList<Integer>(targets.size());
        var denseNames = new ArrayList<String>(results.size());
        for (int i = 0; i < targets.size(); i++) {
            int at = targets.get(i);
            if (at < 0 || at >= points.size()) throw new IllegalArgumentException("Sequence Jacobian target outside the input ports: " + at);
            var point = points.get(at);
            if (offsets[at] < 0) throw new IllegalArgumentException("Sequence Jacobian optional inputs are fixed: " + point.name());
            slots.add(offsets[at]);
            if (point.type() instanceof ValueType.Sequence type) {
                if (!CollectionAdjoints.hasFloatingMembers(type))
                    throw new IllegalArgumentException("Sequence Jacobian target must have floating members: " + point.name());
                denseNames.add(temporary.get());
            } else if (point.type() instanceof ValueType.Associative) denseNames.add(temporary.get());
            else denseNames.add(results.get(i));
        }
        var jacobian = StructuredOps.kernel(formals, denseNames, args -> differentiate.apply(args, slots));
        steps.add(jacobian);
        var outputs = new ArrayList<Port>(results.size());
        for (int i = 0; i < targets.size(); i++) {
            var point = points.get(targets.get(i));
            var dense = jacobian.outputs().get(i);
            if (point.type() instanceof ValueType.Sequence type) {
                var unpack = CollectionAdjoints.unpackSequence(point.name(), type, dense.name(),
                        (ValueType.Tensor) dense.type(), results.get(i));
                steps.add(unpack);
                outputs.add(unpack.outputs().getFirst());
            } else if (point.type() instanceof ValueType.Associative type) {
                var unpack = CollectionAdjoints.unpackMap(point.name(), type, dense.name(),
                        (ValueType.Tensor) dense.type(), results.get(i));
                steps.add(unpack);
                outputs.add(unpack.outputs().getFirst());
            } else outputs.add(dense);
        }
        return outputs;
    }

    /** Differentiates a dense primal captured at the supplied point's descriptors. The input slots are independent,
     * even when the enclosing structured graph binds two slots to the same value. Frozen leaves have no cotangents. */
    public static List<Tensor> jacobian(Tensor target, List<Tensor> inputs, Set<Tensor> frozen, List<Integer> targets,
                                        IntUnaryOperator declaredRank, IntFunction<Shape> runtimeShape) {
        return jacobian(target, inputs, frozen, targets, declaredRank, runtimeShape, Map.of());
    }

    /** Differentiates the original invocation using recorded outputs from preceding lexical kernels. */
    public static List<Tensor> jacobian(Tensor target, List<Tensor> inputs, Set<Tensor> frozen, List<Integer> targets,
                                        IntUnaryOperator declaredRank, IntFunction<Shape> runtimeShape,
                                        Map<Tensor, Tensor> recorded) {
        var formals = new ArrayList<>(inputs);
        formals.addAll(frozen);
        var body = FunctionBody.recomputing(formals, List.of(target));
        try {
            return evaluateJacobian(body, formals, targets, recorded.isEmpty() ? null : recorded, declaredRank, runtimeShape);
        } catch (UnsupportedOperationException failure) {
            throw new IllegalArgumentException("Gradient cannot differentiate its native computation: " + failure.getMessage(), failure);
        }
    }

    private static List<Tensor> evaluateJacobian(FunctionBody body, List<Tensor> operands, List<Integer> targets,
            Map<Tensor, Tensor> recorded, IntUnaryOperator declaredRank, IntFunction<Shape> runtimeShape) {
        return recorded == null ? Autograd.jacobianAt(body, 0, operands, targets, declaredRank, runtimeShape)
                : RuntimeAutograd.jacobianFromRecorded(body, 0, targets, recorded, declaredRank, runtimeShape);
    }

    private static Shape runtimeShape(int rank) {
        if (rank < 0) return Shape.unranked();
        var axes = new Dimension[rank];
        for (int i = 0; i < rank; i++) axes[i] = DimensionExpressions.unknown(0, Optional.empty());
        return Shape.ofDimensions(axes);
    }
}
