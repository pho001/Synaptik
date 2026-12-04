package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.runtime.Program;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphScanActivity;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.trace.TraceSpan;

import java.util.ArrayList;
import java.util.ArrayDeque;
import java.util.IdentityHashMap;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.OptionalInt;
import java.util.function.BiFunction;
import java.util.function.Supplier;

import static io.github.pho001.synaptik.stablehlo.MlirContext.Value;

/**
 * Deterministic static specialization and semantic lowering shared by native backends.
 * This produces detached IR, not optimized native code; XLA or IREE performs physical compilation.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="lowerWithoutRuntime"}
 */
public final class StableHloLowering {
    private static final int SMALL_FIXED_SCAN_LIMIT = 8;

    private StableHloLowering() {}

    /**
     * {@return detached static StableHLO and checked ABI; tracing disabled}
     * @param graph captured publications whose shapes need no external dimension bindings
     */
    public static StableHloModule lower(CapturedGraph graph) {
        return lower(graph, ShapeBindings.empty(), TraceContext.disabled());
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="loweringWithTrace"}
     * @param graph captured publications whose dimensions are already resolvable
     * @param trace observer for specialization and lowering; no native resources are opened
     * @return detached static StableHLO program
     */
    public static StableHloModule lower(CapturedGraph graph, TraceContext trace) {
        return lower(graph, ShapeBindings.empty(), trace);
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="compilerWithBindings"}
     * @param captured Tensor-free logical graph and ordered forward/gradient publications
     * @param bindings concrete dimension substitutions satisfying specialization constraints
     * @return detached static StableHLO program; tracing disabled
     */
    public static StableHloModule lower(CapturedGraph captured, ShapeBindings bindings) {
        return lower(captured, bindings, TraceContext.disabled());
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="compilerWithBindings"}
     * @param captured Tensor-free logical graph; already prepared derivatives are lowered as ordinary values
     * @param bindings concrete substitutions resolving required symbolic dimensions
     * @param trace observer for separate SPECIALIZE and LOWER phases
     * @return detached text and physical ABI, with private first-error status when required
     * @throws IllegalArgumentException if shapes cannot specialize or operation semantics cannot lower
     */
    public static StableHloModule lower(CapturedGraph captured, ShapeBindings bindings, TraceContext trace) {
        Objects.requireNonNull(trace, "trace");
        TraceSpan specialization = trace.start(TracePhase.SPECIALIZE);
        CapturedGraph specialized;
        try {
            Objects.requireNonNull(captured, "captured");
            Objects.requireNonNull(bindings, "bindings");
            specialized = GraphSpecializer.specialize(captured, bindings);
        } catch (RuntimeException | Error failure) {
            if (specialization != null) specialization.failure(failure);
            throw failure;
        }
        if (specialization != null) specialization.success(new TracePayload.Graph(specialized.graph().inputs().size(),
                specialized.graph().nodes().size(), specialized.graph().outputs().size()));

        TraceSpan lowering = trace.start(TracePhase.LOWER);
        StableHloModule module;
        try {
            module = lowerSpecialized(captured, specialized);
        } catch (RuntimeException | Error failure) {
            if (lowering != null) lowering.failure(failure);
            throw failure;
        }
        if (lowering != null) lowering.success(new TracePayload.Graph(specialized.graph().inputs().size(),
                specialized.graph().nodes().size(), specialized.graph().outputs().size()));
        return module;
    }

    private static StableHloModule lowerSpecialized(CapturedGraph captured, CapturedGraph specialized) {
        Graph graph = specialized.graph();
        var c = new MlirContext();
        preserveRows(captured.graph(), graph, c);
        List<TensorDescriptor> inputTypes = descriptors(graph, graph.inputs());
        List<Value> arguments = c.freshAll(inputTypes);
        c.indent(); c.indent();
        Value[] values = emitGraph(c, graph, arguments, null, null);
        List<Value> results = select(values, graph.outputs());
        var outputTypes = new ArrayList<>(descriptors(graph, graph.outputs()));
        List<String> checks = c.runtimeChecks();
        OptionalInt errorResult = OptionalInt.empty();
        if (!checks.isEmpty()) {
            errorResult = OptionalInt.of(results.size());
            results.add(c.finalStatus());
            outputTypes.add(c.finalStatus().descriptor());
        }
        c.line("\"func.return\"(" + c.names(results) + ") : " + c.types(results) + " -> ()");
        c.dedent(); c.dedent();
        String text = "module @synaptik {\n  func.func public @main(" + c.bindings(arguments)
                + ") -> " + c.types(results) + " {\n" + c.contents() + "  }\n}\n";
        int[] slots = new int[graph.values().size()];
        Arrays.fill(slots, -1);
        for (int i = 0; i < graph.outputs().size(); i++) slots[graph.outputs().get(i).value()] = i;
        var forward = new ArrayList<Integer>(specialized.forwardOutputs().size());
        for (ValueId id : specialized.forwardOutputs()) forward.add(slots[id.value()]);
        var gradients = new ArrayList<Program.GradientResult>(specialized.gradients().size());
        for (var publication : specialized.gradients()) gradients.add(new Program.GradientResult(
                publication.requestIndex(), publication.targetIndex(), slots[publication.value().value()],
                publication.targetDescriptor()));
        return new StableHloModule(text, inputTypes, outputTypes, forward, gradients, errorResult, checks);
    }

    private record GraphPair(Graph logical, Graph concrete) {}

    /** Preserve lexical row coordinates before binding B=0/1 makes extents indistinguishable. */
    private static void preserveRows(Graph logical, Graph concrete, MlirContext c) {
        var pending = new ArrayDeque<GraphPair>();
        var seen = new IdentityHashMap<Graph, Boolean>();
        pending.add(new GraphPair(logical, concrete));
        while (!pending.isEmpty()) {
            GraphPair pair = pending.removeLast();
            if (seen.put(pair.concrete(), Boolean.TRUE) != null) continue;
            for (GraphNode node : pair.logical().nodes()) {
                GraphOperation lowered = pair.concrete().node(node.id()).operation();
                switch (node.operation()) {
                    case GraphOperation.Primitive ignored -> { }
                    case GraphOperation.If a -> {
                        var b = (GraphOperation.If) lowered;
                        pending.add(new GraphPair(a.whenTrue().graph(), b.whenTrue().graph()));
                        pending.add(new GraphPair(a.whenFalse().graph(), b.whenFalse().graph()));
                    }
                    case GraphOperation.While a -> {
                        var b = (GraphOperation.While) lowered;
                        pending.add(new GraphPair(a.condition().graph(), b.condition().graph()));
                        pending.add(new GraphPair(a.body().graph(), b.body().graph()));
                    }
                    case GraphOperation.RuntimeIf _, GraphOperation.RuntimeLoop _ ->
                            throw unsupportedRuntimeControl();
                    case GraphOperation.Scan a -> {
                        var b = (GraphOperation.Scan) lowered;
                        if (a.lengthAware()) c.scanRows.put(b, ScanRows.prove(a,
                                pair.logical().value(node.inputs().getLast()).descriptor().shape().dimension(0)));
                        pending.add(new GraphPair(a.body().graph(), b.body().graph()));
                    }
                }
            }
        }
    }

    private record Rows(ScanRows.Proof proof, Value active) {}
    private record Activity(GraphScanActivity rules, List<Value> presence, Value active) {}

    private static Value[] emitGraph(MlirContext c, Graph graph, List<Value> arguments, Rows rows, Activity activity) {
        if (arguments.size() != graph.inputs().size()) throw new IllegalArgumentException("Region input count mismatch");
        var values = new Value[graph.values().size()];
        for (int i = 0; i < arguments.size(); i++) {
            ValueId id = graph.inputs().get(i);
            Value value = arguments.get(i);
            requireDescriptor(value, graph.value(id).descriptor());
            if (rows != null) value = mask(c, value, rows.active(), rows.proof().value(id).rowAxis());
            values[id.value()] = value;
        }
        for (GraphNode node : graph.nodes()) {
            List<Value> inputs = select(values, node.inputs());
            List<TensorDescriptor> outputs = descriptors(graph, node.outputs());
            List<Value> result = emitControlled(c, node, inputs, outputs, rows, activity);
            if (result.size() != outputs.size()) throw new IllegalArgumentException("Lowered node output count mismatch");
            for (int i = 0; i < result.size(); i++) {
                requireDescriptor(result.get(i), outputs.get(i));
                values[node.outputs().get(i).value()] = result.get(i);
            }
        }
        return values;
    }

    private static List<Value> emitControlled(MlirContext c, GraphNode node, List<Value> inputs,
                                               List<TensorDescriptor> outputs, Rows rows, Activity activity) {
        if (activity == null) return emitAndMask(c, node, inputs, outputs, rows);
        GraphScanActivity.Merge merge = activity.rules().merges().get(node.id());
        if (merge != null) {
            requireActivityAdd(node, inputs, outputs);
            Value left = scope(c, merge.left(), activity);
            Value right = scope(c, merge.right(), activity);
            Value either = c.binary("or", left, right);
            Rows scoped = rows == null ? null : new Rows(rows.proof(), either);
            List<Value> a = maskInputs(c, node, inputs, rows, left);
            List<Value> b = maskInputs(c, node, inputs, rows, right);
            List<Value> sum = emitCore(c, node, List.of(a.get(0), b.get(1)), outputs, scoped);
            Value chooseLeft = predicate(c, left, sum.getFirst(), rowAxis(rows, node.outputs().getFirst()));
            Value chooseRight = predicate(c, right, sum.getFirst(), rowAxis(rows, node.outputs().getFirst()));
            Value selected = c.select(chooseLeft, c.select(chooseRight, sum.getFirst(), inputs.get(0)), inputs.get(1));
            return maskAbsentOutputs(c, node, List.of(selected), rows, either);
        }
        List<Integer> accumulator = activity.rules().accumulators().get(node.id());
        if (accumulator != null) {
            requireActivityAdd(node, inputs, outputs);
            requireDescriptor(inputs.getFirst(), outputs.getFirst());
            Value present = scope(c, accumulator, activity);
            Rows scoped = rows == null ? null : new Rows(rows.proof(), present);
            List<Value> masked = maskInputs(c, node, inputs, rows, present);
            // The accumulated first operand is state, not a new contribution.
            List<Value> sum = emitCore(c, node, List.of(inputs.getFirst(), masked.get(1)), outputs, scoped);
            Value eligible = predicate(c, present, sum.getFirst(), rowAxis(rows, node.outputs().getFirst()));
            Value selected = c.select(eligible, sum.getFirst(), inputs.getFirst());
            Value sumMask = c.activityMask(sum.getFirst());
            Value stateMask = c.activityMask(inputs.getFirst());
            if (sumMask != null || stateMask != null) {
                // Selecting the identity must preserve its activity too, not intersect it with an absent addend.
                c.recordActivity(selected, c.select(eligible,
                        sumMask == null ? c.one(DataType.BOOL, selected.shape()) : sumMask,
                        stateMask == null ? c.one(DataType.BOOL, selected.shape()) : stateMask));
            }
            List<Value> result = List.of(selected);
            return maskOutputs(c, node, result, rows);
        }
        List<Integer> operation = activity.rules().operations().get(node.id());
        if (operation == null) return emitAndMask(c, node, inputs, outputs, rows);
        Value present = scope(c, operation, activity);
        Rows scoped = rows == null ? null : new Rows(rows.proof(), present);
        if (statusFree(node.operation())) {
            List<Value> result = emitCore(c, node, maskInputs(c, node, inputs, rows, present), outputs, scoped);
            return maskAbsentOutputs(c, node, result, rows, present);
        }
        return c.ifThenElse(any(c, present), outputs,
                () -> emitAndMask(c, node, maskInputs(c, node, inputs, rows, present), outputs, scoped),
                () -> zeros(c, outputs));
    }

    private static void requireActivityAdd(GraphNode node, List<Value> inputs, List<TensorDescriptor> outputs) {
        if (!(node.operation() instanceof GraphOperation.Primitive primitive)
                || !(primitive.operation() instanceof Operation.Add) || inputs.size() != 2 || outputs.size() != 1) {
            throw new IllegalArgumentException("Activity merges/accumulators require a binary Add");
        }
    }

    private static boolean statusFree(Graph graph) {
        for (GraphNode node : graph.nodes()) if (!statusFree(node.operation())) return false;
        return true;
    }

    /** Only these primitive lowerers cannot publish a checked runtime failure. */
    private static boolean statusFree(GraphOperation operation) {
        if (!(operation instanceof GraphOperation.Primitive primitive)) return false;
        // Singular numeric results are values, not status failures. In particular, a pure Where
        // selects already-lowered inputs; this classification never makes their producers lazy.
        // Integer power checks negative exponents; signed divide, modulo and shifts never trap.
        return switch (primitive.operation()) {
            case ElementwiseOperation.NumericBinary.POWER -> false;
            case SpatialOperation.MaxUnpool _ -> false;
            case Operation.Full _, Operation.Cast _, Operation.Reshape _, Operation.ExpandDims _,
                 Operation.Squeeze _, Operation.Expand _, Operation.Sum _, Operation.SumToShape _,
                 Operation.Neg _, Operation.Add _, Operation.Sub _, Operation.Mul _, Operation.Div _,
                 Operation.Reciprocal _, Operation.Exp _, Operation.Log _, Operation.Sqrt _,
                 ElementwiseOperation _, ReductionOperation _, LinearOperation _, SpatialOperation _ -> true;
            case IndexOperation.Iota _, IndexOperation.DescriptorRange _, IndexOperation.ShapeOf _,
                 IndexOperation.ReshapeChecked _, IndexOperation.Contiguous _, IndexOperation.Permute _,
                 IndexOperation.Slice _, IndexOperation.SliceUpdate _, IndexOperation.Crop _,
                 IndexOperation.PrefixUpdate _, IndexOperation.Select _,
                 IndexOperation.Concat _, IndexOperation.Stack _, IndexOperation.Pad _, IndexOperation.Tile _ -> true;
            case IndexOperation.BoundaryPad _, IndexOperation.TupleWidth _, IndexOperation.NarrowIntegerCast _,
                 IndexOperation.EncodedCast _, IndexOperation.LogicalBitCast _, IndexOperation.UnsignedBinary _ -> true;
            case NeuralOperation.Softmax _, NeuralOperation.LogSoftmax _, NeuralOperation.LayerNorm _,
                 NeuralOperation.AffineLayerNorm _, NeuralOperation.RmsNorm _, NeuralOperation.AffineRmsNorm _,
                 NeuralOperation.BatchNormInference _, NeuralOperation.BatchNormTraining _,
                 NeuralOperation.MeanSquaredError _, NeuralOperation.DenseCategoricalCrossEntropyWithLogits _,
                 NeuralOperation.ScaledDotProductAttention _ -> true;
            case StructuredOperation.RngState _, StructuredOperation.Dropout _,
                 StructuredOperation.RandomUniform _, StructuredOperation.RandomNormal _,
                 StructuredOperation.RandomDraw _ -> true;
            case StructuredOperation.DropoutWithMode _ -> false;
            // Dynamic gather/scatter, OneHot, indexed losses and recurrent primitives publish runtime checks.
            // User control flow stays lazy even when one of its branches happens to be pure.
            default -> false;
        };
    }

    private static List<Value> maskAbsentOutputs(MlirContext c, GraphNode node, List<Value> outputs,
                                                  Rows rows, Value present) {
        var result = new ArrayList<Value>(outputs.size());
        for (int i = 0; i < outputs.size(); i++) {
            Value value = outputs.get(i);
            Value eligible = predicate(c, present, value, rowAxis(rows, node.outputs().get(i)));
            Value selected = c.select(eligible, value, c.zero(value.dataType(), value.shape()));
            c.recordActivity(selected, eligible);
            result.add(selected);
        }
        return result;
    }

    private static List<Value> emitAndMask(MlirContext c, GraphNode node, List<Value> inputs,
                                           List<TensorDescriptor> outputs, Rows rows) {
        return maskOutputs(c, node,
                emitCore(c, node, inputs, outputs, rows), rows);
    }

    private static List<Value> emitCore(MlirContext c, GraphNode node, List<Value> inputs,
                                        List<TensorDescriptor> outputs, Rows rows) {
        return switch (node.operation()) {
            case GraphOperation.Primitive primitive -> {
                Operation operation = primitive.operation();
                List<Value> result;
                if (operation instanceof IndexOperation || operation instanceof LinearOperation
                        || operation instanceof SpatialOperation) {
                    result = IndexSpatialLowering.lower(c, operation, inputs, outputs);
                } else {
                    result = NumericLowering.lower(c, operation, inputs, outputs);
                    if (result == null) result = NeuralStateLowering.lower(c, operation, inputs, outputs);
                }
                if (result == null) throw new IllegalArgumentException("No StableHLO lowering for " + operation);
                yield result;
            }
            case GraphOperation.If conditional -> c.ifThenElse(inputs.getFirst(), outputs,
                    () -> conditionalBranch(c, conditional.whenTrue(), conditional.whenFalse(), inputs,
                            child(rows, node, true)),
                    () -> conditionalBranchFalse(c, conditional.whenTrue(), conditional.whenFalse(), inputs,
                            child(rows, node, false)));
            case GraphOperation.While loop -> {
                List<Value> invariants = inputs.subList(loop.carryCount(), inputs.size());
                yield c.whileLoop(inputs.subList(0, loop.carryCount()), statusFree(loop.condition().graph()),
                        carry -> {
                            List<Value> operands = append(carry, invariants);
                            Value[] condition = emitGraph(c, loop.condition().graph(), operands, child(rows, node, true), null);
                            return condition[loop.condition().results().getFirst().value()];
                        },
                        carry -> {
                            Value[] body = emitGraph(c, loop.body().graph(), append(carry, invariants), child(rows, node, false), null);
                            return select(body, loop.body().results());
                        });
            }
            case GraphOperation.RuntimeIf _, GraphOperation.RuntimeLoop _ -> throw unsupportedRuntimeControl();
            case GraphOperation.Scan scan -> emitScan(c, scan, inputs, outputs);
        };
    }

    private static IllegalArgumentException unsupportedRuntimeControl() {
        return new IllegalArgumentException("Host-directed runtime control flow cannot be lowered to StableHLO");
    }

    private static List<Value> conditionalBranch(MlirContext c, GraphRegion chosen, GraphRegion other,
                                                  List<Value> inputs, Rows rows) {
        Value[] values = emitGraph(c, chosen.graph(), inputs.subList(1, inputs.size()), rows, null);
        List<Value> result = select(values, chosen.results());
        result.addAll(select(values, chosen.residuals()));
        result.addAll(zeros(c, descriptors(other.graph(), other.residuals())));
        return result;
    }

    private static List<Value> conditionalBranchFalse(MlirContext c, GraphRegion other, GraphRegion chosen,
                                                       List<Value> inputs, Rows rows) {
        Value[] values = emitGraph(c, chosen.graph(), inputs.subList(1, inputs.size()), rows, null);
        List<Value> result = select(values, chosen.results());
        result.addAll(zeros(c, descriptors(other.graph(), other.residuals())));
        result.addAll(select(values, chosen.residuals()));
        return result;
    }

    private static Rows child(Rows rows, GraphNode node, boolean first) {
        if (rows == null) return null;
        ScanRows.Children children = rows.proof().children(node);
        return new Rows(first ? children.first() : children.second(), rows.active());
    }

    private static List<Value> emitScan(MlirContext c, GraphOperation.Scan scan, List<Value> inputs,
                                         List<TensorDescriptor> outputs) {
        int carries = scan.carryCount();
        int histories = scan.emissionCount() + scan.body().residuals().size();
        long time = MlirContext.dim(inputs.get(carries).shape(), 0);
        Value lengths = scan.lengthAware() ? inputs.getLast() : null;
        if (lengths != null) c.require(c.binary("and", c.compare("GE", lengths, c.integer(0)),
                c.compare("LE", lengths, c.integer(time))), "scan validLengths must be in [0, time]");
        ScanRows.Proof proof = lengths == null ? null : Objects.requireNonNull(c.scanRows.get(scan), "Missing lexical row proof");
        GraphScanActivity rules = scan.activity().orElse(null);
        Shape presenceShape = lengths == null ? Shape.scalar() : lengths.shape();
        var initial = new ArrayList<Value>(outputs.size() + (rules == null ? 0 : rules.channelCount()));
        initial.addAll(inputs.subList(0, carries));
        initial.addAll(zeros(c, outputs.subList(carries, outputs.size())));
        if (rules != null) for (boolean present : rules.initialPresence()) {
            initial.add(c.constant(ScalarValue.bool(present), presenceShape));
        }
        // Validate even an empty-time scan, but never emit a size-one slice of its empty sequence.
        if (time == 0) return initial.subList(0, outputs.size());
        // Total bodies can use static blocks; checked bodies retain exact lazy early exit.
        boolean fixed = statusFree(scan.body().graph());
        BiFunction<Value, List<Value>, List<Value>> stepBody = (physicalTime, current) -> {
            Value active = lengths == null ? c.bool(true) : c.compare("LT", physicalTime, lengths);
            var operands = new ArrayList<Value>(scan.body().graph().inputs().size());
            operands.addAll(current.subList(0, carries));
            for (int sequence = 0; sequence < scan.sequenceCount(); sequence++) {
                Value value = inputs.get(carries + sequence);
                long[] sliceSizes = MlirContext.dims(value.shape());
                sliceSizes[0] = 1;
                Value slice = c.dynamicSlice(value, starts(c, physicalTime, sliceSizes.length), sliceSizes);
                operands.add(c.reshape(slice, Shape.of(Arrays.copyOfRange(sliceSizes, 1, sliceSizes.length))));
            }
            int invariants = carries + scan.sequenceCount();
            operands.addAll(inputs.subList(invariants, invariants + scan.invariantCount()));
            List<Value> presence = rules == null ? List.of()
                    : current.subList(carries + histories, current.size());
            Activity activity = rules == null ? null : new Activity(rules, presence, active);
            Rows rows = proof == null ? null : new Rows(proof, active);
            Value[] values = emitGraph(c, scan.body().graph(), operands, rows, activity);
            List<Value> step = select(values, scan.body().results());
            step.addAll(select(values, scan.body().residuals()));
            var next = new ArrayList<Value>(current.size());
            for (int i = 0; i < carries; i++) {
                Value value = step.get(i);
                if (rules != null && i < rules.channelCount()) {
                    Value present = scope(c, rules.nextCarryScopes().get(i), activity);
                    value = c.select(predicate(c, present, value,
                                    i < scan.rowCarryCount() ? OptionalInt.of(0) : OptionalInt.empty()),
                            value, c.zero(value.dataType(), value.shape()));
                }
                if (lengths != null) {
                    Value eligible = i < scan.rowCarryCount() ? c.broadcast(active, value.shape(), List.of(0))
                            : c.broadcast(any(c, active), value.shape());
                    value = c.select(eligible, value, current.get(i));
                }
                next.add(value);
            }
            for (int history = 0; history < histories; history++) {
                Value value = step.get(carries + history);
                OptionalInt row = history < scan.emissionCount() ? OptionalInt.of(0)
                        : proof == null ? OptionalInt.empty()
                        : proof.value(scan.body().residuals().get(history - scan.emissionCount())).rowAxis();
                if (lengths != null) {
                    if (row.isPresent()) value = mask(c, value, active, row);
                    else value = c.select(c.broadcast(any(c, active), value.shape()), value,
                            c.zero(value.dataType(), value.shape()));
                }
                long[] sizes = new long[value.shape().rank() + 1]; sizes[0] = 1;
                System.arraycopy(MlirContext.dims(value.shape()), 0, sizes, 1, sizes.length - 1);
                Value updated = c.dynamicUpdateSlice(current.get(carries + history), c.reshape(value, Shape.of(sizes)),
                        starts(c, physicalTime, sizes.length));
                next.add(updated);
            }
            if (rules != null) for (int channel = 0; channel < rules.channelCount(); channel++) {
                Value present = scope(c, rules.nextCarryScopes().get(channel), activity);
                next.add(lengths == null ? present : c.select(active, present, presence.get(channel)));
            }
            return next;
        };
        Value fixedLast = scan.reverse() && fixed ? c.integer(time - 1) : null;
        BiFunction<Value, List<Value>, List<Value>> fixedStep = scan.reverse() && fixed
                ? (iteration, current) -> stepBody.apply(c.binary("subtract", fixedLast, iteration), current)
                : stepBody;
        if (fixed && lengths != null && rules != null && scan.rowCarryCount() < carries) {
            // Keep the old and updated aggregate distinct within a block of ordinary
            // steps. The chronological sum is not a reduction over all time positions.
            final int block = 4;
            var state = time < block ? initial : c.fixedLoop(time / block, initial, (group, previous) -> {
                var index = c.binary("multiply", group, c.integer(block));
                for (int lane = 0; lane < block; lane++)
                    previous = fixedStep.apply(lane == 0 ? index : c.binary("add", index, c.integer(lane)), previous);
                return previous;
            });
            List<Value> current = state;
            for (long i = time / block * block; i < time; i++) current = fixedStep.apply(c.integer(i), current);
            return current.subList(0, outputs.size());
        }
        // Small static traversals avoid dispatch, even with bounded masked padding.
        if (fixed && (lengths == null || time <= SMALL_FIXED_SCAN_LIMIT)) {
            return c.fixedLoop(time, initial, fixedStep).subList(0, outputs.size());
        }

        Value limit = lengths == null ? c.integer(time)
                : c.convert(c.reduce(lengths, List.of(0), "maximum", ScalarValue.zero(lengths.dataType())), DataType.INT64);
        Value prefixLast = scan.reverse() ? c.binary("subtract", limit, c.integer(1)) : null;
        BiFunction<Value, List<Value>, List<Value>> prefixStep = scan.reverse()
                ? (iteration, current) -> stepBody.apply(c.binary("subtract", prefixLast, iteration), current)
                : stepBody;
        if (!fixed) return c.forLoop(limit, initial, prefixStep).subList(0, outputs.size());

        // One dispatch selects empty, full or exact-prefix work.
        var branches = List.<Supplier<List<Value>>>of(
                () -> initial,
                () -> c.fixedLoop(time, initial, fixedStep),
                () -> c.forLoop(limit, initial, prefixStep));
        Value branch = c.select(c.compare("EQ", limit, c.integer(0)), c.scalar(ScalarValue.int32(0)),
                c.select(c.compare("EQ", limit, c.integer(time)),
                        c.scalar(ScalarValue.int32(1)), c.scalar(ScalarValue.int32(2))));
        var resultTypes = new ArrayList<TensorDescriptor>(initial.size());
        for (Value value : initial) resultTypes.add(value.descriptor());
        return c.caseOf(branch, resultTypes, branches).subList(0, outputs.size());
    }

    private static Value scope(MlirContext c, List<Integer> roots, Activity activity) {
        Value result = c.zero(DataType.BOOL, activity.active().shape());
        for (int root : roots) {
            Value present = root == activity.rules().channelCount()
                    ? c.constant(ScalarValue.bool(activity.rules().emissionSeed()), activity.active().shape())
                    : activity.presence().get(root);
            result = c.binary("or", result, present);
        }
        return c.binary("and", result, activity.active());
    }

    private static Value any(MlirContext c, Value value) {
        if (value.shape().rank() == 0) return value;
        var axes = new ArrayList<Integer>(value.shape().rank());
        for (int axis = 0; axis < value.shape().rank(); axis++) axes.add(axis);
        return c.reduce(value, axes, "or", ScalarValue.bool(false));
    }

    private static Value predicate(MlirContext c, Value presence, Value output, OptionalInt rowAxis) {
        return rowAxis.isPresent() ? c.broadcast(presence, output.shape(), List.of(rowAxis.getAsInt()))
                : c.broadcast(any(c, presence), output.shape());
    }

    private static List<Value> maskInputs(MlirContext c, GraphNode node, List<Value> inputs, Rows rows, Value active) {
        if (rows == null) return inputs;
        var result = new ArrayList<Value>(inputs.size());
        for (int i = 0; i < inputs.size(); i++) result.add(mask(c, inputs.get(i), active,
                rows.proof().value(node.inputs().get(i)).rowAxis()));
        return result;
    }

    private static List<Value> maskOutputs(MlirContext c, GraphNode node, List<Value> outputs, Rows rows) {
        if (rows == null) return outputs;
        var result = new ArrayList<Value>(outputs.size());
        for (int i = 0; i < outputs.size(); i++) result.add(mask(c, outputs.get(i), rows.active(),
                rows.proof().value(node.outputs().get(i)).rowAxis()));
        return result;
    }

    private static Value mask(MlirContext c, Value value, Value rows, OptionalInt rowAxis) {
        if (rowAxis.isEmpty()) return value;
        Value eligible = c.broadcast(rows, value.shape(), List.of(rowAxis.getAsInt()));
        Value selected = c.select(eligible, value, c.zero(value.dataType(), value.shape()));
        c.recordActivity(selected, eligible);
        return selected;
    }

    private static OptionalInt rowAxis(Rows rows, ValueId id) {
        return rows == null ? OptionalInt.empty() : rows.proof().value(id).rowAxis();
    }

    private static List<Value> starts(MlirContext c, Value time, int rank) {
        var result = new ArrayList<Value>(rank); result.add(time);
        if (rank > 1) {
            Value zero = c.integer(0);
            for (int axis = 1; axis < rank; axis++) result.add(zero);
        }
        return result;
    }

    private static List<Value> select(Value[] values, List<ValueId> ids) {
        var result = new ArrayList<Value>(ids.size());
        for (ValueId id : ids) result.add(Objects.requireNonNull(values[id.value()], "Unbound graph value"));
        return result;
    }

    private static List<TensorDescriptor> descriptors(Graph graph, List<ValueId> ids) {
        var result = new ArrayList<TensorDescriptor>(ids.size());
        for (ValueId id : ids) result.add(graph.value(id).descriptor());
        return result;
    }

    private static List<Value> zeros(MlirContext c, List<TensorDescriptor> descriptors) {
        var result = new ArrayList<Value>(descriptors.size());
        for (TensorDescriptor descriptor : descriptors) result.add(c.zero(descriptor.dataType(), descriptor.shape()));
        return result;
    }

    private static List<Value> append(List<Value> first, List<Value> second) {
        var result = new ArrayList<Value>(first.size() + second.size());
        result.addAll(first); result.addAll(second); return result;
    }

    private static void requireDescriptor(Value value, TensorDescriptor descriptor) {
        if (!value.elementType().equals(MlirContext.elementType(descriptor.dataType()))
                || !value.shape().equals(descriptor.shape())) {
            throw new IllegalArgumentException("Lowered value differs from declared graph descriptor");
        }
    }
}
