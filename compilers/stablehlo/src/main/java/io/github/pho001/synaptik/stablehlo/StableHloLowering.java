package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.ops.FourierOps;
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
import io.github.pho001.synaptik.tensor.operation.SliceSpec;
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
import java.util.BitSet;
import java.util.HashMap;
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
        return lower(captured, bindings, StableHloTarget.PORTABLE, trace);
    }

    /**
     * Lowers against a known target policy without opening a device.
     * @param captured logical graph and ordered logical publications
     * @param bindings concrete substitutions resolving required symbolic dimensions
     * @param target declared or live target whose lowering capabilities may be used
     * @param trace observer for separate SPECIALIZE and LOWER phases
     * @return detached StableHLO module carrying the chosen target and checked physical ABI
     */
    public static StableHloModule lower(CapturedGraph captured, ShapeBindings bindings, StableHloTarget target, TraceContext trace) {
        Objects.requireNonNull(trace, "trace");
        Objects.requireNonNull(target, "target");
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
            module = lowerSpecialized(captured, specialized, target);
        } catch (RuntimeException | Error failure) {
            if (lowering != null) lowering.failure(failure);
            throw failure;
        }
        if (lowering != null) lowering.success(new TracePayload.Graph(specialized.graph().inputs().size(),
                specialized.graph().nodes().size(), specialized.graph().outputs().size()));
        return module;
    }

    /**
     * {@return portable StableHLO and physical bindings for a graph whose dimensions are already concrete}
     * @param graph captured state transition
     */
    public static StatefulProgram lower(StatefulGraph graph) {
        return lower(graph, ShapeBindings.empty(), TraceContext.disabled());
    }

    /**
     * {@return portable StableHLO and resolved state bindings without native compilation}
     * @param graph captured state transition
     * @param trace observer for specialization and lowering
     */
    public static StatefulProgram lower(StatefulGraph graph, TraceContext trace) {
        return lower(graph, ShapeBindings.empty(), trace);
    }

    /**
     * {@return portable StableHLO and resolved state bindings with tracing disabled}
     * @param graph captured state transition
     * @param bindings substitutions for symbolic dimensions
     */
    public static StatefulProgram lower(StatefulGraph graph, ShapeBindings bindings) {
        return lower(graph, bindings, TraceContext.disabled());
    }

    /**
     * {@return portable StableHLO and schema-ordered physical state bindings}
     * @param graph captured state transition
     * @param bindings substitutions for symbolic dimensions
     * @param trace observer for specialization and lowering
     */
    public static StatefulProgram lower(StatefulGraph graph, ShapeBindings bindings, TraceContext trace) {
        return lower(graph, bindings, StableHloTarget.PORTABLE, trace);
    }

    /**
     * Resolves each logical state update through the module's forward publication mapping.
     * The user-facing prefix and repeated publications are preserved without adding physical results.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="statefulLoweringWithBindings"}
     * @param graph captured state transition
     * @param bindings substitutions for symbolic dimensions
     * @param target declared or live target whose lowering capabilities may be used
     * @param trace observer for specialization and lowering
     * @return detached StableHLO and schema-ordered physical state bindings
     */
    public static StatefulProgram lower(StatefulGraph graph, ShapeBindings bindings, StableHloTarget target, TraceContext trace) {
        StableHloModule module = lower(graph.graph(), bindings, target, trace);
        var stateBindings = new ArrayList<StatefulProgram.Binding>(graph.bindings().size());
        for (var binding : graph.bindings()) {
            var result = binding.updateIndex().isPresent()
                    ? OptionalInt.of(module.forwardResults().get(binding.updateIndex().getAsInt()))
                    : OptionalInt.empty();
            stateBindings.add(new StatefulProgram.Binding(binding.inputIndex(), result));
        }
        return new StatefulProgram(module, graph.schema(), stateBindings, graph.forwardOutputCount());
    }

    private static StableHloModule lowerSpecialized(CapturedGraph captured, CapturedGraph specialized, StableHloTarget target) {
        Graph graph = specialized.graph();
        var c = new MlirContext(target.nativeFft());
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
        var gradients = new ArrayList<StableHloModule.GradientResult>(specialized.gradients().size());
        for (var publication : specialized.gradients()) gradients.add(new StableHloModule.GradientResult(
                publication.requestIndex(), publication.targetIndex(), slots[publication.value().value()],
                publication.targetDescriptor()));
        return new StableHloModule(text, inputTypes, outputTypes, forward, gradients, errorResult, checks, target);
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
                    case GraphOperation.Alias ignored -> throw unboundAlias();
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

    // A dense traversal needs the row coordinates for cotangent activity, but no padding predicate.
    private record Rows(ScanRows.Proof proof, Value active) {}
    private record Activity(GraphScanActivity rules, List<Value> presence, Value active) {}
    private record TerminalView(ValueId carry, int timeAxis, long last) {}

    /**
     * A terminal read can use the carry if it selects the last executed coordinate of
     * an identical step result. Follow only views that preserve the row-major order
     * of the other non-singleton axes, so a reshape of the carry suffices.
     */
    private record TerminalReads(TerminalView[] views, ValueId[] replacements) {
        static TerminalReads find(Graph graph) {
            TerminalView[] views = null;
            ValueId[] replacements = null;
            HashMap<ValueId, Long> uniformLengths = null;
            for (GraphNode node : graph.nodes()) {
                if (node.operation() instanceof GraphOperation.Primitive primitive
                        && primitive.operation() instanceof Operation.Full full
                        && full.value().dataType() == DataType.INT64 && full.shape().rank() == 1
                        && MlirContext.dim(full.shape(), 0) > 0) {
                    if (uniformLengths == null) uniformLengths = new HashMap<>();
                    uniformLengths.put(node.outputs().getFirst(), full.value().int64Value());
                } else if (node.operation() instanceof GraphOperation.Scan scan) {
                    if (scan.activity().isPresent() || scan.emissionCount() == 0) continue;
                    long time = MlirContext.dim(graph.value(node.inputs().get(scan.carryCount())).descriptor().shape(), 0);
                    // A padded terminal emission can be zero while carry still holds an earlier value.
                    if (scan.lengthAware() && (uniformLengths == null
                            || uniformLengths.getOrDefault(node.inputs().getLast(), -1L) != time)) continue;
                    if (time == 0 || !statusFree(scan.body().graph())) continue;
                    var results = scan.body().results();
                    var carries = results.subList(0, scan.carryCount());
                    for (int i = scan.carryCount(); i < results.size(); i++) {
                        int carry = carries.indexOf(results.get(i));
                        if (carry < 0) continue;
                        if (views == null) views = new TerminalView[graph.values().size()];
                        views[node.outputs().get(i).value()] = new TerminalView(node.outputs().get(carry), 0,
                                scan.reverse() ? 0 : time - 1);
                    }
                } else if (views != null && node.operation() instanceof GraphOperation.Primitive primitive
                        && node.inputs().size() == 1 && node.outputs().size() == 1) {
                    ValueId in = node.inputs().getFirst(), out = node.outputs().getFirst();
                    TerminalView view = views[in.value()];
                    if (view == null) continue;
                    Shape source = graph.value(in).descriptor().shape();
                    Shape target = graph.value(out).descriptor().shape();
                    if (isLastRead(primitive.operation(), source, view)) {
                        if (replacements == null) replacements = new ValueId[graph.nodes().size()];
                        replacements[node.id().value()] = view.carry();
                    } else {
                        int axis = viewAxis(primitive.operation(), source, target, view.timeAxis());
                        if (axis >= 0) views[out.value()] = new TerminalView(view.carry(), axis, view.last());
                    }
                }
            }
            return replacements == null ? null : new TerminalReads(views, replacements);
        }

        private static boolean isLastRead(Operation op, Shape source, TerminalView view) {
            int axis = view.timeAxis();
            long extent = MlirContext.dim(source, axis);
            return switch (op) {
                case IndexOperation.Select select -> source.normalizeAxis(select.axis()) == axis
                        && (select.index() == view.last() || select.index() == view.last() - extent);
                case IndexOperation.Slice(var slice) -> slice.axes().size() == 1 && slice.axes().getFirst() == axis
                        && slice.lengths().getFirst() == 1 && slice.starts().getFirst() == view.last();
                case Operation.Squeeze squeeze -> squeeze.axis() == axis && extent == 1;
                default -> false;
            };
        }

        private static int viewAxis(Operation op, Shape source, Shape target, int time) {
            return switch (op) {
                case Operation.ExpandDims expand -> expand.axis() <= time ? time + 1 : time;
                case Operation.Squeeze squeeze -> squeeze.axis() < time ? time - 1 : time;
                case IndexOperation.Contiguous ignored -> time;
                case IndexOperation.Permute(var axes) -> {
                    int previous = -1, result = -1;
                    for (int i = 0; i < axes.size(); i++) {
                        int axis = source.normalizeAxis(axes.get(i));
                        if (axis == time) result = i;
                        else if (MlirContext.dim(source, axis) != 1) {
                            if (axis < previous) yield -1;
                            previous = axis;
                        }
                    }
                    yield result;
                }
                case Operation.Reshape ignored -> reshapeAxis(source, target, time);
                default -> -1;
            };
        }

        private static int reshapeAxis(Shape source, Shape target, int time) {
            if (source.equals(target)) return time;
            boolean singletonTime = MlirContext.dim(source, time) == 1;
            int next = 0, result = -1;
            for (int i = 0; i < target.rank(); i++) {
                long extent = MlirContext.dim(target, i);
                if (extent == 1) {
                    // A one-step scan's entire emission is the carry. The reshape
                    // cannot distinguish its singleton time axis from another one.
                    if (singletonTime && result < 0) result = i;
                    continue;
                }
                while (next < source.rank() && MlirContext.dim(source, next) == 1) next++;
                if (next == source.rank() || MlirContext.dim(source, next) != extent) return -1;
                if (next++ == time) result = i;
            }
            while (next < source.rank() && MlirContext.dim(source, next) == 1) next++;
            return next == source.rank() ? result : -1;
        }

        ValueId replacement(GraphNode node) {
            return replacements[node.id().value()];
        }

        boolean deadView(GraphNode node, boolean[] used) {
            if (!(node.operation() instanceof GraphOperation.Primitive) || node.outputs().size() != 1) return false;
            int out = node.outputs().getFirst().value();
            return views[out] != null && !used[out];
        }
    }

    private record ScanPublications(List<ValueId> outputs, List<ValueId> results, List<ValueId> residuals,
                                    BitSet numericalResiduals) {}

    private static SliceSpec packedGateSlice(Graph graph, GraphNode node) {
        if (!(node.operation() instanceof GraphOperation.Primitive primitive)
                || !(primitive.operation() instanceof IndexOperation.Slice(var slice))
                || slice.axes().size() != 1 || slice.axes().getFirst() != 1 || slice.steps().getFirst() != 1) return null;
        var source = graph.value(node.inputs().getFirst()).descriptor();
        if (source.dataType() != DataType.FLOAT32 || source.hasLogicalFormat() || source.shape().rank() != 2) return null;
        long packed = MlirContext.dim(source.shape(), 1), width = slice.lengths().getFirst();
        return width > 0 && packed % width == 0 && (packed / width == 3 || packed / width == 4)
                && slice.starts().getFirst() % width == 0 ? slice : null;
    }

    private static boolean arithmeticUse(GraphNode node, GraphScanActivity activity) {
        // An activity merge or accumulator may forward an operand instead of adding it.
        return node.operation() instanceof GraphOperation.Primitive primitive
                && (primitive.operation() instanceof Operation.Mul || primitive.operation() instanceof Operation.Sub
                    || primitive.operation() instanceof Operation.Add && (activity == null
                        || !activity.merges().containsKey(node.id()) && !activity.accumulators().containsKey(node.id())));
    }

    private static BitSet storageUses(Graph graph) {
        var stored = new BitSet();
        for (GraphNode node : graph.nodes()) {
            if (!arithmeticUse(node, null)) for (ValueId input : node.inputs()) stored.set(input.value());
        }
        return stored;
    }

    /** A saved gate may cross one history edge to a sibling Scan that uses it only in arithmetic. */
    private static boolean numericalHistoryUse(Graph graph, ValueId history) {
        if (graph.outputs().contains(history)) return false;
        for (GraphNode use : graph.nodes()) {
            if (!use.inputs().contains(history) || arithmeticUse(use, null)) continue;
            if (!(use.operation() instanceof GraphOperation.Scan scan)) return false;
            Graph body = scan.body().graph();
            var activity = scan.activity().orElse(null);
            for (int i = 0; i < use.inputs().size(); i++) {
                if (!use.inputs().get(i).equals(history)) continue;
                if (i < scan.carryCount() || i >= scan.carryCount() + scan.sequenceCount()) return false;
                ValueId formal = body.inputs().get(i);
                if (body.outputs().contains(formal)) return false;
                for (GraphNode step : body.nodes())
                    if (step.inputs().contains(formal) && !arithmeticUse(step, activity)) return false;
            }
        }
        return true;
    }

    private static BitSet numericalGateResiduals(Graph graph, GraphNode node, GraphOperation.Scan scan, boolean[] used) {
        var residuals = scan.body().residuals();
        if (residuals.isEmpty() || scan.activity().isPresent()) return null;
        Graph body = scan.body().graph();
        int first = scan.body().results().size();
        BitSet numerical = null;
        for (GraphNode step : body.nodes()) {
            if (packedGateSlice(body, step) == null) continue;
            ValueId gate = step.outputs().getFirst();
            boolean live = false, stored = false;
            for (int i = 0; i < residuals.size(); i++) {
                if (!residuals.get(i).equals(gate)) continue;
                ValueId history = node.outputs().get(first + i);
                if (!used[history.value()]) continue;
                live = true;
                if (!numericalHistoryUse(graph, history)) { stored = true; break; }
            }
            if (live && !stored) {
                if (numerical == null) numerical = new BitSet();
                numerical.set(gate.value());
            }
        }
        return numerical;
    }

    private static boolean[] consumers(Graph graph, List<ValueId> publications, List<ValueId> residuals,
                                       TerminalReads terminal, ScanContractions blocks) {
        var used = new boolean[graph.values().size()];
        for (ValueId id : publications) used[id.value()] = true;
        for (ValueId id : residuals) used[id.value()] = true;
        // Keep inputs of all operations, including checked ones with unused results.
        // Only the pure view chain proved by TerminalReads may be skipped.
        for (int i = graph.nodes().size() - 1; i >= 0; i--) {
            GraphNode node = graph.nodes().get(i);
            var contract = blocks == null ? null : blocks.contract(node);
            if (contract != null) {
                used[contract.inputSequence().value()] = true;
            } else if (terminal == null || !terminal.deadView(node, used)) {
                ValueId replacement = terminal == null ? null : terminal.replacement(node);
                if (replacement != null) used[replacement.value()] = true;
                else for (ValueId id : node.inputs()) used[id.value()] = true;
            }
        }
        return used;
    }

    private static ScanPublications liveScanPublications(Graph graph, GraphNode node, GraphOperation.Scan scan,
                                                         boolean[] used, boolean hasActivity) {
        int carries = scan.carryCount();
        int firstResidual = carries + scan.emissionCount();
        int size = node.outputs().size();
        int keep = 0;
        for (int i = carries; i < size; i++)
            if (used[node.outputs().get(i).value()]) keep++;
        BitSet numerical = hasActivity ? null : numericalGateResiduals(graph, node, scan, used);
        if (keep == size - carries) return numerical == null ? null
                : new ScanPublications(node.outputs(), scan.body().results(), scan.body().residuals(), numerical);

        var outputs = new ArrayList<ValueId>(carries + keep);
        outputs.addAll(node.outputs().subList(0, carries));
        var results = new ArrayList<ValueId>(firstResidual);
        results.addAll(scan.body().results().subList(0, carries));
        var residuals = new ArrayList<ValueId>();
        for (int i = carries; i < size; i++) {
            ValueId id = node.outputs().get(i);
            if (!used[id.value()]) continue;
            outputs.add(id);
            if (i < firstResidual) results.add(scan.body().results().get(i));
            else residuals.add(scan.body().residuals().get(i - firstResidual));
        }
        return new ScanPublications(outputs, results, residuals, numerical);
    }

    private static List<ValueId> outputIds(GraphNode node, ScanPublications scan) {
        return scan == null ? node.outputs() : scan.outputs();
    }

    private static Value[] emitGraph(MlirContext c, Graph graph, List<Value> arguments, Rows rows, Activity activity) {
        return emitGraph(c, graph, arguments, rows, activity, graph.outputs(), List.of());
    }

    private static Value[] emitGraph(MlirContext c, Graph graph, List<Value> arguments, Rows rows, Activity activity,
                                     List<ValueId> publications, List<ValueId> residuals) {
        return emitGraph(c, graph, arguments, rows, activity, publications, residuals, null, null);
    }

    private static Value[] emitGraph(MlirContext c, Graph graph, List<Value> arguments, Rows rows, Activity activity,
                                     List<ValueId> publications, List<ValueId> residuals, ScanContractions.Plan omitted,
                                     BitSet numericalResiduals) {
        if (arguments.size() != graph.inputs().size()) throw new IllegalArgumentException("Region input count mismatch");
        var values = new Value[graph.values().size()];
        for (int i = 0; i < arguments.size(); i++) {
            ValueId id = graph.inputs().get(i);
            Value value = arguments.get(i);
            requireDescriptor(value, graph.value(id).descriptor());
            if (rows != null && rows.active() != null) value = mask(c, value, rows.active(), rows.proof().value(id).rowAxis());
            values[id.value()] = value;
        }
        TerminalReads terminal = rows == null && activity == null ? TerminalReads.find(graph) : null;
        ScanContractions blocks = rows == null && activity == null ? ScanContractions.find(graph, publications, residuals) : null;
        boolean[] used = terminal == null && blocks == null ? null : consumers(graph, publications, residuals, terminal, blocks);
        BitSet stored = null;
        for (GraphNode node : graph.nodes()) {
            if ((omitted != null && omitted.omitted(node)) || (blocks != null && blocks.contract(node) != null)) continue;
            if (terminal != null) {
                if (terminal.deadView(node, used)) continue;
                ValueId source = terminal.replacement(node);
                if (source != null) {
                    ValueId out = node.outputs().getFirst();
                    TensorDescriptor descriptor = graph.value(out).descriptor();
                    Value result = c.reshape(values[source.value()], descriptor.shape());
                    requireDescriptor(result, descriptor);
                    values[out.value()] = result;
                    continue;
                }
            }
            List<Value> inputs = select(values, node.inputs());
            ScanPublications scan = null;
            if (node.operation() instanceof GraphOperation.Scan operation
                    && node.outputs().size() > operation.carryCount()) {
                if (used == null) used = consumers(graph, publications, residuals, null, null);
                scan = liveScanPublications(graph, node, operation, used, activity != null);
            }
            List<ValueId> ids = outputIds(node, scan);
            List<TensorDescriptor> outputs = descriptors(graph, ids);
            var block = blocks == null ? null : blocks.scan(node);
            List<Value> result;
            var gate = activity == null ? packedGateSlice(graph, node) : null;
            if (gate != null) {
                if (stored == null) {
                    stored = storageUses(graph);
                    for (ValueId id : publications) stored.set(id.value());
                    for (ValueId id : residuals)
                        if (numericalResiduals == null || !numericalResiduals.get(id.value())) stored.set(id.value());
                }
                var out = outputs.getFirst();
                var value = IndexSpatialLowering.sliced(c, inputs.getFirst(), out, gate, !stored.get(ids.getFirst().value()));
                result = maskOutputs(c, ids, List.of(c.finish(value, out)), rows);
            } else if (block == null) {
                result = emitControlled(c, node, inputs, outputs, rows, activity, scan);
            } else {
                List<Value> lowered = emitScan(c, (GraphOperation.Scan) node.operation(), inputs, outputs,
                        scan.results(), scan.residuals(), block, values[block.inputSequence().value()],
                        graph.value(block.contract().outputs().getFirst()).descriptor().shape(), scan.numericalResiduals());
                ValueId extra = block.contract().outputs().getFirst();
                requireDescriptor(lowered.getLast(), graph.value(extra).descriptor());
                values[extra.value()] = lowered.getLast();
                result = lowered.subList(0, outputs.size());
            }
            if (result.size() != outputs.size()) throw new IllegalArgumentException("Lowered node output count mismatch");
            for (int i = 0; i < result.size(); i++) {
                requireDescriptor(result.get(i), outputs.get(i));
                values[ids.get(i).value()] = result.get(i);
            }
        }
        return values;
    }

    private static List<Value> emitControlled(MlirContext c, GraphNode node, List<Value> inputs,
                                               List<TensorDescriptor> outputs, Rows rows, Activity activity,
                                               ScanPublications scan) {
        if (activity == null) return emitAndMask(c, node, inputs, outputs, rows, scan);
        GraphScanActivity.Merge merge = activity.rules().merges().get(node.id());
        if (merge != null) {
            requireActivityAdd(node, inputs, outputs);
            Value left = scope(c, merge.left(), activity);
            Value right = scope(c, merge.right(), activity);
            Value either = c.binary("or", left, right);
            Rows scoped = rows == null ? null : new Rows(rows.proof(), either);
            List<Value> a = maskInputs(c, node, inputs, rows, left);
            List<Value> b = maskInputs(c, node, inputs, rows, right);
            List<Value> sum = emitCore(c, node, List.of(a.get(0), b.get(1)), outputs, scoped, null);
            Value chooseLeft = predicate(c, left, sum.getFirst(), rowAxis(rows, node.outputs().getFirst()));
            Value chooseRight = predicate(c, right, sum.getFirst(), rowAxis(rows, node.outputs().getFirst()));
            Value selected = c.select(chooseLeft, c.select(chooseRight, sum.getFirst(), inputs.get(0)), inputs.get(1));
            return maskAbsentOutputs(c, node.outputs(), List.of(selected), rows, either);
        }
        List<Integer> accumulator = activity.rules().accumulators().get(node.id());
        if (accumulator != null) {
            requireActivityAdd(node, inputs, outputs);
            requireDescriptor(inputs.getFirst(), outputs.getFirst());
            Value present = scope(c, accumulator, activity);
            Rows scoped = rows == null ? null : new Rows(rows.proof(), present);
            List<Value> masked = maskInputs(c, node, inputs, rows, present);
            // The accumulated first operand is state, not a new contribution.
            List<Value> sum = emitCore(c, node, List.of(inputs.getFirst(), masked.get(1)), outputs, scoped, null);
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
            return maskOutputs(c, node.outputs(), result, rows);
        }
        List<Integer> operation = activity.rules().operations().get(node.id());
        if (operation == null) return emitAndMask(c, node, inputs, outputs, rows, scan);
        Value present = scope(c, operation, activity);
        Rows scoped = rows == null ? null : new Rows(rows.proof(), present);
        if (statusFree(node.operation())) {
            List<Value> result = emitCore(c, node, maskInputs(c, node, inputs, rows, present), outputs, scoped, scan);
            return maskAbsentOutputs(c, outputIds(node, scan), result, rows, present);
        }
        return c.ifThenElse(any(c, present), outputs,
                () -> emitAndMask(c, node, maskInputs(c, node, inputs, rows, present), outputs, scoped, scan),
                () -> zeros(c, outputs));
    }

    private static void requireActivityAdd(GraphNode node, List<Value> inputs, List<TensorDescriptor> outputs) {
        if (!(node.operation() instanceof GraphOperation.Primitive primitive)
                || !(primitive.operation() instanceof Operation.Add) || inputs.size() != 2 || outputs.size() != 1) {
            throw new IllegalArgumentException("Activity merges/accumulators require a binary Add");
        }
    }

    static boolean statusFree(Graph graph) {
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

    private static List<Value> maskAbsentOutputs(MlirContext c, List<ValueId> ids, List<Value> outputs,
                                                  Rows rows, Value present) {
        var result = new ArrayList<Value>(outputs.size());
        for (int i = 0; i < outputs.size(); i++) {
            Value value = outputs.get(i);
            Value eligible = predicate(c, present, value, rowAxis(rows, ids.get(i)));
            Value selected = c.select(eligible, value, c.zero(value.dataType(), value.shape()));
            c.recordActivity(selected, eligible);
            result.add(selected);
        }
        return result;
    }

    private static List<Value> emitAndMask(MlirContext c, GraphNode node, List<Value> inputs,
                                           List<TensorDescriptor> outputs, Rows rows, ScanPublications scan) {
        return maskOutputs(c, outputIds(node, scan), emitCore(c, node, inputs, outputs, rows, scan), rows);
    }

    private static List<Value> emitCore(MlirContext c, GraphNode node, List<Value> inputs,
                                        List<TensorDescriptor> outputs, Rows rows, ScanPublications publications) {
        return switch (node.operation()) {
            case GraphOperation.Alias ignored -> throw unboundAlias();
            case GraphOperation.Primitive primitive -> {
                Operation operation = primitive.operation();
                List<Value> result;
                if (operation instanceof LinearOperation.Fourier fft && !c.nativeFft) {
                    var input = Tensor.input(inputs.getFirst().descriptor());
                    var unpacked = FourierOps.decompose(fft, input);
                    var graph = GraphCapture.capture(CaptureRequest.forward(List.of(unpacked)).withInputs(List.of(input))).graph();
                    result = select(emitGraph(c, graph, inputs, null, null), graph.outputs());
                } else if (operation instanceof IndexOperation || operation instanceof LinearOperation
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
            case GraphOperation.Scan scan -> emitScan(c, scan, inputs, outputs,
                    publications == null ? scan.body().results() : publications.results(),
                    publications == null ? scan.body().residuals() : publications.residuals(), null, null, null,
                    publications == null ? null : publications.numericalResiduals());
        };
    }

    private static IllegalArgumentException unboundAlias() {
        return new IllegalArgumentException("Bind authored aliases before lowering");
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
                                         List<TensorDescriptor> outputs, List<ValueId> results, List<ValueId> residuals,
                                         ScanContractions.Plan block, Value inputSequence, Shape inputWeight,
                                         BitSet numericalResiduals) {
        int carries = scan.carryCount();
        int emissions = results.size() - carries;
        int histories = emissions + residuals.size();
        long time = MlirContext.dim(inputs.get(carries).shape(), 0);
        Value declaredLengths = scan.lengthAware() ? inputs.getLast() : null;
        var uniformLength = declaredLengths == null ? null : c.splat(declaredLengths);
        Value lengths = uniformLength != null && uniformLength.dataType() == DataType.INT64
                && uniformLength.int64Value() == time ? null : declaredLengths;
        if (lengths != null) c.require(c.binary("and", c.compare("GE", lengths, c.integer(0)),
                c.compare("LE", lengths, c.integer(time))), "scan validLengths must be in [0, time]");
        ScanRows.Proof proof = declaredLengths == null ? null : Objects.requireNonNull(c.scanRows.get(scan), "Missing lexical row proof");
        GraphScanActivity rules = scan.activity().orElse(null);
        Shape presenceShape = declaredLengths == null ? Shape.scalar() : declaredLengths.shape();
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
        int foldedCarry = block == null ? -1 : block.carry();
        int stepCarries = block == null ? carries : carries - 1;
        ScanContractions.Step stepBody = (physicalTime, current, lane) -> {
            Value active = lengths == null ? null : c.compare("LT", physicalTime, lengths);
            var operands = new ArrayList<Value>(scan.body().graph().inputs().size());
            operands.addAll(current.subList(0, stepCarries));
            if (block != null) operands.add(foldedCarry, initial.get(foldedCarry));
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
                    : current.subList(stepCarries + histories, stepCarries + histories + rules.channelCount());
            Activity activity = rules == null ? null
                    : new Activity(rules, presence, active == null ? c.one(DataType.BOOL, presenceShape) : active);
            Rows rows = proof == null ? null : new Rows(proof, active);
            Value[] values = emitGraph(c, scan.body().graph(), operands, rows, activity, results, residuals, block, numericalResiduals);
            var next = new ArrayList<Value>(current.size());
            for (int i = 0; i < carries; i++) {
                if (i == foldedCarry) continue;
                Value value = Objects.requireNonNull(values[results.get(i).value()], "Unbound scan carry");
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
                ValueId id = history < emissions ? results.get(carries + history) : residuals.get(history - emissions);
                Value value = Objects.requireNonNull(values[id.value()], "Unbound scan history");
                OptionalInt row = history < emissions ? OptionalInt.of(0)
                        : proof == null ? OptionalInt.empty() : proof.value(id).rowAxis();
                if (lengths != null) {
                    if (row.isPresent()) value = mask(c, value, active, row);
                    else value = c.select(c.broadcast(any(c, active), value.shape()), value,
                            c.zero(value.dataType(), value.shape()));
                }
                next.add(writeHistory(c, current.get(stepCarries + history), value, physicalTime));
            }
            if (rules != null) for (int channel = 0; channel < rules.channelCount(); channel++) {
                Value present = scope(c, rules.nextCarryScopes().get(channel), activity);
                next.add(lengths == null ? present : c.select(active, present, presence.get(channel)));
            }
            if (block != null) next.add(writeHistory(c, current.getLast(), values[block.cotangent().value()], lane));
            return next;
        };
        if (block != null) {
            Shape cotangent = scan.body().graph().value(block.cotangent()).descriptor().shape();
            List<Value> stopped = ScanContractions.lower(c, time, initial, stepBody, block,
                    inputs.get(block.hiddenSequence()), inputSequence, cotangent, inputWeight);
            var published = new ArrayList<>(stopped.subList(0, outputs.size()));
            published.add(stopped.getLast());
            return published;
        }
        Value fixedLast = scan.reverse() && fixed ? c.integer(time - 1) : null;
        BiFunction<Value, List<Value>, List<Value>> fixedStep = scan.reverse() && fixed
                ? (iteration, current) -> stepBody.apply(c.binary("subtract", fixedLast, iteration), current, null)
                : (iteration, current) -> stepBody.apply(iteration, current, null);
        if (fixed && declaredLengths != null && rules != null && scan.rowCarryCount() < carries) {
            // Keep the old and updated aggregate distinct within a block of ordinary
            // steps. The chronological sum is not a reduction over all time positions.
            final int unroll = 4;
            var state = time < unroll ? initial : c.fixedLoop(time / unroll, initial, (group, previous) -> {
                var index = c.binary("multiply", group, c.integer(unroll));
                for (int lane = 0; lane < unroll; lane++)
                    previous = fixedStep.apply(lane == 0 ? index : c.binary("add", index, c.integer(lane)), previous);
                return previous;
            });
            List<Value> current = state;
            for (long i = time / unroll * unroll; i < time; i++) current = fixedStep.apply(c.integer(i), current);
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
                ? (iteration, current) -> stepBody.apply(c.binary("subtract", prefixLast, iteration), current, null)
                : fixedStep;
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

    private static Value writeHistory(MlirContext c, Value history, Value step, Value time) {
        long[] sizes = new long[step.shape().rank() + 1];
        sizes[0] = 1;
        for (int axis = 0; axis < step.shape().rank(); axis++) sizes[axis + 1] = MlirContext.dim(step.shape(), axis);
        return c.dynamicUpdateSlice(history, c.reshape(step, Shape.of(sizes)), starts(c, time, sizes.length));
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

    private static List<Value> maskOutputs(MlirContext c, List<ValueId> ids, List<Value> outputs, Rows rows) {
        if (rows == null || rows.active() == null) return outputs;
        var result = new ArrayList<Value>(outputs.size());
        for (int i = 0; i < outputs.size(); i++) result.add(mask(c, outputs.get(i), rows.active(),
                rows.proof().value(ids.get(i)).rowAxis()));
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
