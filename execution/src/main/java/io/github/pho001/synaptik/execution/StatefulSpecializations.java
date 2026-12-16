package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.execution.SpecializationInputs.Signature;
import io.github.pho001.synaptik.execution.SpecializationInputs.Variant;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.runtime.StatefulFunction;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StatefulProgram;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.runtime.StatefulResult;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.graph.specialization.ExtentEquivalence;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import java.util.AbstractList;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.OptionalInt;
import java.util.Set;

/** Bounded code leases only: all variants borrow the session's single current device state. */
final class StatefulSpecializations implements AutoCloseable {
    static final int DEFAULT_CACHE_LIMIT = 8;
    private final DeviceRuntime runtime;
    private final StatefulGraph graph;
    private final ShapeBindings fixed;
    private final TraceContext trace;
    private final int maximum;
    private final List<TensorDescriptor> inputs;
    private final SpecializationInputs shapeInputs;
    private final StatefulSpecializations shapeDependencies;
    private final DynamicRegions dynamic;
    private final boolean prelude;
    private final List<InputAdmission.ShapeOperand> directShapeOperands;
    private final LinkedHashMap<Signature, Variant<StatefulFunction>> cache = new LinkedHashMap<>(8, .75f, true);
    private Signature lastSignature;
    private Variant<StatefulFunction> last;

    StatefulSpecializations(DeviceRuntime runtime, StatefulGraph graph, ShapeBindings fixed, TraceContext trace, int maximum) {
        this(runtime, graph, fixed, trace, maximum, false);
    }

    private StatefulSpecializations(DeviceRuntime runtime, StatefulGraph graph, ShapeBindings fixed, TraceContext trace,
                                    int maximum, boolean prelude) {
        if (maximum <= 0) throw new IllegalArgumentException("Specialization bound must be positive");
        this.runtime = runtime; this.graph = graph; this.fixed = fixed; this.trace = trace; this.maximum = maximum;
        this.prelude = prelude;
        var publicInputs = unboundInputs(graph);
        inputs = publicInputs.stream().map(input -> graph.graph().graph().value(input).descriptor()).toList();
        dynamic = DynamicRegions.required(graph.graph())
                ? new DynamicRegions(runtime, graph, fixed, trace, maximum) : null;
        shapeInputs = dynamic == null ? new SpecializationInputs(runtime, graph.graph(), publicInputs) : null;
        directShapeOperands = shapeInputs != null && !shapeInputs.hasValues() ? List.of()
                : directShapeOperands(graph, publicInputs);
        var dependencies = shapeInputs == null ? null : shapeInputs.dependencies();
        // Shape discovery borrows the current state but must never produce or commit its successor.
        var readOnly = dependencies == null ? null : new StatefulGraph(dependencies, graph.schema(),
                graph.bindings().stream().map(binding -> new StateBinding(binding.inputIndex(), OptionalInt.empty())).toList(),
                dependencies.forwardOutputs().size());
        shapeDependencies = readOnly == null ? null : new StatefulSpecializations(runtime, readOnly, fixed, trace, maximum, true);
    }

    static List<TensorDescriptor> descriptors(StatefulGraph graph) {
        return unboundInputs(graph).stream().map(input -> graph.graph().graph().value(input).descriptor()).toList();
    }

    static List<InputAdmission.ShapeOperand> directShapeOperands(StatefulGraph graph) {
        return directShapeOperands(graph, unboundInputs(graph));
    }

    private static List<InputAdmission.ShapeOperand> directShapeOperands(StatefulGraph graph, List<ValueId> publicInputs) {
        var limits = GraphSpecializer.shapeValueInputLimits(graph.graph());
        if (limits.isEmpty()) return List.of();
        var publicOperands = new ArrayList<InputAdmission.ShapeOperand>();
        for (int index = 0; index < publicInputs.size(); index++) {
            var maximum = limits.get(publicInputs.get(index));
            if (maximum != null) publicOperands.add(new InputAdmission.ShapeOperand(index, maximum));
        }
        return List.copyOf(publicOperands);
    }

    static boolean requiresRuntime(StatefulGraph graph) {
        return GraphSpecializer.requiresRuntime(graph.graph()) || DynamicRegions.required(graph.graph());
    }

    static int trainingCacheLimit(int requested, ShapeBindings bindings, StatefulGraph... graphs) {
        if (requested > 0) return requested;
        for (var graph : graphs) {
            if (graph != null && needsSpecialization(graph, bindings)) return DEFAULT_CACHE_LIMIT;
        }
        return 0;
    }

    static boolean needsSpecialization(StatefulGraph graph, ShapeBindings bindings) {
        if (requiresRuntime(graph)) return true;
        var logical = graph.graph().graph();
        for (var input : logical.inputs()) {
            for (var extent : logical.value(input).descriptor().shape().dimensions()) {
                if (!ExtentEquivalence.descriptorDerivable(extent, bindings.dimensions()::containsKey, Set.of())) return true;
            }
        }
        return false;
    }

    private static List<ValueId> unboundInputs(StatefulGraph graph) {
        var logical = graph.graph().graph();
        var bound = new boolean[logical.inputs().size()];
        for (var binding : graph.bindings()) bound[binding.inputIndex()] = true;
        var result = new ArrayList<ValueId>();
        for (int i = 0; i < bound.length; i++) if (!bound[i]) result.add(logical.inputs().get(i));
        return List.copyOf(result);
    }

    List<TensorDescriptor> inputs() { return inputs; }
    boolean requiresShapeValues() { return dynamic != null || shapeInputs.hasValues(); }
    boolean needsComputedShapeValues() { return dynamic != null || shapeInputs.hasComputedValues(); }
    int specializationCount() { return dynamic == null ? cache.size() : dynamic.specializationCount(); }

    void validate(Execution.Phase phase, List<TensorDescriptor> visible, List<TensorDescriptor> actual) {
        if (!requiresShapeValues() && !cache.isEmpty() && actual.size() == visible.size()) {
            var key = actual.size() == inputs.size() ? actual : withControls(actual);
            if ((last != null && lastSignature.descriptors().equals(key))
                    || cache.containsKey(Signature.descriptorsOnly(key))) return;
        }
        InputAdmission.graph(phase, graph, visible, actual, fixed, requiresShapeValues(), directShapeOperands);
    }

    private List<TensorDescriptor> withControls(List<TensorDescriptor> actual) {
        return new AbstractList<>() {
            @Override public TensorDescriptor get(int index) {
                return index < actual.size() ? actual.get(index) : inputs.get(index);
            }

            @Override public int size() { return inputs.size(); }
        };
    }

    StatefulResult execute(List<DeviceBuffer> actual, DeviceState current) {
        return execute(actual, current, false, null);
    }

    StatefulResult executeProjected(List<DeviceBuffer> actual, DeviceState current) {
        return execute(actual, current, true, null);
    }

    StatefulResult infer(List<DeviceBuffer> actual, DeviceState current) {
        var phase = Execution.Phase.INFERENCE;
        boolean symbolic = InputAdmission.check(phase, inputs, actual, DeviceBuffer::descriptor, fixed);
        InputAdmission.checkShapeOperands(phase, actual, DeviceBuffer::descriptor, directShapeOperands);
        if (symbolic && (dynamic != null || shapeDependencies != null)) {
            InputAdmission.bind(phase, inputs, actual.stream().map(DeviceBuffer::descriptor).toList(), fixed);
        }
        return execute(actual, current, false, phase);
    }

    private StatefulResult execute(List<DeviceBuffer> actual, DeviceState current, boolean project, Execution.Phase phase) {
        if (dynamic != null) return dynamic.execute(actual, current, project);
        if (shapeDependencies == null) {
            var selected = last != null && !requiresShapeValues()
                    && SpecializationInputs.matches(lastSignature.descriptors(), actual, DeviceBuffer::descriptor)
                    ? last : select(shapeInputs.fromDevice(actual, List.of(), null), phase);
            if (!project) return selected.function().execute(current, actual);
            StatefulResult result = null;
            try (var state = current.project(graph.schema())) {
                result = selected.function().execute(state, actual);
                return result;
            } catch (RuntimeException | Error failure) {
                Execution.closeOnFailure(result, failure);
                throw failure;
            }
        }
        StatefulResult result = null;
        // The prelude and a projected main invocation both read the same old state.
        try (var state = current.project(graph.schema());
             var prelude = shapeDependencies.execute(actual, state)) {
            var outputs = prelude.outputs();
            var selected = select(shapeInputs.fromDevice(actual, outputs, shapeDependencies.last.bindings()), phase);
            result = selected.function().execute(project ? state : current, shapeInputs.stagedArguments(actual, outputs));
            return result;
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(result, failure);
            throw failure;
        }
    }

    StatefulFunction selectHost(List<HostValue> actual) {
        return selectHost(null, actual);
    }

    StatefulFunction selectHost(Execution.Phase phase, List<HostValue> actual) {
        if (last != null && !requiresShapeValues()
                && SpecializationInputs.matches(lastSignature.descriptors(), actual, HostValue::descriptor))
            return last.function();
        if (phase != null) {
            InputAdmission.check(phase, inputs, actual, HostValue::descriptor, fixed);
            InputAdmission.checkShapeOperands(phase, actual, HostValue::descriptor, directShapeOperands);
        }
        return select(shapeInputs.fromHost(actual), phase).function();
    }

    private Variant<StatefulFunction> select(Signature key, Execution.Phase phase) {
        if (last != null && lastSignature.equals(key)) return last;
        var selected = cache.get(key);
        if (selected == null) {
            var bindings = phase == null || key.preludeBindings() != null ? key.bind(inputs, fixed)
                    : InputAdmission.bind(phase, inputs, key.descriptors(), fixed);
            var resolved = bindings;
            var specialized = graph;
            if (requiresShapeValues() || prelude) {
                var resolution = shapeInputs.specialize(graph.graph(), bindings, key);
                specialized = new StatefulGraph(resolution.graph(), graph.schema(), graph.bindings(), graph.forwardOutputCount());
                resolved = resolution.bindings();
                bindings = ShapeBindings.empty();
            }
            StatefulProgram module;
            try {
                module = StableHloLowering.lower(specialized, bindings, runtime.device().target(), trace);
            } catch (IllegalArgumentException | ArithmeticException failure) {
                // Diagnose a descriptor-bound shape failure without specializing a successful
                // graph twice or relabeling provider/observer failures on valid graphs.
                if (phase != null && !requiresShapeValues() && !prelude) {
                    InputAdmission.verifySpecialization(phase, specialized, bindings);
                }
                throw failure;
            }
            // Never publish a selected variant until the whole compile succeeds.
            selected = new Variant<>(runtime.compile(module), resolved);
            cache.put(key, selected);
            if (cache.size() > maximum) {
                var eldest = cache.entrySet().iterator();
                var evicted = eldest.next();
                var stale = evicted.getValue().function();
                eldest.remove();
                last = null; lastSignature = null;
                stale.close();
            }
        }
        lastSignature = key;
        last = selected;
        return selected;
    }

    /**
     * Releases owned resources idempotently without closing borrowed runtime/data owners; an active runner must first stop and join.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     */
    @Override public void close() {
        if (dynamic != null) {
            dynamic.close();
            return;
        }
        Throwable failure = null;
        last = null; lastSignature = null;
        for (var variant : cache.values()) {
            try { variant.function().close(); }
            catch (RuntimeException | Error cleanup) { if (failure == null) failure = cleanup; else if (cleanup != failure) failure.addSuppressed(cleanup); }
        }
        cache.clear();
        if (shapeDependencies != null) {
            try { shapeDependencies.close(); }
            catch (RuntimeException | Error cleanup) { if (failure == null) failure = cleanup; else if (cleanup != failure) failure.addSuppressed(cleanup); }
        }
        if (failure instanceof Error error) throw error;
        if (failure != null) throw (RuntimeException) failure;
    }
}
