package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.execution.SpecializationInputs.Variant;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.runtime.CompiledFunction;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.ExecutionResult;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.function.Function;

/**
 * Frozen logical function specialized to actual typed inputs through bounded native code leases.
 *
 * <p>Capture happens once; concrete descriptors infer consistent named dimensions and select a bounded compiled-signature cache. Eviction releases code leases, not detached host results or caller buffers. This is concrete specialization rather than a promise of dynamic native shapes or universal backend support.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class PolymorphicFunction implements AutoCloseable {
    private final DeviceRuntime runtime;
    private final CapturedGraph graph;
    private final ShapeBindings fixed;
    private final TraceContext trace;
    private final int maximum;
    private final List<TensorDescriptor> inputs;
    private final SpecializationInputs shapeInputs;
    private final PolymorphicFunction shapeDependencies;
    private final DynamicRegions dynamic;
    private final boolean prelude;
    private final LinkedHashMap<SpecializationInputs.Signature, Variant<CompiledFunction>> cache =
            new LinkedHashMap<>(8, .75f, true);
    private SpecializationInputs.Signature lastSignature;
    private Variant<CompiledFunction> last;
    private boolean closed;

    PolymorphicFunction(DeviceRuntime runtime, CapturedGraph graph, ShapeBindings fixed, TraceContext trace, int maximum) {
        this(runtime, graph, fixed, trace, maximum, false);
    }

    private PolymorphicFunction(DeviceRuntime runtime, CapturedGraph graph, ShapeBindings fixed, TraceContext trace,
                                int maximum, boolean prelude) {
        if (maximum <= 0) throw new IllegalArgumentException("Specialization bound must be positive");
        this.runtime = runtime; this.graph = graph; this.fixed = fixed; this.trace = trace; this.maximum = maximum;
        this.prelude = prelude;
        this.inputs = graph.graph().inputs().stream().map(value -> graph.graph().value(value).descriptor()).toList();
        dynamic = DynamicRegions.required(graph) ? new DynamicRegions(runtime, graph, fixed, trace, maximum) : null;
        shapeInputs = dynamic == null ? new SpecializationInputs(runtime, graph, graph.graph().inputs()) : null;
        var dependencies = shapeInputs == null ? null : shapeInputs.dependencies();
        shapeDependencies = dependencies == null ? null : new PolymorphicFunction(runtime, dependencies, fixed, trace, maximum, true);
    }

    /**
     * Returns ordered logical transient input declarations; a source representative does not vary with its cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return the immutable ordered transient ABI declarations
     */
    public List<TensorDescriptor> inputDescriptors() { return inputs; }
    /**
     * Returns the positive upper bound on retained concrete compiled signatures.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return the configured positive maximum number of retained concrete compiled signatures
     */
    public int maxSpecializations() { return maximum; }
    /**
     * Returns the number of currently retained compiled concrete signatures, not a lifetime compilation count.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return the number of currently retained concrete compiled signatures
     */
    public int specializationCount() {
        synchronized (runtime) { return dynamic == null ? cache.size() : dynamic.specializationCount(); }
    }
    /**
     * Reports whether this lease is closed or its borrowed runtime is unavailable.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return true when this lease is closed or its borrowed runtime has closed
     */
    public boolean isClosed() { synchronized (runtime) { return closed || runtime.isClosed(); } }

    /**
     * Selects the concrete compiled signature and returns an owned execution result while borrowing device argument leases.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param arguments caller-owned device argument leases in exact ABI order; execution does not transfer ownership of them
     * @return owned forward/gradient publications for the selected concrete signature
     */
    public ExecutionResult execute(List<DeviceBuffer> arguments) {
        return runtime.withOperation(() -> {
            requireOpen();
            if (dynamic != null) return dynamic.execute(arguments);
            if (shapeDependencies != null) return executeStaged(arguments);
            var selected = last != null && !shapeInputs.hasValues()
                    && SpecializationInputs.matches(lastSignature.descriptors(), arguments, DeviceBuffer::descriptor)
                    ? last : select(shapeInputs.fromDevice(arguments, List.of(), null));
            return selected.function().execute(arguments);
        });
    }

    private ExecutionResult executeStaged(List<DeviceBuffer> arguments) {
        ExecutionResult result = null;
        try (var prelude = shapeDependencies.execute(arguments)) {
            var outputs = prelude.forwardOutputs();
            var selected = select(shapeInputs.fromDevice(arguments, outputs, shapeDependencies.last.bindings()));
            result = selected.function().execute(shapeInputs.stagedArguments(arguments, outputs));
            return result;
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(result, failure);
            throw failure;
        }
    }

    private Variant<CompiledFunction> select(SpecializationInputs.Signature key) {
        if (last != null && lastSignature.equals(key)) return last;
        var selected = cache.get(key);
        if (selected == null) {
            var bindings = key.bind(inputs, fixed);
            var specialized = graph;
            var resolved = bindings;
            if (shapeInputs.hasValues() || prelude) {
                var resolution = shapeInputs.specialize(graph, bindings, key);
                specialized = resolution.graph();
                resolved = resolution.bindings();
                bindings = ShapeBindings.empty();
            }
            var module = StableHloLowering.lower(specialized, bindings, runtime.device().target(), trace);
            selected = new Variant<>(runtime.compile(module), resolved);
            cache.put(key, selected);
            if (cache.size() > maximum) {
                var iterator = cache.entrySet().iterator();
                var stale = iterator.next().getValue();
                iterator.remove();
                last = null;
                lastSignature = null;
                stale.function().close();
            }
        }
        last = selected;
        lastSignature = key;
        return selected;
    }

    /**
     * Explicit typed host convenience; returned publications own detached host bytes.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param values detached host transient arguments in exact ABI order; all descriptors are validated before upload
     * @return detached forward/gradient publications in ABI order
     */
    public List<HostValue> run(List<HostValue> values) {
        return withHostResult(values, result -> List.copyOf(downloadOutputs(result)));
    }

    <T> T withHostResult(List<HostValue> values, Function<ExecutionResult, T> read) {
        return runtime.withOperation(() -> {
            requireOpen();
            var actual = List.copyOf(values);
            CompiledFunction selected = null;
            if (shapeInputs != null && !shapeInputs.hasComputedValues()) {
                var variant = last != null && !shapeInputs.hasValues()
                        && SpecializationInputs.matches(lastSignature.descriptors(), actual, HostValue::descriptor)
                        ? last : select(shapeInputs.fromHost(actual));
                selected = variant.function();
            } else {
                ShapeBindings.infer(inputs, actual.stream().map(HostValue::descriptor).toList(), fixed);
            }
            var uploaded = new ArrayList<DeviceBuffer>(actual.size());
            Throwable primary = null;
            try {
                for (HostValue value : actual) uploaded.add(runtime.upload(value.descriptor(), value.data()));
                try (var result = selected == null ? execute(uploaded) : selected.execute(uploaded)) {
                    return read.apply(result);
                }
            } catch (RuntimeException | Error failure) { primary = failure; throw failure; }
            finally { Execution.closeInputs(uploaded, primary); }
        });
    }

    static List<HostValue> downloadOutputs(ExecutionResult result) {
        var physical = result.outputs();
        var outputs = new ArrayList<HostValue>(physical.size());
        for (DeviceBuffer output : physical) outputs.add(HostValue.adopt(output.descriptor(), output.toHost()));
        return outputs;
    }

    /**
     * Releases all retained concrete compiled specializations idempotently, without closing the borrowed runtime or caller input buffers.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     */
    @Override public void close() {
        synchronized (runtime) {
            if (!runtime.isClosed()) runtime.checkAccess();
            if (closed) return;
            closed = true; last = null; lastSignature = null;
            if (dynamic != null) {
                dynamic.close();
                return;
            }
            Throwable failure = null;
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

    private void requireOpen() {
        runtime.checkAccess();
        if (closed) throw new IllegalStateException("Polymorphic function is closed");
    }
}
