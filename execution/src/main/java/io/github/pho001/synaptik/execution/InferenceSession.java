package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.runtime.StatefulFunction;
import io.github.pho001.synaptik.runtime.StatefulResult;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.trace.TraceContext;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Function;
import java.util.function.Supplier;

/**
 * Owns compiled inference code and device state; borrows runtime/inputs, callers own results.
 *
 * <p>Arguments remain borrowed, result publications have independently owned leases, and detached host results survive session/runtime closure. Restore requires exact inference schema and uploads replacement values before releasing the previous version. No inference call changes a mutable Model mode or performs optimizer updates.</p>
 * Successful inference commits any private RNG successor. Snapshots, restore and saved artifacts
 * include that stream position.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class InferenceSession implements AutoCloseable {
    private final DeviceRuntime runtime;
    private final StatefulFunction function;
    private final StatefulSpecializations variants;
    private final StructuredExecution structured;
    private final ModelProgram program;
    private final StateSchema activeSchema;
    private final StateSnapshot retained;
    private final List<TensorDescriptor> inputs;
    private final List<ValueType> inputTypes;
    private final List<ValueType> outputTypes;
    private final boolean compositePorts;
    private final Map<String, StateEntry> overrideSlots;
    private final List<String> updatedSlots;
    private final Map<String, Value> storedValues;
    private final ShapeBindings structuredConstraints;
    private final StructuredGraph structuredGraph;
    private final InputAdmission.StructuredDefaults structuredDefaults;
    private DeviceState current;
    private boolean closed;

    // The calling builder holds the runtime operation through capture, lowering, and compilation.
    static InferenceSession open(Execution execution, ModelProgram program, Supplier<DeviceState> initialization,
                                 StateSnapshot retained, Map<String, StoredValue> storedValues,
                                 ShapeBindings shapes, int maximum) {
        var runtime = execution.runtime();
        var structured = program.structuredInference().orElse(null);
        StatefulFunction function = null;
        DeviceState state = null;
        try {
            if (structured == null && !StatefulSpecializations.needsSpecialization(program.inference(), shapes)) {
                var module = StableHloLowering.lower(program.inference(), shapes, runtime.device().target(), execution.trace());
                function = runtime.compile(module);
            }
            state = initialization.get();
            if (structured != null) {
                return new InferenceSession(runtime, state, program, structured, storedValues, shapes, execution.trace(), maximum);
            }
            if (function != null) return new InferenceSession(runtime, function, state, program, retained);
            return new InferenceSession(runtime, state, program, retained, shapes, execution.trace(), maximum);
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(state, failure);
            Execution.closeOnFailure(function, failure);
            throw failure;
        }
    }

    private InferenceSession(DeviceRuntime runtime, StatefulFunction function, DeviceState current, ModelProgram program,
                     StateSnapshot retained) {
        this.runtime = runtime;
        this.function = function;
        this.variants = null;
        this.structured = null;
        this.compositePorts = false;
        this.current = current;
        this.activeSchema = current.schema();
        this.retained = retained;
        this.program = program;
        this.overrideSlots = overrideSlots(program);
        this.updatedSlots = updatedSlots(program);
        this.storedValues = Map.of();
        this.structuredConstraints = null;
        this.structuredGraph = null;
        this.structuredDefaults = null;
        var module = function.module();
        var state = new boolean[module.module().inputs().size()];
        for (var binding : module.bindings()) state[binding.inputIndex()] = true;
        var descriptors = new ArrayList<TensorDescriptor>();
        for (int i = 0; i < state.length; i++) if (!state[i]) descriptors.add(module.module().inputs().get(i));
        inputs = List.copyOf(descriptors);
        inputTypes = inputs.stream().<ValueType>map(ValueType.Tensor::new).toList();
        var physical = module.module();
        outputTypes = physical.forwardResults().subList(0, module.forwardOutputCount()).stream()
                .<ValueType>map(i -> new ValueType.Tensor(physical.outputs().get(i))).toList();
    }

    InferenceSession(DeviceRuntime runtime, DeviceState current, ModelProgram program, StateSnapshot retained,
                     ShapeBindings fixed, TraceContext trace, int maximum) {
        this.runtime = runtime;
        this.function = null;
        this.structured = null;
        this.compositePorts = false;
        this.current = current;
        this.activeSchema = current.schema();
        this.retained = retained;
        this.program = program;
        this.overrideSlots = overrideSlots(program);
        this.updatedSlots = updatedSlots(program);
        this.storedValues = Map.of();
        this.structuredConstraints = null;
        this.structuredGraph = null;
        this.structuredDefaults = null;
        var declaredOutputs = program.outputTypes();
        this.outputTypes = fixed.dimensions().isEmpty() ? declaredOutputs
                : declaredOutputs.stream().map(type -> bindOutput(type, fixed)).toList();
        this.variants = new StatefulSpecializations(runtime, program.inference(), fixed, trace, maximum);
        this.inputs = variants.inputs();
        this.inputTypes = inputs.stream().<ValueType>map(ValueType.Tensor::new).toList();
    }

    InferenceSession(DeviceRuntime runtime, DeviceState current, ModelProgram program, StructuredGraph graph,
                     Map<String, StoredValue> storedValues, ShapeBindings constraints, TraceContext trace, int maximum) {
        this.runtime = runtime;
        this.function = null;
        this.variants = null;
        this.current = current;
        this.activeSchema = current.schema();
        this.retained = null;
        this.program = program;
        this.overrideSlots = Map.of();
        this.updatedSlots = List.of();
        this.storedValues = StoredValues.decode(storedValues);
        this.structuredConstraints = constraints;
        this.structuredGraph = graph;
        this.structuredDefaults = InputAdmission.structuredDefaults(program, graph);
        this.structured = new StructuredExecution(runtime, graph, trace, maximum);
        this.inputTypes = program.inputTypes();
        this.outputTypes = program.outputTypes();
        this.inputs = inputTypes.stream().allMatch(ValueType.Tensor.class::isInstance)
                ? inputTypes.stream().map(type -> ((ValueType.Tensor) type).descriptor()).toList() : null;
        this.compositePorts = inputs == null || outputTypes.stream().anyMatch(type -> !(type instanceof ValueType.Tensor));
    }

    private static ValueType bindOutput(ValueType type, ShapeBindings fixed) {
        var descriptor = ((ValueType.Tensor) type).descriptor();
        var shape = descriptor.shape();
        if (!shape.isRanked() || shape.isFullyStatic()) return type;
        var extents = new long[shape.rank()];
        for (int axis = 0; axis < extents.length; axis++) {
            var extent = fixed.knownExtent(shape.dimension(axis));
            if (extent.isEmpty()) return type;
            extents[axis] = extent.getAsLong();
        }
        return new ValueType.Tensor(descriptor.withShape(Shape.of(extents)));
    }

    /**
     * Reports whether this session specializes one frozen graph over admitted concrete argument signatures.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return true when concrete signatures select from a bounded specialization cache
     */
    public boolean isPolymorphic() { return variants != null || structured != null; }

    /**
     * Returns the complete named schema represented by this step/session, including generated training slots where applicable.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return the complete exact named state schema represented by this object
     */
    public StateSchema schema() { return activeSchema; }
    /**
     * Returns ordered logical transient input declarations; a source representative does not vary with its cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return the immutable ordered transient ABI declarations
     */
    public List<TensorDescriptor> inputDescriptors() {
        if (inputs == null) throw new IllegalStateException("Inference has composite inputs; use inputTypes()");
        return inputs;
    }

    /** {@return ordered logical types of the required arguments} */
    public List<ValueType> inputTypes() { return inputTypes; }

    /**
     * Returns the ordered inference publication types. Tensor graphs report fully resolved shapes when known at session
     * creation. Structured graphs report their root declarations, even when runtime constraints fix an extent.
     * @return the ordered logical output types
     */
    public List<ValueType> outputTypes() { return outputTypes; }
    /**
     * Returns tensor-free frozen program metadata; core training sessions without an inference graph cannot export it.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return the immutable tensor-free frozen program metadata
     */
    public ModelProgram program() { return program; }
    /**
     * Reports whether this lease is closed or its borrowed runtime is unavailable.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return true when this lease is closed or its borrowed runtime has closed
     */
    public boolean isClosed() { synchronized (runtime) { return closed || runtime.isClosed(); } }

    /**
     * Returned publications may outlive this session. For stochastic programs the session
     * claims the private next state, so it is not available from the returned result.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param inputs caller-owned live device buffers in exact transient ABI order; no argument ownership is transferred
     * @return owned result publications (and an independently retained state only for read-only programs)
     * @throws IllegalStateException if the session runs a structured graph; use {@link #runValues(List)}
     */
    public StatefulResult infer(List<DeviceBuffer> inputs) {
        return runtime.withOperation(() -> {
            requireOpen();
            requireTensorPorts();
            if (structured != null) throw new IllegalStateException("Structured inference requires host values; use runValues()");
            StatefulResult result;
            if (variants != null) result = variants.infer(inputs, current);
            else {
                InputAdmission.check(Execution.Phase.INFERENCE, this.inputs, inputs, DeviceBuffer::descriptor);
                result = function.execute(current, inputs);
            }
            try {
                commit(result);
                return result;
            } catch (RuntimeException | Error failure) {
                try { result.close(); }
                catch (Throwable cleanup) { if (cleanup != failure) failure.addSuppressed(cleanup); }
                throw failure;
            }
        });
    }

    /**
     * Host convenience; resolves and validates the input signature before uploading any input.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param values detached host transient arguments in exact ABI order; all descriptors are validated before upload
     * @return detached forward publications in ABI order
     * @throws IllegalStateException if any public port is composite; use {@link #runValues(List)}
     */
    public List<HostValue> run(List<HostValue> values) {
        return runtime.withOperation(() -> {
            requireOpen();
            requireTensorPorts();
            if (structured != null) return runStructured(List.copyOf(values), Map.of(), InferenceSession::tensorValues);
            return runHost(List.copyOf(values), Map.of());
        });
    }

    /**
     * Runs inference on detached arguments in {@link #inputTypes()} order. A bare value
     * supplied for an optional port is treated as present.
     * @param values required tensor, sequence or optional arguments
     * @return immutable detached publications in {@link #outputTypes()} order
     */
    public List<Value> runValues(List<? extends Value> values) {
        return runValues(values, Map.of());
    }

    /**
     * Runs inference with per-call replacements of defaulted public inputs.
     *
     * @param values required arguments in {@link #inputTypes()} order
     * @param overrides named defaulted inputs, each with the exact default's logical type and shape
     * @return immutable detached results in {@link #outputTypes()} order
     * @throws IllegalArgumentException if an override is not a defaulted input or does not match its type
     */
    public List<Value> runValues(List<? extends Value> values, Map<String, ? extends Value> overrides) {
        Objects.requireNonNull(overrides, "overrides");
        return runtime.withOperation(() -> {
            requireOpen();
            if (structured != null) return runStructured(List.copyOf(values), overrides, Function.identity());
            return List.copyOf(runHost(tensorValues(values), hostOverrides(overrides)));
        });
    }

    private static List<HostValue> tensorValues(List<? extends Value> values) {
        return values.stream().map(value -> StructuredTensors.tensor(Objects.requireNonNull(value, "value"), "Inference")).toList();
    }

    private void requireTensorPorts() {
        if (compositePorts) throw new IllegalStateException("Inference has composite ports; use runValues()");
    }

    /**
     * Runs inference with per-call replacements for named public inputs that have defaults.
     * All argument descriptors are checked before upload. An override never changes the session's
     * default, including when the call commits a private RNG successor.
     * @param values detached required arguments in the same order as {@link #run(List)}
     * @param overrides optional subset of named defaulted inputs with detached values of the exact declared descriptors
     * @return detached forward publications in ABI order
     * @throws IllegalArgumentException if a name is not overridable or an argument descriptor differs
     */
    public List<HostValue> run(List<HostValue> values, Map<String, HostValue> overrides) {
        Objects.requireNonNull(overrides, "overrides");
        if (overrides.isEmpty()) return run(values);
        return runtime.withOperation(() -> {
            requireOpen();
            requireTensorPorts();
            if (structured != null) return runStructured(List.copyOf(values), overrides, InferenceSession::tensorValues);
            return runHost(List.copyOf(values), hostOverrides(overrides));
        });
    }

    private <T extends Value> List<T> runStructured(List<? extends Value> values, Map<String, ? extends Value> overrides,
                                                     Function<List<Value>, List<T>> outputs) {
        InputAdmission.structuredValues(structuredGraph, structuredDefaults, values, overrides, structuredConstraints);
        DeviceState next = null;
        List<T> detached;
        try (var result = structured.run(values, overrides, current, storedValues::get)) {
            detached = outputs.apply(result.outputs());
            next = result.next(current);
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(next, failure);
            throw failure;
        }
        if (next != null) replaceCurrent(next);
        return detached;
    }

    private Map<String, HostValue> hostOverrides(Map<String, ? extends Value> overrides) {
        if (overrides.isEmpty()) return Map.of();
        var replacements = new LinkedHashMap<String, HostValue>(overrides.size());
        for (var entry : overrides.entrySet()) {
            String name = entry.getKey();
            var slot = overrideSlots.get(name);
            if (slot == null) throw InputAdmission.unknownOverride(name);
            var value = StructuredTensors.tensor(Objects.requireNonNull(entry.getValue(), "override value"), "Inference override " + name);
            InputAdmission.requireOverride(name, new ValueType.Tensor(slot.descriptor()), value.descriptor());
            if (replacements.putIfAbsent(slot.name(), value) != null) {
                throw new IllegalArgumentException("Duplicate inference override: " + name);
            }
        }
        return replacements;
    }

    private List<HostValue> runHost(List<HostValue> actual, Map<String, HostValue> replacements) {
        StatefulFunction selected = function;
        if (variants != null && variants.needsComputedShapeValues()) {
            variants.validate(Execution.Phase.INFERENCE, inputs, actual.stream().map(HostValue::descriptor).toList());
        } else if (variants != null) {
            selected = variants.selectHost(Execution.Phase.INFERENCE, actual);
        } else {
            InputAdmission.check(Execution.Phase.INFERENCE, inputs, actual, HostValue::descriptor);
        }
        boolean hasOverrides = !replacements.isEmpty();
        var leases = new ArrayList<DeviceBuffer>(actual.size() + replacements.size()
                + (hasOverrides ? updatedSlots.size() : 0));
        Throwable primary = null;
        try {
            for (var value : actual) leases.add(runtime.upload(value.descriptor(), value.data()));
            DeviceState overrideState = null;
            if (hasOverrides) {
                var uploaded = new LinkedHashMap<String, DeviceBuffer>(replacements.size());
                for (var entry : replacements.entrySet()) {
                    var value = entry.getValue();
                    var buffer = runtime.upload(value.descriptor(), value.data());
                    leases.add(buffer);
                    uploaded.put(entry.getKey(), buffer);
                }
                overrideState = current.withValues(uploaded);
            }
            try (var temporary = overrideState;
                 var result = execute(selected, hasOverrides ? leases.subList(0, actual.size()) : leases,
                         hasOverrides ? temporary : current)) {
                var outputs = new ArrayList<HostValue>(result.outputs().size());
                for (var output : result.outputs()) outputs.add(HostValue.adopt(output.descriptor(), output.toHost()));
                var detached = List.copyOf(outputs);
                if (hasOverrides) commitOverrides(result, leases);
                else commit(result);
                return detached;
            }
        } catch (RuntimeException | Error failure) {
            primary = failure;
            throw failure;
        } finally {
            Execution.closeInputs(leases, primary);
        }
    }

    private static Map<String, StateEntry> overrideSlots(ModelProgram program) {
        var defaults = program.inputDefaults();
        if (defaults.isEmpty()) return Map.of();
        var slots = new HashMap<String, StateEntry>(defaults.size());
        for (var input : defaults) slots.put(input.name(), program.inference().schema().entry(input.stateName()));
        return slots;
    }

    private static List<String> updatedSlots(ModelProgram program) {
        var graph = program.inference();
        var entries = graph.schema().entries();
        var bindings = graph.bindings();
        var names = new ArrayList<String>();
        for (int i = 0; i < bindings.size(); i++) {
            if (bindings.get(i).updateIndex().isPresent()) names.add(entries.get(i).name());
        }
        return List.copyOf(names);
    }

    private StatefulResult execute(StatefulFunction selected, List<DeviceBuffer> inputs, DeviceState state) {
        return selected == null ? variants.execute(inputs, state) : selected.execute(state, inputs);
    }

    private void commit(StatefulResult result) {
        if (!updatedSlots.isEmpty()) replaceCurrent(result.takeState());
    }

    private void commitOverrides(StatefulResult result, List<DeviceBuffer> leases) {
        if (updatedSlots.isEmpty()) return;
        // The result also retains the call's overrides. Take only the updated RNG slots.
        var successor = result.nextState();
        var updates = new LinkedHashMap<String, DeviceBuffer>(updatedSlots.size());
        for (String name : updatedSlots) {
            var update = successor.retain(name);
            leases.add(update);
            updates.put(name, update);
        }
        replaceCurrent(current.withValues(updates));
    }

    private void replaceCurrent(DeviceState next) {
        DeviceState previous = current;
        current = next;
        previous.close();
    }

    /**
     * Explicitly downloads the inference device state. Use {@link #artifact()} to include retained host values.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return a detached exact-schema copy of all current inference-required named state values
     */
    public StateSnapshot snapshot() {
        synchronized (runtime) {
            requireOpen();
            return current.snapshot();
        }
    }

    /**
     * Replacement uploads fully before releasing the prior version.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param values detached values whose named schema exactly matches the inference state declaration
     */
    public void restore(StateSnapshot values) {
        synchronized (runtime) {
            requireOpen();
            Objects.requireNonNull(values, "values");
            if (!schema().equals(values.schema())) throw new IllegalArgumentException("Restore requires the exact inference schema");
            replaceCurrent(runtime.uploadState(values));
        }
    }

    /**
     * Explicitly downloads the complete state required by this session's frozen artifact program.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return a detached artifact containing this frozen program and its complete current state
     */
    public ModelArtifact artifact() {
        synchronized (runtime) {
            requireOpen();
            var state = current.snapshot();
            if (retained != null) {
                var values = new HashMap<String, MemorySegment>();
                for (var entry : state.schema().entries()) values.put(entry.name(), state.data(entry.name()));
                for (var entry : retained.schema().entries()) values.put(entry.name(), retained.data(entry.name()));
                state = StateSnapshot.copyOf(program.schema(), values);
            }
            return new ModelArtifact(program, state, StoredValues.encode(storedValues));
        }
    }

    /**
     * Publishes a bounded document using current detached program/state; default-limits overloads delegate to their explicit-limits form.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public void save(Path path) throws IOException { save(path, ArtifactLimits.defaults()); }
    /**
     * Publishes a bounded document using current detached program/state; default-limits overloads delegate to their explicit-limits form.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public void save(Path path, ArtifactLimits limits) throws IOException { Artifacts.save(path, artifact(), limits); }

    /**
     * Releases this session's compiled code and state leases idempotently; caller-owned runtime and input buffers remain borrowed.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     */
    @Override public void close() {
        synchronized (runtime) {
            if (!runtime.isClosed()) runtime.checkAccess();
            if (closed) return;
            closed = true;
            Throwable failure = null;
            try { current.close(); }
            catch (RuntimeException | Error cleanup) { failure = cleanup; }
            try {
                if (structured != null) structured.close();
                else if (variants != null) variants.close();
                else function.close();
            } catch (RuntimeException | Error cleanup) {
                if (failure == null) failure = cleanup;
                else if (failure != cleanup) failure.addSuppressed(cleanup);
            }
            if (failure instanceof Error error) throw error;
            if (failure != null) throw (RuntimeException) failure;
        }
    }

    private void requireOpen() {
        runtime.checkAccess();
        if (closed) throw new IllegalStateException("Inference session is closed");
    }
}
