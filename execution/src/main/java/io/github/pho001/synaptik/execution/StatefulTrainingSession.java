package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.internal.PackagedSource;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.trace.TraceContext;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * An owned interchange training session over a borrowed device runtime. It starts at the exact
 * supplied snapshot, including when reopened from a previous session's artifact. Neither opening
 * nor running a step initializes it implicitly. Numerical state stays on the device between calls.
 * Text and sparse state is held as detached host values. A checked, compilation or readback
 * failure does not publish an incomplete state transition.
 */
public final class StatefulTrainingSession implements AutoCloseable {
    private static final int MAX_SPECIALIZATIONS = 8;
    private final DeviceRuntime runtime;
    private final ModelProgram program;
    private final ModelArtifact packagedOriginal;
    private final StatefulTraining training;
    private final List<AlgorithmPlan> algorithms;
    private final Transition prediction;
    private final StructuredExecution structured;
    private final StructuredGraph structuredGraph;
    private final ShapeBindings shapes;
    private final InputAdmission.StructuredDefaults structuredDefaults;
    private final boolean structuredTensorPorts;
    private final Map<String, StateEntry> predictionDefaults;
    private final Map<String, Value> initialValues;
    private final Map<String, Value> storedValues;
    private DeviceState current;
    private boolean closed;

    StatefulTrainingSession(Execution execution, ModelArtifact artifact) {
        runtime = execution.runtime();
        program = artifact.program();
        packagedOriginal = PackagedSource.originalIfPresent(artifact);
        training = program.statefulTraining().orElseThrow(
                () -> new IllegalStateException("Artifact contains no interchange training program"));
        shapes = new ShapeBindings(program.dimensions());
        var trace = execution.trace();
        algorithms = training.algorithms().stream().map(algorithm -> new AlgorithmPlan(
                algorithm.initialization().map(phase -> plan(phase, shapes, trace)).orElse(null),
                algorithm.update().map(phase -> plan(phase, shapes, trace)).orElse(null))).toList();
        prediction = program.tensorInference().map(graph -> new Transition(graph, shapes, trace)).orElse(null);
        structuredGraph = program.structuredInference().orElse(null);
        structured = structuredGraph == null ? null : new StructuredExecution(runtime, structuredGraph, trace, MAX_SPECIALIZATIONS);
        structuredDefaults = structuredGraph == null ? null : InputAdmission.structuredDefaults(program, structuredGraph);
        structuredTensorPorts = structuredGraph != null
                && structuredGraph.root().inputs().stream().allMatch(port -> port.type() instanceof ValueType.Tensor)
                && structuredGraph.root().outputs().stream().allMatch(port -> port.type() instanceof ValueType.Tensor);
        var defaults = new LinkedHashMap<String, StateEntry>();
        for (var input : program.inputDefaults()) defaults.put(input.name(), schema().entry(input.stateName()));
        predictionDefaults = Map.copyOf(defaults);
        initialValues = StoredValues.decode(training.initialValues());
        storedValues = StoredValues.decode(artifact.storedValues());
        current = runtime.uploadState(artifact.state());
    }

    private PhasePlan plan(StatefulTraining.Phase phase, ShapeBindings shapes, TraceContext trace) {
        return switch (phase) {
            case StatefulTraining.Step step -> new PhasePlan(new Transition(step.graph(),
                    step.dimensions().map(ShapeBindings::new).orElse(shapes), trace), null);
            case StatefulTraining.ValueStep step -> new PhasePlan(null, new ValueTransition(step, trace));
        };
    }

    /** {@return complete state declarations, including immutable baselines} */
    public StateSchema schema() { return training.schema(); }

    /**
     * Restores the reset-source values and runs every initialization graph in declaration order.
     * Later initializers see the results of earlier ones. No part of the reset or initialization
     * sequence becomes visible unless all initialization graphs succeed.
     */
    public void initialize() {
        runtime.withOperation(() -> {
            requireOpen();
            var stagedValues = new LinkedHashMap<>(initialValues);
            Function<String, Value> readValue = name -> {
                var stagedValue = stagedValues.get(name);
                return stagedValue == null ? storedValues.get(name) : stagedValue;
            };
            DeviceState staged = null;
            try {
                if (!training.resetSources().isEmpty()) staged = replaceValues(current, current, training.resetSources());
                for (var algorithm : algorithms) {
                    if (algorithm.initialization() == null) continue;
                    var previousState = staged == null ? current : staged;
                    var plan = algorithm.initialization();
                    var result = plan.tensor() != null ? plan.tensor().run(previousState, List.of())
                            : plan.structured().initialize(previousState, readValue);
                    if (result.next() != null) {
                        var previous = staged;
                        staged = result.next();
                        if (previous != null) previous.close();
                    }
                    stagedValues.putAll(result.storedValues());
                }
            } catch (RuntimeException | Error failure) {
                Execution.closeOnFailure(staged, failure);
                throw failure;
            }
            publish(staged, stagedValues);
            return null;
        });
    }

    /**
     * Executes only the selected update graph, then atomically publishes its bound state updates.
     * @param algorithm zero-based index in {@link StatefulTraining#algorithms()}
     * @param inputs detached tensor arguments in that update step's ordinary input order
     * @return immutable detached public forward results in the step's output order
     * @throws IndexOutOfBoundsException if the algorithm index is outside the training definition
     * @throws IllegalStateException if the algorithm has no update graph or the session is closed
     */
    public List<HostValue> step(int algorithm, List<HostValue> inputs) {
        return step(algorithm, inputs, Map.of());
    }

    /** Runs a tensor step with per-call replacements of named defaulted arguments. */
    public List<HostValue> step(int algorithm, List<HostValue> inputs, Map<String, HostValue> overrides) {
        return runtime.withOperation(() -> {
            requireOpen();
            var update = update(algorithm);
            var arguments = List.copyOf(inputs);
            if (update.tensor() != null) {
                requireNoOverrides(overrides);
                return publish(update.tensor().run(current, arguments));
            }
            return publish(update.structured().runTensor(current, arguments, overrides, storedValues::get));
        });
    }

    /** Runs the selected update with structured arguments and returns its public results. */
    public List<Value> stepValues(int algorithm, List<? extends Value> inputs) {
        return stepValues(algorithm, inputs, Map.of());
    }

    /** Runs the selected update with per-call replacements for its defaulted arguments. */
    public List<Value> stepValues(int algorithm, List<? extends Value> inputs, Map<String, ? extends Value> overrides) {
        return runtime.withOperation(() -> {
            requireOpen();
            var update = update(algorithm);
            if (update.tensor() != null) {
                requireNoOverrides(overrides);
                return List.copyOf(publish(update.tensor().run(current, tensorValues(inputs, "Training step"))));
            }
            return publish(update.structured().run(current, List.copyOf(inputs), overrides, storedValues::get));
        });
    }

    private PhasePlan update(int algorithm) {
        var update = algorithms.get(algorithm).update();
        if (update == null) throw new IllegalStateException("Training algorithm has no update graph: " + algorithm);
        return update;
    }

    private static void requireNoOverrides(Map<String, ? extends Value> overrides) {
        if (!overrides.isEmpty()) throw new IllegalArgumentException("Training step has no overridable inputs");
    }

    private static List<HostValue> tensorValues(List<? extends Value> inputs, String operation) {
        return inputs.stream().map(value -> StructuredTensors.tensor(value, operation)).toList();
    }

    /**
     * Runs tensor inference against the current state; only private inference RNG bindings may advance.
     * @param inputs required tensor arguments in the program's inference input order
     * @return immutable detached public forward results in the program's inference output order
     * @throws IllegalStateException if an inference port is not a tensor; use {@link #predictValues(List)}
     */
    public List<HostValue> predict(List<HostValue> inputs) {
        return predict(inputs, Map.of());
    }

    /** Runs tensor inference with per-call replacements of named defaulted arguments. */
    public List<HostValue> predict(List<HostValue> inputs, Map<String, HostValue> overrides) {
        return runtime.withOperation(() -> {
            requireOpen();
            if (structured == null) return predictTensor(List.copyOf(inputs), overrides);
            if (!structuredTensorPorts) throw new IllegalStateException("Inference has non-tensor ports; use predictValues()");
            return predictStructured(List.copyOf(inputs), overrides, values -> tensorValues(values, "Inference"));
        });
    }

    /**
     * Runs inference against the current state, including structured inference with composite ports.
     * @param inputs required arguments in the program's inference input order
     * @return immutable detached public forward results
     */
    public List<Value> predictValues(List<? extends Value> inputs) {
        return predictValues(inputs, Map.of());
    }

    /** Runs structured or tensor inference with per-call replacements of named defaulted arguments. */
    public List<Value> predictValues(List<? extends Value> inputs, Map<String, ? extends Value> overrides) {
        return runtime.withOperation(() -> {
            requireOpen();
            if (structured != null) return predictStructured(List.copyOf(inputs), overrides, Function.identity());
            return List.copyOf(predictTensor(tensorValues(inputs, "Inference"), overrides));
        });
    }

    private <T extends Value> List<T> predictStructured(List<? extends Value> inputs, Map<String, ? extends Value> overrides,
                                                         Function<List<Value>, List<T>> outputs) {
        InputAdmission.structuredValues(structuredGraph, structuredDefaults, inputs, overrides, shapes);
        DeviceState next = null;
        List<T> detached;
        try (var result = structured.run(inputs, overrides, current, storedValues::get)) {
            detached = outputs.apply(result.outputs());
            next = result.next(current);
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(next, failure);
            throw failure;
        }
        publish(next, Map.of());
        return detached;
    }

    /** {@return a detached snapshot of the current device state; use {@link #artifact()} to include host values} */
    public StateSnapshot snapshot() {
        synchronized (runtime) {
            requireOpen();
            return current.snapshot();
        }
    }

    /** {@return the original program and full current state, ready to save or reopen without resetting} */
    public ModelArtifact artifact() {
        synchronized (runtime) {
            requireOpen();
            return PackagedSource.snapshot(packagedOriginal, program, current.snapshot(), StoredValues.encode(storedValues));
        }
    }

    private List<HostValue> predictTensor(List<HostValue> inputs, Map<String, ? extends Value> overrides) {
        Publications<HostValue> result;
        if (overrides.isEmpty()) {
            prediction.validatePrediction(inputs);
            result = prediction.run(current, inputs);
        } else {
            var replacements = new LinkedHashMap<String, HostValue>(overrides.size());
            for (var override : overrides.entrySet()) {
                var name = override.getKey();
                var entry = predictionDefaults.get(name);
                if (entry == null) throw InputAdmission.unknownOverride(name);
                var value = StructuredTensors.tensor(override.getValue(), "Inference override " + name);
                InputAdmission.requireOverride(name, new ValueType.Tensor(entry.descriptor()), value.descriptor());
                replacements.put(entry.name(), value);
            }
            prediction.validatePrediction(inputs);
            Publications<HostValue> staged = null;
            try (var temporary = withHostValues(current, replacements)) {
                staged = prediction.run(current, temporary, inputs);
            } catch (RuntimeException | Error failure) {
                if (staged != null) Execution.closeOnFailure(staged.next(), failure);
                throw failure;
            }
            result = staged;
        }
        return publish(result);
    }

    private <T extends Value> List<T> publish(Publications<T> result) {
        publish(result.next(), result.storedValues());
        return result.outputs();
    }

    private void publish(DeviceState next, Map<String, Value> hostUpdates) {
        if (!hostUpdates.isEmpty()) storedValues.putAll(hostUpdates);
        if (next == null) return;
        var previous = current;
        current = next;
        previous.close();
    }

    private void requireOpen() {
        runtime.checkAccess();
        if (closed) throw new IllegalStateException("Interchange training session is closed");
    }

    /** Releases owned code and buffer leases; does not close the caller's runtime. */
    @Override public void close() {
        synchronized (runtime) {
            if (!runtime.isClosed()) runtime.checkAccess();
            if (closed) return;
            closed = true;
            Throwable failure = release(current, null);
            current = null;
            failure = release(prediction, failure);
            failure = release(structured, failure);
            for (var algorithm : algorithms) {
                failure = release(algorithm.initialization(), failure);
                failure = release(algorithm.update(), failure);
            }
            if (failure instanceof Error error) throw error;
            if (failure != null) throw (RuntimeException) failure;
        }
    }

    private static Throwable release(AutoCloseable resource, Throwable failure) {
        if (resource == null) return failure;
        if (failure != null) {
            Execution.closeOnFailure(resource, failure);
            return failure;
        }
        try { resource.close(); }
        catch (RuntimeException | Error cleanup) { return cleanup; }
        catch (Exception cleanup) { return new IllegalStateException(cleanup); }
        return null;
    }

    private static DeviceState replaceValues(DeviceState previous, DeviceState source, Map<String, String> links) {
        DeviceState next = null;
        try (var leases = new Leases(links.size())) {
            var replacements = new LinkedHashMap<String, DeviceBuffer>(links.size());
            for (var link : links.entrySet()) replacements.put(link.getKey(), leases.add(source.retain(link.getValue())));
            next = previous.withValues(replacements);
            return next;
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(next, failure);
            throw failure;
        }
    }

    private DeviceState withHostValues(DeviceState previous, Map<String, HostValue> values) {
        return withHostValues(previous, values, Map.of());
    }

    private DeviceState withHostValues(DeviceState previous, Map<String, HostValue> values, Map<String, DeviceBuffer> rngUpdates) {
        if (values.isEmpty()) return rngUpdates.isEmpty() ? null : previous.withValues(rngUpdates);
        DeviceState next = null;
        try (var leases = new Leases(values.size())) {
            var replacements = LinkedHashMap.<String, DeviceBuffer>newLinkedHashMap(values.size() + rngUpdates.size());
            replacements.putAll(rngUpdates);
            for (var entry : values.entrySet()) {
                var value = entry.getValue();
                replacements.put(entry.getKey(), leases.add(runtime.upload(previous.device(), value.descriptor(), value.data())));
            }
            next = previous.withValues(replacements);
            return next;
        } catch (RuntimeException | Error failure) {
            Execution.closeOnFailure(next, failure);
            throw failure;
        }
    }

    private static void requireDescriptor(StateEntry entry, HostValue value) {
        if (!entry.descriptor().equals(value.descriptor()) || entry.byteSize() != value.data().byteSize()) {
            throw new IllegalArgumentException("State replacement descriptor or byte size differs: " + entry.name());
        }
    }

    private record AlgorithmPlan(PhasePlan initialization, PhasePlan update) {}
    private record PhasePlan(Transition tensor, ValueTransition structured) implements AutoCloseable {
        @Override public void close() {
            if (tensor != null) tensor.close();
            else structured.close();
        }
    }
    private record Publications<T extends Value>(List<T> outputs, DeviceState next, Map<String, Value> storedValues) {
        Publications(List<T> outputs, DeviceState next) { this(outputs, next, Map.of()); }
    }
    private record Leases(List<DeviceBuffer> buffers) implements AutoCloseable {
        Leases(int size) { this(new ArrayList<>(size)); }
        DeviceBuffer add(DeviceBuffer buffer) { buffers.add(buffer); return buffer; }
        @Override public void close() { Execution.closeInputs(buffers, null); }
    }

    private final class ValueTransition implements AutoCloseable {
        private final StatefulTraining.ValueStep step;
        private final StructuredExecution execution;
        private final boolean tensorOutputs;

        ValueTransition(StatefulTraining.ValueStep step, TraceContext trace) {
            this.step = step;
            execution = new StructuredExecution(runtime, step.graph(), trace, MAX_SPECIALIZATIONS);
            tensorOutputs = step.graph().root().outputs().subList(0, step.publicOutputCount()).stream()
                    .allMatch(port -> port.type() instanceof ValueType.Tensor);
        }

        Publications<Value> initialize(DeviceState previous, Function<String, Value> readValue) {
            return run(previous, List.of(), Map.of(), readValue);
        }

        Publications<HostValue> runTensor(DeviceState previous, List<HostValue> inputs, Map<String, HostValue> overrides,
                                           Function<String, Value> readValue) {
            if (!tensorOutputs) throw new IllegalStateException("Training step has non-tensor outputs; use stepValues()");
            return run(previous, inputs, overrides, readValue, values -> tensorValues(values, "Training step"));
        }

        Publications<Value> run(DeviceState previous, List<? extends Value> inputs,
                                Map<String, ? extends Value> overrides, Function<String, Value> readValue) {
            return run(previous, inputs, overrides, readValue, List::copyOf);
        }

        private <T extends Value> Publications<T> run(DeviceState previous, List<? extends Value> inputs,
                                                       Map<String, ? extends Value> overrides, Function<String, Value> readValue,
                                                       Function<List<Value>, List<T>> publicResults) {
            DeviceState next = null;
            try (var result = execution.run(inputs, overrides, previous, readValue)) {
                var values = result.outputs();
                var outputs = publicResults.apply(values.subList(0, step.publicOutputCount()));
                if (step.updates().isEmpty()) {
                    next = result.next(previous);
                    return new Publications<>(outputs, next);
                }
                var numeric = new LinkedHashMap<String, HostValue>();
                var host = new LinkedHashMap<String, Value>();
                for (var update : step.updates().entrySet()) {
                    String name = update.getKey();
                    var value = values.get(update.getValue());
                    var oldValue = readValue.apply(name);
                    if (oldValue != null) {
                        if (!oldValue.type().equals(value.type()))
                            throw new IllegalArgumentException("Training result type or shape differs for stored state: " + name);
                        host.put(name, value);
                        continue;
                    }
                    var stored = switch (value) {
                        case HostValue tensor -> tensor;
                        case ComplexTensorValue complex -> complex.interleaved();
                        default -> throw new IllegalArgumentException("Training result cannot replace state: " + name);
                    };
                    requireDescriptor(previous.schema().entry(name), stored);
                    numeric.put(name, stored);
                }
                next = withHostValues(previous, numeric, result.rngUpdates());
                return new Publications<>(outputs, next, host);
            } catch (RuntimeException | Error failure) {
                Execution.closeOnFailure(next, failure);
                throw failure;
            }
        }

        @Override public void close() { execution.close(); }
    }

    private final class Transition implements AutoCloseable {
        private final StatefulSpecializations variants;
        private final boolean projected;
        private final boolean writesState;
        private final Map<String, String> links;

        Transition(StatefulGraph graph, ShapeBindings shapes, TraceContext trace) {
            variants = new StatefulSpecializations(runtime, graph, shapes, trace, MAX_SPECIALIZATIONS);
            projected = !graph.schema().equals(training.schema());
            var updates = new LinkedHashMap<String, String>();
            boolean writes = false;
            for (int i = 0; i < graph.bindings().size(); i++) {
                if (graph.bindings().get(i).updateIndex().isEmpty()) continue;
                writes = true;
                String name = graph.schema().entries().get(i).name();
                updates.put(name, name);
            }
            writesState = writes;
            links = Map.copyOf(updates);
        }

        void validatePrediction(List<HostValue> inputs) {
            variants.validate(Execution.Phase.INFERENCE, variants.inputs(), inputs.stream().map(HostValue::descriptor).toList());
        }

        Publications<HostValue> run(DeviceState previous, List<HostValue> inputs) {
            return run(previous, previous, inputs);
        }

        Publications<HostValue> run(DeviceState previous, DeviceState executionState, List<HostValue> inputs) {
            if (inputs.size() != variants.inputs().size()) throw new IllegalArgumentException("Training graph input count mismatch");
            DeviceState next = null;
            try (var uploaded = inputs.isEmpty() ? null : new Leases(inputs.size())) {
                List<DeviceBuffer> arguments = List.of();
                if (uploaded != null) {
                    for (var input : inputs) uploaded.add(runtime.upload(executionState.device(), input.descriptor(), input.data()));
                    arguments = uploaded.buffers();
                }
                try (var result = projected ? variants.executeProjected(arguments, executionState)
                        : variants.execute(arguments, executionState)) {
                    var publications = result.outputs();
                    List<HostValue> outputs = List.of();
                    if (!publications.isEmpty()) {
                        var detached = new ArrayList<HostValue>(publications.size());
                        for (var output : publications) detached.add(HostValue.adopt(output.descriptor(), output.toHost()));
                        outputs = List.copyOf(detached);
                    }
                    if (writesState) {
                        next = projected || previous != executionState
                                ? replaceValues(previous, result.nextState(), links) : result.takeState();
                    }
                    return new Publications<>(outputs, next);
                }
            } catch (RuntimeException | Error failure) {
                Execution.closeOnFailure(next, failure);
                throw failure;
            }
        }

        @Override public void close() { variants.close(); }
    }
}
