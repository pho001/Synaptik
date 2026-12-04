package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Frozen, graph-defined training over one named state, without an implied optimizer or objective.
 * Initialization first restores all named baselines, then runs initialization steps in algorithm
 * declaration order. Each step reads the previous values of its graph's exact state subset and
 * writes its bound update publications simultaneously. Different initialization steps may overwrite
 * the same slot in declaration order; at most one algorithm update may write each slot.
 *
 * @param schema complete state, including the inference projection, training-only entries and immutable baselines
 * @param resetSources mutable destination to immutable buffer source, with exact descriptor equality
 * @param algorithms algorithms in declaration order, addressed by zero-based index, not by name
 * @param initialValues immutable baselines of named text and sparse state slots
 */
public record StatefulTraining(StateSchema schema, Map<String, String> resetSources, List<Algorithm> algorithms,
                               Map<String, StoredValue> initialValues) {
    /** Creates training with only raw device-state slots. */
    public StatefulTraining(StateSchema schema, Map<String, String> resetSources, List<Algorithm> algorithms) {
        this(schema, resetSources, algorithms, Map.of());
    }

    /** Starts a native program over a complete device-state schema. */
    public static Builder builder(StateSchema schema) { return new Builder(schema); }

    /**
     * Captures a tensor phase; the input and publication maps are traversed in iteration order.
     * A write reuses an existing publication only when it refers to the very same tensor.
     */
    public static Step capture(StateSchema schema, Map<String, Tensor> inputs, Map<String, Tensor> reads,
                               Map<String, Tensor> publications, Map<String, Tensor> writes) {
        var formals = new ArrayList<>(inputs.values());
        for (var entry : schema.entries())
            formals.add(Objects.requireNonNull(reads.get(entry.name()), "state input: " + entry.name()));
        boolean privateOnly = publications.isEmpty();
        if (privateOnly && writes.isEmpty())
            throw new IllegalArgumentException("Tensor training capture requires a publication or a state write");
        var roots = privateOnly ? List.of(writes.values().iterator().next()) : List.copyOf(publications.values());
        var graph = StateCapture.capture(CaptureRequest.forward(roots).withInputs(formals), schema, reads, writes);
        if (privateOnly) graph = new StatefulGraph(graph.graph(), graph.schema(), graph.bindings(), 0);
        return new Step(graph, List.copyOf(inputs.keySet()), List.copyOf(publications.keySet()));
    }

    /** Authoring API for ordered phases and immutable reset sources. */
    public static final class Builder {
        private final StateSchema schema;
        private final Map<String, String> resets = new LinkedHashMap<>();
        private final Map<String, StoredValue> baselines = new LinkedHashMap<>();
        private final Map<String, ValueType> views = new LinkedHashMap<>();
        private final List<Algorithm> algorithms = new ArrayList<>();

        private Builder(StateSchema schema) { this.schema = Objects.requireNonNull(schema, "schema"); }

        public Builder reset(String slot, String baseline) {
            schema.entry(slot);
            schema.entry(baseline);
            if (resets.putIfAbsent(slot, baseline) != null)
                throw new IllegalArgumentException("Duplicate reset source for " + slot);
            return this;
        }

        public Builder stored(String slot, StoredValue baseline) {
            StateEntry.validateName(slot);
            if (baselines.putIfAbsent(slot, Objects.requireNonNull(baseline, "baseline")) != null)
                throw new IllegalArgumentException("Duplicate stored baseline for " + slot);
            return this;
        }

        /** Declares a concrete logical view of a device slot for all typed phases created by this builder. */
        public Builder view(String slot, ValueType type) {
            requireStorageView(schema.entry(slot), type);
            if (views.putIfAbsent(slot, type) != null)
                throw new IllegalArgumentException("Duplicate logical state view for " + slot);
            return this;
        }

        /** Starts a typed phase over a subset of this program's state. */
        public ValuePhaseBuilder values() { return new ValuePhaseBuilder(schema, baselines, views); }

        public Builder algorithm(String name, Optional<? extends Phase> initialization, Optional<? extends Phase> update) {
            algorithms.add(new Algorithm(name, initialization.<Phase>map(phase -> phase), update.<Phase>map(phase -> phase)));
            return this;
        }

        public StatefulTraining build() { return new StatefulTraining(schema, resets, algorithms, baselines); }
    }

    static void requireStorageView(StateEntry entry, ValueType type) {
        boolean concrete = switch (type) {
            case ValueType.Tensor tensor -> tensor.descriptor().shape().isFullyStatic();
            case ValueType.Complex complex -> complex.shape().isFullyStatic();
            default -> false;
        };
        if (entry.role() == StateRole.RNG || !concrete || !compatibleWrite(entry.descriptor(), type))
            throw new IllegalArgumentException("Incompatible state view: " + entry.name() + " as " + type);
    }

    public StatefulTraining {
        Objects.requireNonNull(schema, "schema");
        resetSources = Collections.unmodifiableMap(new LinkedHashMap<>(resetSources));
        algorithms = List.copyOf(algorithms);
        initialValues = StoredValue.freeze(initialValues);
        for (var entry : schema.entries()) {
            if (initialValues.containsKey(entry.name()))
                throw new IllegalArgumentException("Stored state name overlaps raw state: " + entry.name());
        }
        var baselines = new HashSet<String>(resetSources.values());
        for (var reset : resetSources.entrySet()) {
            var destination = schema.entry(reset.getKey());
            var baseline = schema.entry(reset.getValue());
            if (baseline.role() != StateRole.BUFFER || baselines.contains(destination.name())
                    || !destination.descriptor().equals(baseline.descriptor())) {
                throw new IllegalArgumentException("Reset requires a distinct immutable buffer of the destination descriptor: "
                        + destination.name());
            }
        }
        var updates = new HashSet<String>();
        for (var algorithm : algorithms) {
            var initialization = algorithm.initialization();
            if (initialization.isPresent())
                validatePhase(initialization.orElseThrow(), schema, baselines, null, initialValues);
            var update = algorithm.update();
            if (update.isPresent())
                validatePhase(update.orElseThrow(), schema, baselines, updates, initialValues);
        }
    }

    private static void validatePhase(Phase phase, StateSchema schema, HashSet<String> baselines, HashSet<String> updates,
                                      Map<String, StoredValue> initialValues) {
        switch (phase) {
            case Step step -> {
                var graph = step.graph();
                TrainingProgram.requireSubset(graph.schema(), schema);
                for (int i = 0; i < graph.bindings().size(); i++) {
                    if (graph.bindings().get(i).updateIndex().isPresent())
                        validateWrite(graph.schema().entries().get(i).name(), baselines, updates);
                }
            }
            case ValueStep step -> {
                TrainingProgram.requireSubset(step.graph().schema(), schema);
                for (var update : step.updates().entrySet()) {
                    String name = update.getKey();
                    validateWrite(name, baselines, updates);
                    var result = step.graph().root().outputs().get(update.getValue()).type();
                    var initial = initialValues.get(name);
                    boolean compatible;
                    if (initial != null) {
                        compatible = initial.type().equals(result);
                    } else {
                        var entry = schema.entry(name);
                        compatible = entry.role() != StateRole.RNG && compatibleWrite(entry.descriptor(), result);
                    }
                    if (!compatible) {
                        throw new IllegalArgumentException("Incompatible structured state update: " + name);
                    }
                }
            }
        }
    }

    private static void validateWrite(String name, HashSet<String> baselines, HashSet<String> updates) {
        if (baselines.contains(name)) throw new IllegalArgumentException("Training writes an immutable baseline: " + name);
        if (updates != null && !updates.add(name))
            throw new IllegalArgumentException("Multiple training algorithms update the same state: " + name);
    }

    static boolean compatibleWrite(TensorDescriptor destination, ValueType result) {
        return switch (result) {
            case ValueType.Tensor tensor -> tensor.descriptor().shape().isFullyStatic()
                    ? destination.equals(tensor.descriptor()) : new ValueType.Tensor(destination).accepts(tensor);
            case ValueType.Complex complex -> {
                var lanes = destination.shape();
                var dtype = complex.precision() == ValueType.ComplexPrecision.COMPLEX64 ? DataType.FLOAT32 : DataType.FLOAT64;
                yield lanes.isFullyStatic() && lanes.rank() == 1 && lanes.elementCount() % 2 == 0
                        && destination.equals(new TensorDescriptor(dtype, lanes))
                        && (!complex.shape().isFullyStatic()
                            || complex.shape().elementCount() == lanes.elementCount() / 2);
            }
            default -> false;
        };
    }

    /** A training transition with named public ports and optional inference-output provenance. */
    public sealed interface Phase permits Step, ValueStep {
        /** Required public input names in positional order, excluding overridable defaults. */
        List<String> inputs();
        /** Public result names, excluding private results used only by state bindings. */
        List<String> outputs();
        /** An interchange hint; names alone do not establish equivalence to an inference result. */
        Map<Integer, String> inferenceOutputs();
    }

    /**
     * Initialization and update graphs for one interchange algorithm.
     * @param name descriptive label; it need not be unique and may be empty
     * @param initialization optional step with no public inputs, public outputs or inference-output links
     * @param update optional step with its own positional input/output signature
     */
    public record Algorithm(String name, Optional<Phase> initialization, Optional<Phase> update) {
        public Algorithm {
            Objects.requireNonNull(name, "name");
            Objects.requireNonNull(initialization, "initialization");
            Objects.requireNonNull(update, "update");
            if (initialization.filter(step -> !step.inputs().isEmpty() || !step.outputs().isEmpty()
                    || !step.inferenceOutputs().isEmpty() || step instanceof ValueStep value
                    && value.graph().root().steps().stream().anyMatch(op ->
                            op instanceof StructuredGraph.Builtin builtin && builtin.kind() == StructuredGraph.Kind.DEFAULT_INPUT
                            || op instanceof StructuredGraph.StoredInput stored && stored.position() >= 0)).isPresent()) {
                throw new IllegalArgumentException("An initialization graph has only private state inputs and results");
            }
        }
    }

    /**
     * One logical tensor transition. Its state binding update indices refer to the complete ordered
     * forward publications, including the public prefix. Any appended results remain private.
     * @param graph captured graph and exact state projection, without separate gradient publications
     * @param inputs names of unbound graph inputs in graph input order
     * @param outputs names for the graph's public forward prefix
     * @param inferenceOutputs provenance from appended update index to original inference output name
     * @param dimensions complete shape checks for this phase; absent inherits the model bindings
     * @param description optional source graph description
     * @param annotations optional detached node descriptions and device hints
     */
    public record Step(StatefulGraph graph, List<String> inputs, List<String> outputs,
                       Map<Integer, String> inferenceOutputs,
                       Optional<Map<Dimension, Long>> dimensions, Optional<GraphAnnotations.Region> description,
                       Optional<GraphAnnotations> annotations) implements Phase {
        /** Creates a step without inference-output links. */
        public Step(StatefulGraph graph, List<String> inputs, List<String> outputs) {
            this(graph, inputs, outputs, Map.of());
        }

        /** Creates a step inheriting the model's shape bindings. */
        public Step(StatefulGraph graph, List<String> inputs, List<String> outputs, Map<Integer, String> inferenceOutputs) {
            this(graph, inputs, outputs, inferenceOutputs, Optional.empty());
        }

        public Step(StatefulGraph graph, List<String> inputs, List<String> outputs, Map<Integer, String> inferenceOutputs,
                    Optional<Map<Dimension, Long>> dimensions) {
            this(graph, inputs, outputs, inferenceOutputs, dimensions, Optional.empty(), Optional.empty());
        }

        public Step {
            Objects.requireNonNull(graph, "graph");
            Objects.requireNonNull(description, "description");
            annotations.ifPresent(hints -> hints.check(graph.graph().graph()));
            var names = new ModelProgram.PortNames(inputs, outputs);
            inputs = names.inputs();
            outputs = names.outputs();
            inferenceOutputs = Collections.unmodifiableMap(new LinkedHashMap<>(inferenceOutputs));
            dimensions = dimensions.map(bindings -> {
                var copy = new LinkedHashMap<>(bindings);
                copy.forEach((dimension, extent) -> {
                    Objects.requireNonNull(dimension, "dimension");
                    if (extent < 0) throw new IllegalArgumentException("Phase dimension bindings must be nonnegative");
                });
                return Collections.unmodifiableMap(copy);
            });
            if (inputs.size() != graph.graph().graph().inputs().size() - graph.bindings().size()
                    || outputs.size() != graph.forwardOutputCount() || !graph.graph().gradients().isEmpty()) {
                throw new IllegalArgumentException("Training graph ports do not match its public inputs and forward prefix");
            }
            if (!inferenceOutputs.isEmpty()) {
                var bound = new HashSet<Integer>();
                for (var binding : graph.bindings()) binding.updateIndex().ifPresent(bound::add);
                for (var link : inferenceOutputs.entrySet()) {
                    if (link.getKey() < graph.forwardOutputCount() || !bound.contains(link.getKey())) {
                        throw new IllegalArgumentException("Inference output links must refer to appended state updates: " + link.getKey());
                    }
                    ModelProgram.validatePortName(link.getValue());
                }
            }
        }
    }

    /**
     * A structured transition. Public results are a prefix of the root results; updates may
     * also consume private results. Update keys name physical entries or stored-value slots.
     * @param graph structured phase with required root inputs and all public and private results
     * @param publicOutputCount number of public results in the root result prefix
     * @param inferenceOutputs provenance from private result index to original inference output name
     * @param updates state slot name to root result index
     */
    public record ValueStep(StructuredGraph graph, int publicOutputCount, Map<Integer, String> inferenceOutputs,
                            Map<String, Integer> updates) implements Phase {
        public ValueStep {
            Objects.requireNonNull(graph, "graph");
            inferenceOutputs = Collections.unmodifiableMap(new LinkedHashMap<>(inferenceOutputs));
            updates = Collections.unmodifiableMap(new LinkedHashMap<>(updates));
            var root = graph.root();
            if (publicOutputCount < 0 || publicOutputCount > root.outputs().size())
                throw new IllegalArgumentException("Invalid structured training public output count");
            new ModelProgram.PortNames(inputNames(root), outputNames(root, publicOutputCount));
            for (var update : updates.entrySet()) {
                StateEntry.validateName(update.getKey());
                if (update.getValue() < 0 || update.getValue() >= root.outputs().size())
                    throw new IllegalArgumentException("Structured state update does not name a root result: " + update.getValue());
            }
            var bound = new HashSet<>(updates.values());
            for (var link : inferenceOutputs.entrySet()) {
                if (link.getKey() < publicOutputCount || !bound.contains(link.getKey()))
                    throw new IllegalArgumentException("Inference output links must refer to appended state updates: " + link.getKey());
                ModelProgram.validatePortName(link.getValue());
            }
        }

        @Override public List<String> inputs() { return inputNames(graph.root()); }
        @Override public List<String> outputs() { return outputNames(graph.root(), publicOutputCount); }

        private static List<String> inputNames(StructuredGraph.Block root) {
            return root.inputs().stream().map(StructuredGraph.Port::name).toList();
        }

        private static List<String> outputNames(StructuredGraph.Block root, int count) {
            return root.outputs().subList(0, count).stream().map(StructuredGraph.Port::name).toList();
        }
    }
}
