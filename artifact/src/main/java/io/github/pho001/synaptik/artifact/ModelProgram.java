package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.ProgramValidation;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.TrainingStep;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.stream.IntStream;

/**
 * Tensor-free logical inference program, optional training program and shape specialization.
 * Optional frontend structure is detached descriptive metadata, not a live model or an IR mapping;
 * it retains its logical descriptors when dimension bindings change.
 * The graph and its state/publication bindings define the positional inference ABI. Optional names
 * label those positions. Defaulted inputs expose read-only state bindings without changing that ABI.
 * Optional source metadata describes the original model and graph.
 * Construction checks shallow structural/schema compatibility, not all operation semantics; cold
 * persistence admission through {@link ModelArtifact} validates those semantics and structure links.
 * Loading only decodes and validates these graphs and values. Subsequent execution compilation uses
 * the stored graphs rather than rerunning frontend model or optimizer construction.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenModelPrograms"}
 * @param tensorInference optional tensor-only deployment graph, read-only except for private RNG transitions
 * @param training optional frozen training graph/configuration; inference state must be its exact subset
 * @param dimensions explicit symbolic-dimension to nonnegative-extent specialization map, defensively copied
 * @param evaluation optional read-only metric graph whose state is an exact subset of full program state
 * @param structure optional detached NN hierarchy; descriptive metadata, not live layers or an IR mapping
 * @param portNames optional names in required inference input and public output order
 * @param metadata optional detached source description, independent of compiler-profile identity
 * @param inputDefaults optional public inputs backed by inference buffers, in increasing public position order
 * @param annotations optional root-graph node descriptions and advisory device topology metadata
 * @param structuredInference optional structured deployment graph; exactly one inference graph is required
 * @param statefulTraining optional interchange training with an exact superset of inference state
 */
public record ModelProgram(Optional<StatefulGraph> tensorInference, Optional<TrainingStep> training,
                           Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                           Optional<ModelStructure> structure, Optional<PortNames> portNames,
                           Optional<ModelMetadata> metadata, List<InputDefault> inputDefaults,
                           Optional<GraphAnnotations> annotations, Optional<StructuredGraph> structuredInference,
                           Optional<StatefulTraining> statefulTraining) {
    private static final TensorDescriptor RNG_STATE = new TensorDescriptor(DataType.INT64, Shape.of(2));

    /**
     * Checks structural/schema compatibility and freezes dimension bindings.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenModelPrograms"}
     * Full semantic admission belongs to {@link ModelArtifact}.
     * @param tensorInference optional tensor-only deployment graph; private RNG transitions cannot publish gradients
     * @param training optional frozen training graph and metadata
     * @param dimensions copied symbolic-dimension to nonnegative-extent map
     * @param evaluation optional read-only graph publishing ordered metric total/count pairs
     * @param structure optional legacy inspection hierarchy, without authored graph identities
     * @param portNames optional names that cover the public inference ports exactly
     * @param metadata optional detached source description
     * @param inputDefaults ordered declarations of public inputs backed by inference buffers
     * @param annotations optional annotations linked to the inference graph's own node and value indices
     * @param structuredInference optional structured deployment graph, exclusive with tensor inference
     * @param statefulTraining optional graph-defined interchange training, exclusive with frozen optimizer training
     * @throws IllegalArgumentException if dimensions, port declarations, inference publications/writes or schemas disagree
     */
    public ModelProgram {
        Objects.requireNonNull(tensorInference, "tensorInference");
        Objects.requireNonNull(structuredInference, "structuredInference");
        if (tensorInference.isPresent() == structuredInference.isPresent()) {
            throw new IllegalArgumentException("Exactly one tensor or structured inference graph is required");
        }
        Objects.requireNonNull(training, "training");
        Objects.requireNonNull(statefulTraining, "statefulTraining");
        if (training.isPresent() && statefulTraining.isPresent()) {
            throw new IllegalArgumentException("Frozen optimizer training and interchange training are mutually exclusive");
        }
        Objects.requireNonNull(evaluation, "evaluation");
        Objects.requireNonNull(structure, "structure").ifPresent(ProgramValidation::requireLegacyInspection);
        Objects.requireNonNull(metadata, "metadata");
        Objects.requireNonNull(annotations, "annotations");
        Objects.requireNonNull(portNames, "portNames");
        inputDefaults = List.copyOf(inputDefaults);
        if (structuredInference.isPresent()) {
            if (training.isPresent() || evaluation.isPresent() || structure.isPresent()
                    || annotations.filter(value -> !value.nodes().isEmpty()).isPresent()
                    || !dimensions.isEmpty() || !inputDefaults.isEmpty()) {
                throw new IllegalArgumentException("Structured inference does not support frozen optimizer training, "
                        + "evaluation, tensor graph metadata, program-wide dimension bindings or defaulted inputs");
            }
            var root = structuredInference.orElseThrow().root();
            if (portNames.isEmpty()) {
                portNames = Optional.of(new PortNames(root.inputs().stream().map(StructuredGraph.Port::name).toList(),
                        root.outputs().stream().map(StructuredGraph.Port::name).toList()));
            } else validatePortCount(portNames.orElseThrow(), root.inputs().size(), root.outputs().size());
            var inferenceSchema = structuredInference.orElseThrow().schema();
            statefulTraining.ifPresent(value -> ProgramValidation.requireSubset(inferenceSchema, value.schema()));
        } else {
            var inference = tensorInference.orElseThrow();
            annotations.ifPresent(value -> value.check(inference.graph().graph()));
            if (portNames.isPresent()) validatePortCount(portNames.orElseThrow(), inputCount(inference),
                    inference.forwardOutputCount());
            if (!inputDefaults.isEmpty()) validateInputDefaults(inference, portNames, inputDefaults);
            validateTensorInference(inference);
            training.ifPresent(value -> ProgramValidation.requireSubset(inference.schema(), value.schema()));
            statefulTraining.ifPresent(value -> ProgramValidation.requireSubset(inference.schema(), value.schema()));
            var fullSchema = training.map(TrainingStep::schema)
                    .orElseGet(() -> statefulTraining.map(StatefulTraining::schema).orElse(inference.schema()));
            evaluation.ifPresent(value -> ProgramValidation.requireSubset(value.graph().schema(), fullSchema));
        }
        var bindings = new LinkedHashMap<Dimension, Long>();
        Objects.requireNonNull(dimensions, "dimensions").forEach((dimension, extent) -> {
            Objects.requireNonNull(dimension, "dimension");
            Objects.requireNonNull(extent, "extent");
            if (extent < 0) throw new IllegalArgumentException("dimension bindings must be nonnegative");
            bindings.put(dimension, extent);
        });
        dimensions = Collections.unmodifiableMap(bindings);
    }

    private static void validatePortCount(PortNames names, int inputs, int outputs) {
        if (names.inputs().size() != inputs || names.outputs().size() != outputs) {
            throw new IllegalArgumentException("Port names must cover the public inference inputs and outputs");
        }
    }

    private static void validateTensorInference(StatefulGraph inference) {
        var outputs = inference.graph().forwardOutputs();
        var publicOutputs = outputs.subList(0, inference.forwardOutputCount());
        for (int i = 0; i < inference.bindings().size(); i++) {
            var binding = inference.bindings().get(i);
            if (binding.updateIndex().isEmpty()) continue;
            var entry = inference.schema().entries().get(i);
            int update = binding.updateIndex().getAsInt();
            var input = inference.graph().graph().inputs().get(binding.inputIndex());
            if (entry.role() != StateRole.RNG || !entry.descriptor().equals(RNG_STATE)
                    || !inference.graph().gradients().isEmpty()
                    || update < inference.forwardOutputCount() || publicOutputs.contains(outputs.get(update))
                    || publicOutputs.contains(input)) {
                throw new IllegalArgumentException("Inference may only update private INT64[2] RNG state: " + entry.name());
            }
        }
    }

    private static void validateInputDefaults(StatefulGraph inference, Optional<PortNames> portNames,
                                              List<InputDefault> inputDefaults) {
        int requiredCount = inputCount(inference);
        long publicCount = (long) requiredCount + inputDefaults.size();
        var names = new HashSet<>(portNames.map(PortNames::inputs)
                .orElseGet(() -> defaults("input_", requiredCount)));
        var stateNames = new HashSet<String>();
        int previous = -1;
        for (var input : inputDefaults) {
            int position = input.position();
            if (position >= publicCount || position <= previous) {
                throw new IllegalArgumentException("Default input positions must be strictly increasing and in range: "
                        + position + " for " + publicCount + " public inputs");
            }
            previous = position;
            if (!names.add(input.name())) throw new IllegalArgumentException("Duplicate input name: " + input.name());
            String stateName = input.stateName();
            if (!stateNames.add(stateName)) throw new IllegalArgumentException("Duplicate default input state: " + stateName);
            int index = inference.schema().indexOf(stateName);
            // StatefulGraph binds every schema entry with its exact, static StateEntry descriptor.
            if (inference.schema().entries().get(index).role() != StateRole.BUFFER
                    || inference.bindings().get(index).updateIndex().isPresent()) {
                throw new IllegalArgumentException("Default input must bind a read-only inference buffer: " + stateName);
            }
        }
    }

    /** Creates a program without an interchange training definition. */
    public ModelProgram(Optional<StatefulGraph> tensorInference, Optional<TrainingStep> training,
                        Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                        Optional<ModelStructure> structure, Optional<PortNames> portNames,
                        Optional<ModelMetadata> metadata, List<InputDefault> inputDefaults,
                        Optional<GraphAnnotations> annotations, Optional<StructuredGraph> structuredInference) {
        this(tensorInference, training, dimensions, evaluation, structure, portNames, metadata,
                inputDefaults, annotations, structuredInference, Optional.empty());
    }

    /** Creates a tensor program, with optional root-graph annotations. */
    public ModelProgram(StatefulGraph inference, Optional<TrainingStep> training,
                        Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                        Optional<ModelStructure> structure, Optional<PortNames> portNames,
                        Optional<ModelMetadata> metadata, List<InputDefault> inputDefaults,
                        Optional<GraphAnnotations> annotations) {
        this(Optional.of(inference), training, dimensions, evaluation, structure, portNames, metadata,
                inputDefaults, annotations, Optional.empty());
    }

    /** Creates an inference-only program over a lexical composite graph. */
    public static ModelProgram structured(StructuredGraph graph) {
        return new ModelProgram(Optional.empty(), Optional.empty(), Map.of(), Optional.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), List.of(), Optional.empty(), Optional.of(graph));
    }

    /**
     * Returns the deployment graph of a tensor-only program.
     * @throws IllegalStateException if inference is structured rather than tensor-only
     */
    public StatefulGraph inference() {
        return tensorInference.orElseThrow(() -> new IllegalStateException(
                "This program uses structured inference; use structuredInference() instead"));
    }

    /** Creates a program without root-graph annotations. */
    public ModelProgram(StatefulGraph inference, Optional<TrainingStep> training,
                        Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                        Optional<ModelStructure> structure, Optional<PortNames> portNames,
                        Optional<ModelMetadata> metadata, List<InputDefault> inputDefaults) {
        this(inference, training, dimensions, evaluation, structure, portNames, metadata, inputDefaults, Optional.empty());
    }

    /**
     * Creates a program without defaulted public inputs.
     * @param inference deployment graph and state bindings, with only private RNG updates allowed
     * @param training optional frozen training program
     * @param dimensions explicit shape specialization
     * @param evaluation optional frozen evaluation program
     * @param structure optional detached NN hierarchy
     * @param portNames optional names that cover the public inference ports exactly
     * @param metadata optional detached source description
     */
    public ModelProgram(StatefulGraph inference, Optional<TrainingStep> training,
                        Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                        Optional<ModelStructure> structure, Optional<PortNames> portNames,
                        Optional<ModelMetadata> metadata) {
        this(inference, training, dimensions, evaluation, structure, portNames, metadata, List.of());
    }

    /**
     * Creates a program with no source description.
     * @param inference deployment graph and state bindings, with only private RNG updates allowed
     * @param training optional frozen training program
     * @param dimensions explicit shape specialization
     * @param evaluation optional frozen evaluation program
     * @param structure optional detached NN hierarchy
     * @param portNames optional names that cover the public inference ports exactly
     */
    public ModelProgram(StatefulGraph inference, Optional<TrainingStep> training,
                        Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                        Optional<ModelStructure> structure, Optional<PortNames> portNames) {
        this(inference, training, dimensions, evaluation, structure, portNames, Optional.empty());
    }

    /**
     * Creates a program with default public inference port names.
     * @param inference deployment graph and state bindings, with only private RNG updates allowed
     * @param training optional frozen training program
     * @param dimensions explicit shape specialization
     * @param evaluation optional frozen evaluation program
     * @param structure optional detached NN hierarchy
     */
    public ModelProgram(StatefulGraph inference, Optional<TrainingStep> training,
                        Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation,
                        Optional<ModelStructure> structure) {
        this(inference, training, dimensions, evaluation, structure, Optional.empty(), Optional.empty());
    }

    /**
     * Creates a raw graph program without frontend structure metadata.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenModelPrograms"}
     * @param inference deployment graph and state binding ABI, with only private RNG updates allowed
     * @param training optional frozen training graph/configuration with compatible full state
     * @param dimensions copied nonnegative symbolic dimension bindings
     * @param evaluation optional read-only total/count graph
     */
    public ModelProgram(StatefulGraph inference, Optional<TrainingStep> training,
                        Map<Dimension, Long> dimensions, Optional<EvaluationProgram> evaluation) {
        this(inference, training, dimensions, evaluation, Optional.empty());
    }

    /**
     * Creates a raw program without evaluation or frontend structure metadata.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenModelPrograms"}
     * For inference only, use {@code new ModelProgram(inference, Optional.empty(), Map.of())}.
     * @param inference deployment graph and state bindings, with only private RNG updates allowed
     * @param training optional frozen training graph/configuration
     * @param dimensions copied symbolic dimension specializations with nonnegative extents
     */
    public ModelProgram(StatefulGraph inference, Optional<TrainingStep> training,
                        Map<Dimension, Long> dimensions) {
        this(inference, training, dimensions, Optional.empty());
    }

    /** {@return full state schema, including training-only values when a training program is present} */
    public StateSchema schema() {
        return training.map(TrainingStep::schema)
                .orElseGet(() -> statefulTraining.map(StatefulTraining::schema)
                        .orElseGet(() -> structuredInference.map(StructuredGraph::schema).orElseGet(() -> inference().schema())));
    }

    /**
     * Attaches graph-defined training without synthesizing an optimizer, objective or state values.
     * @param definition ordered algorithms and complete state schema
     * @return a program whose exact snapshot must use the supplied training schema
     * @throws IllegalArgumentException if frozen optimizer training is present or the inference schema is incompatible
     */
    public ModelProgram withStatefulTraining(StatefulTraining definition) {
        return new ModelProgram(tensorInference, training, dimensions, evaluation, structure, portNames,
                metadata, inputDefaults, annotations, structuredInference, Optional.of(definition));
    }

    /**
     * Names the public inference ports in ABI order.
     * @param inputs one name per required public input, excluding all bound state
     * @param outputs one name per public forward output
     * @return a copy with the declared names
     * @throws IllegalArgumentException if names are invalid or do not match the port counts
     */
    public ModelProgram withPortNames(List<String> inputs, List<String> outputs) {
        return new ModelProgram(tensorInference, training, dimensions, evaluation, structure,
                Optional.of(new PortNames(inputs, outputs)), metadata, inputDefaults, annotations, structuredInference,
                statefulTraining);
    }

    /**
     * Attaches a detached description without changing the graph or its compilation identity.
     * @param description nonnull source model and inference graph description
     * @return a copy with the supplied description
     */
    public ModelProgram withMetadata(ModelMetadata description) {
        return new ModelProgram(tensorInference, training, dimensions, evaluation, structure, portNames,
                Optional.of(description), inputDefaults, annotations, structuredInference, statefulTraining);
    }

    /**
     * Declares defaulted inputs alongside the required positional signature without changing
     * the graph, its state schema, or compilation identity. Unoccupied public positions
     * are the required inputs in their existing positional order.
     * @param defaults declarations in strictly increasing public position order
     * @return a copy with the supplied declarations
     * @throws IllegalArgumentException if positions, input names or inference buffer bindings are invalid
     */
    public ModelProgram withInputDefaults(List<InputDefault> defaults) {
        return new ModelProgram(tensorInference, training, dimensions, evaluation, structure, portNames, metadata,
                defaults, annotations, structuredInference, statefulTraining);
    }

    /**
     * Links descriptive and advisory annotations to this inference graph without changing execution placement.
     * @param description immutable declaration keyed to this graph
     * @return a copy with the supplied annotations
     */
    public ModelProgram withAnnotations(GraphAnnotations description) {
        return new ModelProgram(tensorInference, training, dimensions, evaluation, structure, portNames,
                metadata, inputDefaults, Optional.of(description), structuredInference, statefulTraining);
    }

    /** {@return the required inference input names in positional order, defaulting to {@code input_0}, etc.} */
    public List<String> inputNames() {
        return portNames.map(PortNames::inputs).orElseGet(() -> defaults("input_", inputCount(inference())));
    }

    /** {@return the public inference output names in order, defaulting to {@code output_0}, etc.} */
    public List<String> outputNames() {
        return portNames.map(PortNames::outputs).orElseGet(() -> defaults("output_", inference().forwardOutputCount()));
    }

    /**
     * Reads the stored inference declaration without initializing any state or specializing dimensions.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenModelPrograms"}
     * @return required input types in {@link #inputNames()} order, excluding named overrides
     */
    public List<ValueType> inputTypes() {
        if (structuredInference.isPresent()) {
            return structuredInference.orElseThrow().root().inputs().stream().map(StructuredGraph.Port::type).toList();
        }
        var inference = inference();
        int count = inputCount(inference);
        if (count == 0) return List.of();
        var graph = inference.graph().graph();
        var bound = new boolean[graph.inputs().size()];
        inference.bindings().forEach(binding -> bound[binding.inputIndex()] = true);
        var types = new ArrayList<ValueType>(count);
        for (int i = 0; i < bound.length; i++) {
            if (!bound[i]) types.add(new ValueType.Tensor(graph.value(graph.inputs().get(i)).descriptor()));
        }
        return List.copyOf(types);
    }

    /**
     * Reads logical forward publications, not physical result slots or private state updates.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenModelPrograms"}
     * @return declared output types in {@link #outputNames()} order, without dimension specialization
     */
    public List<ValueType> outputTypes() {
        if (structuredInference.isPresent()) {
            return structuredInference.orElseThrow().root().outputs().stream().map(StructuredGraph.Port::type).toList();
        }
        var inference = inference();
        var captured = inference.graph();
        return captured.forwardOutputs().subList(0, inference.forwardOutputCount()).stream()
                .<ValueType>map(id -> new ValueType.Tensor(captured.graph().value(id).descriptor())).toList();
    }

    /**
     * Reads the declared types accepted for per-call replacements of stored inference defaults.
     * These names are not required positional inputs.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenModelPrograms"}
     * @return immutable map of override names to types in public input position order
     */
    public Map<String, ValueType> overrideInputTypes() {
        if (structuredInference.isPresent()) return structuredInference.orElseThrow().overrideInputTypes();
        if (inputDefaults.isEmpty()) return Map.of();
        var schema = inference().schema();
        var types = new LinkedHashMap<String, ValueType>(inputDefaults.size());
        for (var input : inputDefaults) {
            types.put(input.name(), new ValueType.Tensor(schema.entry(input.stateName()).descriptor()));
        }
        return Collections.unmodifiableMap(types);
    }

    private static int inputCount(StatefulGraph inference) {
        return inference.graph().graph().inputs().size() - inference.bindings().size();
    }

    private static List<String> defaults(String prefix, int count) {
        return IntStream.range(0, count).mapToObj(index -> prefix + index).toList();
    }

    static void validatePortName(String name) {
        Objects.requireNonNull(name, "name");
        if (name.isBlank() || name.codePoints().anyMatch(Character::isISOControl)) {
            throw new IllegalArgumentException("Port names must be nonblank and contain no control characters");
        }
    }

    /**
     * A public inference input backed by a fixed-descriptor buffer when not supplied by the caller.
     * Supplying an override to an inference call does not change the stored buffer.
     * @param position zero-based position in the full public input order, including required inputs
     * @param name public input name, distinct from other defaulted and required input names
     * @param stateName name of the read-only inference buffer supplying this input's default value
     */
    public record InputDefault(int position, String name, String stateName) {
        /**
         * Validates the declaration's position and names before it is attached to a program.
         * @param position nonnegative public input position
         * @param name nonblank public input name without control characters
         * @param stateName valid state path
         */
        public InputDefault {
            if (position < 0) throw new IllegalArgumentException("Default input position must be nonnegative: " + position);
            validatePortName(name);
            StateEntry.validateName(stateName);
        }
    }

    /**
     * Immutable names for the positional public inference signature.
     * @param inputs ordered names excluding state-bound inputs
     * @param outputs ordered names of public forward outputs
     */
    public record PortNames(List<String> inputs, List<String> outputs) {
        /**
         * @param inputs input names unique within the input list
         * @param outputs output names unique within the output list
         * @throws IllegalArgumentException if a name is blank, contains control characters, or repeats in its list
         */
        public PortNames {
            inputs = validateNames(inputs);
            outputs = validateNames(outputs);
        }

        private static List<String> validateNames(List<String> names) {
            var copy = List.copyOf(names);
            var seen = new HashSet<String>();
            for (String name : copy) {
                validatePortName(name);
                if (!seen.add(name)) throw new IllegalArgumentException("Duplicate port name: " + name);
            }
            return copy;
        }
    }

    /**
     * Removes training/evaluation while retaining inference, bindings and descriptive information.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="frozenModelPrograms"}
     * @return inference-only logical program, or this instance when already inference-only
     */
    public ModelProgram inferenceOnly() {
        return training.isEmpty() && statefulTraining.isEmpty() && evaluation.isEmpty() ? this
                : new ModelProgram(tensorInference, Optional.empty(), dimensions, Optional.empty(),
                        structure.map(tree -> ProgramValidation.projectStructure(tree, inference().schema())),
                        portNames, metadata, inputDefaults, annotations, structuredInference);
    }
}
