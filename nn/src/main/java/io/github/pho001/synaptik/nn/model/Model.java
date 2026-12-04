package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.StateInitializer;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.UnaryOperator;

/**
 * Immutable symbolic composition and named state declarations, not a runtime or storage owner.
 * Forward only builds expressions. Feed {@link #stateInputs()} separately to execution/training;
 * {@link #initialState()} generates detached host bytes and never attaches data to a Tensor.
 *
 * <p>Mixed policies bind operation-level autocast on every forward. All other policies explicitly
 * disable ambient autocast: an enclosing raw scope cannot override a model's selected policy.
 * Custom definitions must be pure, thread-safe symbolic functions and declare all captured state.
 * Training captures explicit next-state expressions; one-argument forwards are inference-only.
 * Neither mode mutates this model, its state declarations, or any initialized snapshot.
 * They may branch, share state and return several outputs, without a Module ownership registry.</p>
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="modelLifecycle"}
 */
public final class Model {
    /**
     * Inputs are ordered; state is immutable. Implementations must be pure and thread-safe.
     *
     * <p>See the initialized, shape-annotated consumer fragment:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelDefine0"}
     */
    @FunctionalInterface
    public interface Definition {
        /**
         * Builds outputs and optional named next-state expressions from ordered runtime inputs and explicit state.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelDefine0"}
         * @param inputs ordered runtime activation expressions, matching this definition's declared descriptors exactly
         * @param state exact canonical named symbolic state expressions, including any preceding shared-block updates
         * @param mode explicit TRAINING or INFERENCE capture mode; it never mutates the model or a detached snapshot
         * @return ordered symbolic outputs and explicit named next-state expressions, without committing them
         */
        ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> state, ForwardMode mode);
    }

    /**
     * Validates and snapshots the immutable configuration; numerical state initialization remains explicit.
     *
     * <p>A cold recipe and its reproducibility seed, evaluated only when detached initial state is requested.</p>
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelDefine2"}
     * @param initializer cold initialization recipe; values are produced only through an explicit initialization call
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     */
    public record Initialization(StateInitializer initializer, long seed) {
        /** Validates the cold recipe; see the record components for initializer and seed semantics. */
        public Initialization { Objects.requireNonNull(initializer, "initializer"); }
    }

    private record SnapshotInitializer(StateSnapshot snapshot, String name) implements StateInitializer {
        @Override public byte[] initialize(StateEntry entry, long seed) {
            return snapshot.data(name).toArray(ValueLayout.JAVA_BYTE);
        }
    }

    private final PrecisionPolicy precision;
    private final Autocast scope;
    private final List<TensorDescriptor> inputs;
    private final List<TensorDescriptor> outputs;
    private final StateSchema schema;
    private final Map<String, Tensor> stateInputs;
    private final List<String> parameters;
    private final List<String> trainableParameters;
    private final Map<String, Initialization> initialization;
    private final Definition definition;
    private final List<LayerInfo> layers;
    private final ModelStructure structure;

    Model(PrecisionPolicy precision, List<TensorDescriptor> inputs, StateSchema schema,
          Map<String, Tensor> stateInputs, Map<String, Initialization> initialization,
          Definition definition) {
        this(precision, inputs, schema, stateInputs, initialization, definition, null, null);
    }

    Model(PrecisionPolicy precision, List<TensorDescriptor> inputs, StateSchema schema,
          Map<String, Tensor> stateInputs, Map<String, Initialization> initialization,
          Definition definition, List<Tensor> prototypeInputs, ForwardResult prototypeResult) {
        this(precision, inputs, schema, stateInputs, initialization, definition,
                prototypeInputs, prototypeResult, null);
    }

    Model(PrecisionPolicy precision, List<TensorDescriptor> inputs, StateSchema schema,
          Map<String, Tensor> stateInputs, Map<String, Initialization> initialization,
          Definition definition, List<Tensor> prototypeInputs, ForwardResult prototypeResult,
          List<LayerInfo> layers) {
        this(precision, inputs, schema, stateInputs, initialization, definition,
                prototypeInputs, prototypeResult, layers, false);
    }

    private Model(PrecisionPolicy precision, List<TensorDescriptor> inputs, StateSchema schema,
          Map<String, Tensor> stateInputs, Map<String, Initialization> initialization,
          Definition definition, List<Tensor> prototypeInputs, ForwardResult prototypeResult,
          List<LayerInfo> layers, boolean appendTransform) {
        this(precision, inputs, schema, stateInputs, initialization, definition, prototypeInputs,
                prototypeResult, layers, appendTransform, null, null);
    }

    Model(PrecisionPolicy precision, List<TensorDescriptor> inputs, StateSchema schema,
          Map<String, Tensor> stateInputs, Map<String, Initialization> initialization,
          Definition definition, List<Tensor> prototypeInputs, ForwardResult prototypeResult,
          List<LayerInfo> layers, List<String> trainableParameters) {
        this(precision, inputs, schema, stateInputs, initialization, definition, prototypeInputs,
                prototypeResult, layers, false, trainableParameters, null);
    }

    private Model(PrecisionPolicy precision, List<TensorDescriptor> inputs, StateSchema schema,
          Map<String, Tensor> stateInputs, Map<String, Initialization> initialization,
          Definition definition, List<Tensor> prototypeInputs, ForwardResult prototypeResult,
          List<LayerInfo> layers, boolean appendTransform, List<String> trainableParameters,
          ModelStructure sourceStructure) {
        this.precision = Objects.requireNonNull(precision, "precision");
        this.scope = switch (precision) {
            case MIXED_FLOAT16, MIXED_BFLOAT16 -> Autocast.to(precision.computeType());
            default -> Autocast.disabled();
        };
        this.inputs = List.copyOf(inputs);
        if (this.inputs.isEmpty()) throw new IllegalArgumentException("Model requires at least one input");
        this.schema = Objects.requireNonNull(schema, "schema");
        this.stateInputs = canonicalBindings(schema, stateInputs);
        this.parameters = schema.entries().stream().filter(e -> e.role() == StateRole.PARAMETER)
                .map(StateEntry::name).toList();
        this.trainableParameters = trainableParameters == null ? parameters
                : checkedTrainable(parameters, trainableParameters);
        this.initialization = Map.copyOf(initialization);
        for (String name : initialization.keySet()) schema.entry(name);
        this.definition = Objects.requireNonNull(definition, "definition");
        List<Tensor> prototypes = prototypeInputs == null
                ? this.inputs.stream().map(Tensor::input).toList() : prototypeInputs;
        ForwardResult result = prototypeResult == null
                ? scope.call(() -> apply(prototypes, ForwardMode.INFERENCE)) : prototypeResult;
        validateResult(prototypes, result, ForwardMode.INFERENCE);
        this.outputs = result.outputs().stream().map(Tensor::descriptor).toList();
        if (layers == null) {
            this.layers = List.of(new LayerInfo("model", "Custom", this.inputs, this.outputs,
                    List.copyOf(this.stateInputs.keySet())));
            this.structure = new ModelStructure(this.layers.getFirst(), List.of(), Map.of());
        } else if (appendTransform) {
            LayerInfo transform = new LayerInfo("transform/" + layers.size(), "Transform",
                    sourceStructure.layer().outputs(), this.outputs, List.of());
            var rows = new ArrayList<>(layers);
            rows.add(transform);
            this.layers = List.copyOf(rows);
            ModelStructure step = new ModelStructure(transform, List.of(), Map.of());
            if (sourceStructure.layer().kind().equals("Sequential")) {
                LayerInfo root = sourceStructure.layer();
                var children = new ArrayList<>(sourceStructure.children());
                children.add(step);
                this.structure = new ModelStructure(new LayerInfo(root.name(), root.kind(), root.inputs(),
                        this.outputs, root.stateNames()), children, sourceStructure.attributes());
            } else {
                this.structure = new ModelStructure(boundary("Sequential"),
                        List.of(sourceStructure, step), Map.of());
            }
        } else {
            this.layers = List.copyOf(layers);
            this.structure = new ModelStructure(boundary("Sequential"), this.layers.stream()
                    .map(layer -> new ModelStructure(layer, List.of(), Map.of())).toList(), Map.of());
        }
    }

    private Model(Model source, Map<String, Initialization> initialization, List<String> trainableParameters,
                  List<LayerInfo> layers, ModelStructure structure) {
        precision = source.precision;
        scope = source.scope;
        inputs = source.inputs;
        outputs = source.outputs;
        schema = source.schema;
        stateInputs = source.stateInputs;
        parameters = source.parameters;
        this.trainableParameters = trainableParameters;
        this.initialization = Map.copyOf(initialization);
        definition = source.definition;
        this.layers = layers;
        this.structure = structure;
    }

    private LayerInfo boundary(String kind) {
        return new LayerInfo("model", kind, inputs, outputs, List.copyOf(stateInputs.keySet()));
    }

    private void validateInspection(ModelStructure node) {
        for (String name : node.layer().stateNames()) schema.entry(name);
        for (ModelStructure child : node.children()) validateInspection(child);
    }

    private static List<String> checkedTrainable(List<String> parameters, List<String> selected) {
        List<String> result = List.copyOf(selected);
        var available = new HashSet<>(parameters);
        var seen = new HashSet<String>();
        for (String name : result)
            if (!available.contains(name) || !seen.add(name))
                throw new IllegalArgumentException("Unknown or duplicate trainable parameter: " + name);
        return result;
    }

    /**
     * Creates a caller-coordinated mutable recipe builder; declare input before appending steps.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelBuilder0"}
     * @return a new caller-coordinated builder with no declared input or steps
     */
    public static ModelBuilder builder() { return new ModelBuilder(); }

    /**
     * Defines a custom/branched boundary with explicit state. No state values are fabricated;
     * supply all values to {@link #initialState(Map)} or use the snapshot overload.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelDefine0"}
     * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
     * @param inputs nonempty ordered logical runtime input descriptors, separate from named model state
     * @param schema complete canonical state declarations with role, logical dtype and shape for each entry
     * @param stateInputs canonical name to distinct matching symbolic input-leaf identities; aliases and undeclared captures are rejected
     * @param definition pure thread-safe symbolic callback; must declare all captured input leaves and preserve output descriptors across modes
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model define(PrecisionPolicy precision, List<TensorDescriptor> inputs,
                               StateSchema schema, Map<String, Tensor> stateInputs, Definition definition) {
        return new Model(precision, inputs, schema, stateInputs, Map.of(), definition);
    }

    /**
     * Declares custom composition with detached caller-provided initial values of the exact schema.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelDefine1"}
     * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
     * @param inputs nonempty ordered logical runtime input descriptors, separate from named model state
     * @param schema complete canonical state declarations with role, logical dtype and shape for each entry
     * @param stateInputs canonical name to distinct matching symbolic input-leaf identities; aliases and undeclared captures are rejected
     * @param initialState detached initial bytes whose complete schema must equal the supplied model schema
     * @param definition pure thread-safe symbolic callback; must declare all captured input leaves and preserve output descriptors across modes
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model define(PrecisionPolicy precision, List<TensorDescriptor> inputs,
                               StateSchema schema, Map<String, Tensor> stateInputs,
                               StateSnapshot initialState, Definition definition) {
        if (!schema.equals(initialState.schema())) throw new IllegalArgumentException("Initial schema mismatch");
        return new Model(precision, inputs, schema, stateInputs, snapshotInitializers(initialState), definition);
    }

    /**
     * Defines symbolic state and its cold initialization recipes without materializing values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelDefine2"}
     * @param precision canonical-state and forward autocast policy, independent of the exact runtime input dtype
     * @param inputs nonempty ordered logical runtime input descriptors, separate from named model state
     * @param schema complete canonical state declarations with role, logical dtype and shape for each entry
     * @param stateInputs canonical name to distinct matching symbolic input-leaf identities; aliases and undeclared captures are rejected
     * @param initializations canonical state-name to cold initializer/seed bindings; omitted entries require explicit initial bytes
     * @param definition pure thread-safe symbolic callback; must declare all captured input leaves and preserve output descriptors across modes
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public static Model define(PrecisionPolicy precision, List<TensorDescriptor> inputs,
                               StateSchema schema, Map<String, Tensor> stateInputs,
                               Map<String, Initialization> initializations, Definition definition) {
        return new Model(precision, inputs, schema, stateInputs, initializations, definition);
    }

    /**
     * Returns the canonical-state and model-owned forward precision policy.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelPrecision0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public PrecisionPolicy precision() { return precision; }
    /**
     * Returns the exact ordered runtime input signature; state leaves are a separate boundary.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelInputDescriptors0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public List<TensorDescriptor> inputDescriptors() { return inputs; }
    /**
     * Returns the exact ordered output signature common to training and inference.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelOutputDescriptors0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public List<TensorDescriptor> outputDescriptors() { return outputs; }
    /**
     * Returns the sole input descriptor, rejecting a multi-input boundary.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelInputDescriptor0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public TensorDescriptor inputDescriptor() { return only(inputs, "input"); }
    /**
     * Returns the sole output descriptor, rejecting a multi-output boundary.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelOutputDescriptor0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public TensorDescriptor outputDescriptor() { return only(outputs, "output"); }
    /**
     * Returns immutable canonical state declarations, including parameters, buffers and RNG.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelSchema0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public StateSchema schema() { return schema; }
    /**
     * Returns immutable canonical-name bindings to the original symbolic state-leaf identities.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelStateInputs0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public Map<String, Tensor> stateInputs() { return stateInputs; }
    /**
     * Returns all canonical PARAMETER names, including any excluded from default optimization.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelParameters0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public List<String> parameters() { return parameters; }

    /**
     * Default optimizer selection; frozen values remain ordinary parameters in the full schema.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelTrainableParameters0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public List<String> trainableParameters() { return trainableParameters; }

    /**
     * Creates an immutable selection view without re-running forward or initialization.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelWithTrainableParameters0"}
     * @param selected ordered distinct canonical PARAMETER names included in default optimization; other parameters remain in state
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public Model withTrainableParameters(List<String> selected) {
        Objects.requireNonNull(selected, "selected");
        return trainableParameters.equals(selected) ? this
                : new Model(this, initialization, checkedTrainable(parameters, selected), layers, structure);
    }

    /**
     * Replaces one cold recipe, preserving state identities, precision, inspection and selection.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelWithInitialization0"}
     * @param name stable slash-separated layer/state path; imported children use this as their composition scope
     * @param initializer cold initialization recipe; values are produced only through an explicit initialization call
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public Model withInitialization(String name, StateInitializer initializer, long seed) {
        schema.entry(name);
        var recipes = new LinkedHashMap<>(initialization);
        recipes.put(name, new Initialization(initializer, seed));
        return new Model(this, recipes, trainableParameters, layers, structure);
    }
    /**
     * Returns immutable canonical-name cold initializer/seed recipes; some custom entries may require explicit bytes.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelInitializations0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public Map<String, Initialization> initializations() { return initialization; }
    /**
     * Returns flat declared inspection rows without invoking the symbolic definition.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelLayers0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public List<LayerInfo> layers() { return layers; }

    /**
     * Explicit declared hierarchy; obtaining it never invokes the symbolic definition.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelStructure0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public ModelStructure structure() { return structure; }

    /**
     * Replaces inspection metadata without executing forward or changing symbolic state identities.
     * Flat rows retain their summary semantics; the tree does not imply edges inside custom leaves.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelWithInspection0"}
     * @param flatLayers immutable-copy source for flat inspection rows; every referenced state name must exist in the schema
     * @param structure declared ordered inspection tree whose root must exactly match model input/output descriptors
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public Model withInspection(List<LayerInfo> flatLayers, ModelStructure structure) {
        List<LayerInfo> rows = List.copyOf(flatLayers);
        Objects.requireNonNull(structure, "structure");
        if (!inputs.equals(structure.layer().inputs()) || !outputs.equals(structure.layer().outputs()))
            throw new IllegalArgumentException("Inspection root boundary does not match model descriptors");
        for (LayerInfo layer : rows)
            for (String name : layer.stateNames()) schema.entry(name);
        validateInspection(structure);
        return new Model(this, initialization, trainableParameters, rows, structure);
    }
    /**
     * Computes metadata-only unique parameter/state counts without executing the definition.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelSummary0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public ModelSummary summary() { return ModelSummary.from(this); }

    /**
     * Constructs lazy output expressions using the exact declared signature; no stored state is read or mutated implicitly.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelForward0"}
     * @param input activation expression matching the sole declared input descriptor; this overload also requires one output
     * @return lazy tensor expression with the documented dtype and shape, not evaluated element storage
     */
    public Tensor forward(Tensor input) {
        if (inputs.size() != 1 || outputs.size() != 1) {
            throw new IllegalStateException("Use forward(List<Tensor>) for a multi-input/output Model");
        }
        return forward(input, ForwardMode.INFERENCE).output();
    }

    /**
     * Checks the exact logical signature, including dtype, before constructing any operations.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelForward1"}
     * @param inputs ordered activation expressions with exact declared count, logical dtype and shape
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public List<Tensor> forward(List<Tensor> inputs) {
        return forward(inputs, ForwardMode.INFERENCE).outputs();
    }

    /**
     * Constructs lazy output expressions using the exact declared signature; no stored state is read or mutated implicitly.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelForward2"}
     * @param input activation expression matching the sole declared input descriptor; tuple outputs remain explicit in the result
     * @param mode explicit TRAINING or INFERENCE capture mode; it never mutates the model or a detached snapshot
     * @return ordered symbolic outputs and explicit named next-state expressions, without committing them
     */
    public ForwardResult forward(Tensor input, ForwardMode mode) {
        Objects.requireNonNull(mode, "mode");
        if (inputs.size() != 1) throw new IllegalStateException("Use forward(List<Tensor>, mode) for multiple inputs");
        return forward(List.of(input), mode);
    }

    /**
     * Captures this mode without changing the model or its symbolic state leaves.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelForward3"}
     * @param inputs ordered activation expressions with exact declared count, logical dtype and shape
     * @param mode explicit TRAINING or INFERENCE capture mode; it never mutates the model or a detached snapshot
     * @return ordered symbolic outputs and explicit named next-state expressions, without committing them
     */
    public ForwardResult forward(List<Tensor> inputs, ForwardMode mode) {
        return forward(inputs, stateInputs, mode);
    }

    /**
     * Applies explicit symbolic state expressions, including preceding shared-block updates.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelForward4"}
     * @param inputs ordered activation expressions with exact declared count, logical dtype and shape
     * @param state exact canonical named symbolic state expressions, including any preceding shared-block updates
     * @param mode explicit TRAINING or INFERENCE capture mode; it never mutates the model or a detached snapshot
     * @return ordered symbolic outputs and explicit named next-state expressions, without committing them
     */
    public ForwardResult forward(List<Tensor> inputs, Map<String, Tensor> state, ForwardMode mode) {
        Objects.requireNonNull(mode, "mode");
        List<Tensor> actual = List.copyOf(inputs);
        if (actual.size() != this.inputs.size()) throw new IllegalArgumentException("Model input count mismatch");
        for (int i = 0; i < actual.size(); i++) {
            if (!this.inputs.get(i).equals(actual.get(i).descriptor()))
                throw new IllegalArgumentException("Model input descriptor mismatch at index " + i);
        }
        if (!state.keySet().equals(stateInputs.keySet()))
            throw new IllegalArgumentException("Model state names mismatch");
        var replacements = new IdentityHashMap<Tensor, Tensor>();
        for (StateEntry entry : schema.entries()) {
            Tensor value = Objects.requireNonNull(state.get(entry.name()), "state value");
            if (!entry.descriptor().equals(value.descriptor()))
                throw new IllegalArgumentException("Model state descriptor mismatch: " + entry.name());
            Tensor original = stateInputs.get(entry.name());
            if (original != value) replacements.put(original, value);
        }
        return scope.call(() -> {
            boolean rebind = !replacements.isEmpty();
            List<Tensor> appliedInputs = rebind ? actual.stream().map(value -> Tensor.input(value.descriptor())).toList() : actual;
            ForwardResult result = apply(appliedInputs, mode);
            if (!replacements.isEmpty()) {
                for (int index = 0; index < appliedInputs.size(); index++)
                    replacements.put(appliedInputs.get(index), actual.get(index));
                var updateNames = new ArrayList<>(result.updates().keySet());
                var roots = new ArrayList<>(result.outputs());
                for (String name : updateNames) roots.add(result.updates().get(name));
                List<Tensor> rebound = TensorExpressions.substitute(roots, replacements);
                var updates = new LinkedHashMap<String, Tensor>();
                for (int index = 0; index < updateNames.size(); index++)
                    updates.put(updateNames.get(index), rebound.get(result.outputs().size() + index));
                result = new ForwardResult(rebound.subList(0, result.outputs().size()), updates);
            }
            validateResult(actual, state, result, mode);
            if (result.outputs().size() != outputs.size()) throw new IllegalArgumentException("Model output count changed");
            for (int i = 0; i < result.outputs().size(); i++) {
                if (!outputs.get(i).equals(result.outputs().get(i).descriptor()))
                    throw new IllegalArgumentException("Model output descriptor changed at index " + i);
            }
            return result;
        });
    }

    /**
     * Appends a pure single-output transform; branching within the function is ordinary Tensor code.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelThen0"}
     * @param transform explicit {@code UnaryOperator<Tensor>} configuration for this declared boundary
     * @return immutable symbolic composition with declared state, without eager parameter values or a runtime
     */
    public Model then(UnaryOperator<Tensor> transform) {
        Objects.requireNonNull(transform, "transform");
        if (outputs.size() != 1) throw new IllegalStateException("then requires one output");
        return new Model(precision, inputs, schema, stateInputs, initialization,
                (values, state, mode) -> {
                    ForwardResult result = forward(values, mode);
                    return new ForwardResult(List.of(transform.apply(result.output())), result.updates());
                }, null, null, layers, true, trainableParameters, structure);
    }

    /**
     * Generates fresh detached bytes each time, independent of forward calls and other builds.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelInitialState0"}
     * @return fresh detached schema-qualified host state; no data is attached to the model leaves
     */
    public StateSnapshot initialState() { return initialState(Map.of()); }

    /**
     * Generates automatic state and uses explicit bytes for supplied/custom declarations.
     * Overrides may also replace automatic initializers. Missing explicit values fail by name;
     * a symbolic Tensor is a declaration, never a source of stored initial values.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelInitialState1"}
     * @param values canonical state-name to native-order initial bytes; supplied entries override recipes and missing custom entries fail
     * @return fresh detached schema-qualified host state; no data is attached to the model leaves
     */
    public StateSnapshot initialState(Map<String, byte[]> values) {
        Objects.requireNonNull(values, "values");
        for (String name : values.keySet()) {
            schema.entry(name);
            Objects.requireNonNull(values.get(name), "Initial bytes: " + name);
        }
        var initialized = new LinkedHashMap<String, byte[]>();
        for (StateEntry entry : schema.entries()) {
            byte[] bytes = values.get(entry.name());
            if (bytes == null) {
                Initialization binding = initialization.get(entry.name());
                if (binding == null) {
                    throw new IllegalStateException("Explicit initial value required for state: " + entry.name());
                }
                bytes = binding.initializer().initialize(entry, binding.seed());
            }
            initialized.put(entry.name(), bytes);
        }
        return StateSnapshot.of(schema, initialized);
    }

    private ForwardResult apply(List<Tensor> inputs, ForwardMode mode) {
        return Objects.requireNonNull(definition.apply(inputs, stateInputs, mode), "forward result");
    }

    private void validateResult(List<Tensor> inputs, ForwardResult result, ForwardMode mode) {
        validateResult(inputs, stateInputs, result, mode);
    }

    private void validateResult(List<Tensor> inputs, Map<String, Tensor> state,
                                ForwardResult result, ForwardMode mode) {
        if (mode == ForwardMode.INFERENCE && !result.updates().isEmpty()) {
            throw new IllegalArgumentException("Inference must not publish state updates");
        }
        for (var update : result.updates().entrySet()) {
            StateEntry entry = schema.entry(update.getKey());
            if (!entry.descriptor().equals(update.getValue().descriptor())) {
                throw new IllegalArgumentException("Model state update descriptor mismatch: " + entry.name());
            }
        }
        checkDeclaredLeaves(inputs, state, result);
    }

    static Map<String, Tensor> canonicalBindings(StateSchema schema, Map<String, Tensor> supplied) {
        if (supplied.size() != schema.entries().size()) throw new IllegalArgumentException("State binding count mismatch");
        var identities = new IdentityHashMap<Tensor, String>();
        var result = new LinkedHashMap<String, Tensor>();
        for (StateEntry entry : schema.entries()) {
            Tensor value = Objects.requireNonNull(supplied.get(entry.name()), "Missing state: " + entry.name());
            if (value.provenance().isPresent() || !value.descriptor().equals(entry.descriptor())) {
                throw new IllegalArgumentException("State must bind a matching input leaf: " + entry.name());
            }
            if (identities.put(value, entry.name()) != null) {
                throw new IllegalArgumentException("A shared state identity must have exactly one canonical name");
            }
            result.put(entry.name(), value);
        }
        return Collections.unmodifiableMap(result);
    }

    static Map<String, Initialization> snapshotInitializers(StateSnapshot snapshot) {
        var result = new LinkedHashMap<String, Initialization>();
        for (StateEntry entry : snapshot.schema().entries()) {
            result.put(entry.name(), new Initialization(new SnapshotInitializer(snapshot, entry.name()), 0));
        }
        return result;
    }

    private void checkDeclaredLeaves(List<Tensor> inputs, Map<String, Tensor> state, ForwardResult result) {
        var seen = new IdentityHashMap<Tensor, Boolean>();
        inputs.forEach(value -> seen.put(value, true));
        state.values().forEach(value -> seen.put(value, true));
        var pending = new ArrayList<>(result.outputs());
        pending.addAll(result.updates().values());
        while (!pending.isEmpty()) {
            Tensor value = pending.removeLast();
            if (seen.put(value, true) != null) continue;
            var provenance = value.provenance().orElseThrow(() ->
                    new IllegalArgumentException("Custom composition captured an undeclared Tensor input"));
            pending.addAll(provenance.producer().inputs());
        }
    }

    private static <T> T only(List<T> values, String boundary) {
        if (values.size() != 1) throw new IllegalStateException("Model has multiple " + boundary + "s");
        return values.getFirst();
    }
}
