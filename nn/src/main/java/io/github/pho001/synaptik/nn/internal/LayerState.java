package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.transformer.TransformerNormalization;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Collections;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;

/** Cold block wiring and explicit per-forward state threading, not a runtime or module owner. */
public final class LayerState {
    private final PrecisionPolicy policy;
    private final Map<String, StateEntry> entries = new LinkedHashMap<>();
    private final Map<String, Tensor> bindings = new LinkedHashMap<>();
    private final Map<String, Model.Initialization> initializations = new LinkedHashMap<>();
    private final IdentityHashMap<Tensor, String> identities = new IdentityHashMap<>();
    private final IdentityHashMap<Model, Map<String, String>> children = new IdentityHashMap<>();
    private final HashSet<String> frozen = new HashSet<>();
    private Map<String, UUID> parameterOwners;
    private boolean sealed;

    public LayerState(PrecisionPolicy policy) { this.policy = Objects.requireNonNull(policy, "policy"); }

    public void add(Model child) { add("", child); }

    public void add(String prefix, Model child) { children.put(child, bindChild(prefix, child)); }

    /** Resolves local declaration order against the canonical slots of this composition. */
    public Map<String, String> bindChild(String prefix, Model child) {
        checkMutable();
        if (child.precision() != policy) throw new IllegalArgumentException("Child precision mismatch");
        var selected = new HashSet<>(child.trainableParameters());
        var names = new LinkedHashMap<String, String>();
        for (StateEntry entry : child.schema().entries()) {
            Tensor leaf = child.stateInputs().get(entry.name());
            StateEntry scoped = new StateEntry(prefix + entry.name(), entry.role(), entry.descriptor());
            String canonical = bind(scoped, leaf, child.initializations().get(entry.name()));
            if (entry.role() == StateRole.PARAMETER && !selected.contains(entry.name())) frozen.add(canonical);
            names.put(entry.name(), canonical);
        }
        return Collections.unmodifiableMap(names);
    }

    public List<StateEntry> entries() { return List.copyOf(entries.values()); }

    public Map<String, Tensor> bindings() { return Collections.unmodifiableMap(bindings); }

    public Map<String, Model.Initialization> initializations() { return Collections.unmodifiableMap(initializations); }

    public void overrideInitializations(Map<String, Model.Initialization> overrides) {
        checkMutable();
        initializations.putAll(overrides);
    }

    public List<String> trainableParameters(StateSchema schema) {
        return schema.entries().stream().filter(entry -> entry.role() == StateRole.PARAMETER && !frozen.contains(entry.name()))
                .map(StateEntry::name).toList();
    }

    public String canonicalName(Tensor leaf) { return identities.get(leaf); }

    public Map<Model, Map<String, String>> authoredChildren() {
        return Collections.unmodifiableMap(children);
    }

    public Map<String, String> names(Model child) {
        return Objects.requireNonNull(children.get(child), "Undeclared child model");
    }

    public Tensor parameter(String name, Shape shape, Initializer initializer, long seed) {
        checkMutable();
        Tensor leaf = Tensor.input(policy.parameterType(), shape);
        bind(new StateEntry(name, StateRole.PARAMETER, leaf.descriptor()), leaf,
                new Model.Initialization(initializer, seed));
        return leaf;
    }

    /** Allocates one owner at declaration for a group of parameters, independently of their state paths. */
    public StateDeclaration ownedParameters() {
        checkMutable();
        if (parameterOwners == null) parameterOwners = new LinkedHashMap<>();
        var owner = UUID.randomUUID();
        return (name, shape, initializer, seed) -> {
            var parameter = parameter(name, shape, initializer, seed);
            parameterOwners.put(name, owner);
            return parameter;
        };
    }

    public UUID parameterOwner(String name, UUID defaultOwner) {
        return parameterOwners == null ? defaultOwner : parameterOwners.getOrDefault(name, defaultOwner);
    }

    public void rng(String name, long seed) {
        checkMutable();
        Tensor leaf = Tensor.input(DataType.INT64, Shape.of(2));
        bind(new StateEntry(name, StateRole.RNG, leaf.descriptor()), leaf,
                new Model.Initialization(Initializers.rng(), seed));
    }

    public String bind(StateEntry entry, Tensor leaf, Model.Initialization initialization) {
        checkMutable();
        String canonical = identities.getOrDefault(leaf, entry.name());
        StateEntry declaration = canonical.equals(entry.name()) ? entry
                : new StateEntry(canonical, entry.role(), entry.descriptor());
        StateEntry previous = entries.get(canonical);
        if (previous != null && (!previous.equals(declaration) || bindings.get(canonical) != leaf))
            throw new IllegalArgumentException("Conflicting block state: " + canonical);
        if (initialization != null) {
            Model.Initialization old = initializations.putIfAbsent(canonical, initialization);
            if (old != null && !old.equals(initialization))
                throw new IllegalArgumentException("Conflicting block initialization: " + canonical);
        }
        entries.put(canonical, declaration);
        bindings.put(canonical, leaf);
        identities.put(leaf, canonical);
        return canonical;
    }

    public static void requireMutableControlState(StateEntry entry) {
        if (entry.role() == StateRole.PARAMETER)
            throw new IllegalArgumentException("NN control-flow bodies cannot update parameters: " + entry.name());
    }

    public static Tensor current(String name, Map<String, Tensor> state, Map<String, Tensor> updates) {
        Tensor value = updates.get(name);
        if (value == null) value = state.get(name);
        if (value == null) throw new IllegalArgumentException("Missing block state: " + name);
        return value;
    }

    public Tensor dropout(String name, Tensor value, double probability, Map<String, Tensor> state,
                          ForwardMode mode, Map<String, Tensor> updates) {
        if (mode == ForwardMode.INFERENCE || probability == 0) return value;
        var sampled = value.dropout(probability, GraphRngState.fromTensor(current(name, state, updates)));
        updates.put(name, sampled.nextState().tensor());
        return sampled.output();
    }

    public ForwardResult forward(Model child, List<Tensor> inputs, Map<String, Tensor> state,
                                 ForwardMode mode, Map<String, Tensor> updates) {
        return forward(child, names(child), inputs, state, mode, updates);
    }

    public ForwardResult forward(Model child, Map<String, String> names, List<Tensor> inputs,
                                 ForwardMode mode, Map<String, Tensor> updates) {
        return forward(child, names, inputs, bindings, mode, updates);
    }

    private static ForwardResult forward(Model child, Map<String, String> names, List<Tensor> inputs,
                                         Map<String, Tensor> state, ForwardMode mode, Map<String, Tensor> updates) {
        var values = new LinkedHashMap<String, Tensor>();
        names.forEach((local, canonical) -> values.put(local, current(canonical, state, updates)));
        ForwardResult result = child.forward(inputs, values, mode);
        result.updates().forEach((local, next) -> updates.put(names.get(local), next));
        return result;
    }

    public Model model(List<TensorDescriptor> inputs, Model.Definition definition) {
        checkMutable();
        sealed = true;
        var schema = new StateSchema(entries());
        var model = Model.define(policy, inputs, schema, bindings, initializations, definition);
        return model.withTrainableParameters(trainableParameters(schema));
    }

    public Model model(String name, String kind, Map<String, String> attributes,
                       List<TensorDescriptor> inputs, Model.Definition definition) {
        Model model = model(inputs, definition);
        return describe(model, name, kind, attributes);
    }

    public Model authoredModel(String name, String kind, Map<String, String> attributes, List<TensorDescriptor> inputs,
                               List<String> inputRoles, List<String> outputRoles, Model.Definition definition) {
        return model(inputs, new LayerBlockPlan(name, kind, attributes, inputRoles, outputRoles, this, definition));
    }

    public static Model describe(Model model, String name, String kind, Map<String, String> attributes) {
        var layer = new LayerInfo(name, kind, model.inputDescriptors(), model.outputDescriptors(),
                model.schema().entries().stream().map(StateEntry::name).toList());
        return model.withInspection(List.of(layer), new ModelStructure(layer, List.of(), attributes));
    }

    public static Map<String, String> metadata(Object... pairs) {
        var result = new LinkedHashMap<String, String>();
        for (int i = 0; i < pairs.length; i += 2) result.put((String) pairs[i], String.valueOf(pairs[i + 1]));
        return Map.copyOf(result);
    }

    public TensorDescriptor prepared(TensorDescriptor input) {
        if (!input.dataType().isFloating()) throw new IllegalArgumentException("Block input must be floating");
        if (input.dataType() == DataType.FLOAT64 && policy.parameterType() != DataType.FLOAT64)
            throw new IllegalArgumentException("Block will not implicitly narrow FLOAT64");
        DataType type = switch (policy) {
            case MIXED_FLOAT16, MIXED_BFLOAT16 -> input.dataType();
            default -> policy.parameterType();
        };
        return type == input.dataType() ? input : new TensorDescriptor(type, input.shape());
    }

    public Tensor prepare(Tensor input) {
        DataType type = prepared(input.descriptor()).dataType();
        return input.descriptor().dataType() == type ? input : input.cast(type);
    }

    public static ModelBuilder builder(String name, TensorDescriptor input, PrecisionPolicy policy, InitializationOptions options) {
        Objects.requireNonNull(options, "options");
        return Model.builder().input(input).precision(policy).seed(options.seed())
                .weights(options.weights()).biases(options.biases()).named(name);
    }

    public static Model normalization(String name, TensorDescriptor input, long width,
                                      TransformerNormalization normalization, double epsilon,
                                      PrecisionPolicy precision, InitializationOptions initialization) {
        var builder = Model.builder().input(input).precision(precision).seed(initialization.seed())
                .biases(initialization.biases()).named(name);
        return (normalization == TransformerNormalization.LAYER_NORM
                ? builder.layerNorm(Shape.of(width), epsilon)
                : builder.rmsNorm(Shape.of(width), epsilon)).build();
    }

    public static Tensor masked(Tensor input, Tensor mask) {
        return mask == null ? input : Tensor.where(mask.expandDims(-1), input,
                Tensor.full(Shape.scalar(), ScalarValue.zero(input.descriptor().dataType())));
    }

    public static void probability(double value) {
        if (!Double.isFinite(value) || value < 0 || value >= 1)
            throw new IllegalArgumentException("Dropout must be finite in [0,1)");
    }

    private void checkMutable() {
        if (sealed) throw new IllegalStateException("Block declarations are already frozen");
    }
}
