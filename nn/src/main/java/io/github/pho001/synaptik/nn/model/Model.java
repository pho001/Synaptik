package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.capture.GraphBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.StateInitializer;
import io.github.pho001.synaptik.nn.internal.ConditionalPlan;
import io.github.pho001.synaptik.nn.internal.DeclaredPlan;
import io.github.pho001.synaptik.nn.internal.EmptyRepeat;
import io.github.pho001.synaptik.nn.internal.LayerBlockPlan;
import io.github.pho001.synaptik.nn.internal.MergePlan;
import io.github.pho001.synaptik.nn.internal.PositionPlan;
import io.github.pho001.synaptik.nn.internal.PrimitiveBlockPlan;
import io.github.pho001.synaptik.nn.internal.PublicPortNames;
import io.github.pho001.synaptik.nn.internal.RepeatPlan;
import io.github.pho001.synaptik.nn.internal.ScanPlan;
import io.github.pho001.synaptik.nn.internal.SnapshotInitializer;
import io.github.pho001.synaptik.nn.internal.WhilePlan;
import io.github.pho001.synaptik.nn.internal.WiredPlan;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.CallbackProvenance;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.UUID;
import java.util.function.Function;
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
    private static final String OPTIMIZER_ORDER = "synaptik.optimizer.order.v1/";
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

    /**
     * The immutable authored forward graph, before selecting inference or training.
     * @param computation ordered logical publications and canonical state bindings
     * @param structure authored hierarchy and inspection declaration
     * @param precision frozen model precision policy
     * @param inputs user-visible data ports in caller order
     * @param outputNames names of the logical user outputs in publication order
     * @param modeInputIndex optional internal scalar BOOL input, not a user port
     * @param stateSlots metadata keyed by canonical name in the state schema
     */
    public record Source(StatefulGraph computation, ModelStructure structure, PrecisionPolicy precision,
                         List<DataInput> inputs, List<String> outputNames, OptionalInt modeInputIndex,
                         Map<String, StateSlot> stateSlots) {
        /** Freezes metadata and checks the authored ports, state slots and use references. */
        public Source {
            Objects.requireNonNull(computation, "computation");
            Objects.requireNonNull(structure, "structure");
            Objects.requireNonNull(precision, "precision");
            Objects.requireNonNull(modeInputIndex, "modeInputIndex");
            inputs = List.copyOf(inputs);
            outputNames = List.copyOf(outputNames);
            stateSlots = Collections.unmodifiableMap(new LinkedHashMap<>(stateSlots));

            Graph graph = computation.graph().graph();
            if (!computation.graph().gradients().isEmpty() || inputs.isEmpty() || outputNames.isEmpty()
                    || outputNames.size() != computation.forwardOutputCount()
                    || new HashSet<>(outputNames).size() != outputNames.size())
                throw new IllegalArgumentException("Invalid authored forward signature");
            outputNames.forEach(PublicPortNames::validate);
            boolean[] occupied = new boolean[graph.inputs().size()];
            var inputNames = new HashSet<String>();
            var declaredInputs = new ArrayList<TensorDescriptor>(inputs.size());
            for (DataInput input : inputs) {
                if (!inputNames.add(input.name()))
                    throw new IllegalArgumentException("Duplicate authored data port: " + input.name());
                claim(occupied, input.graphInputIndex());
                declaredInputs.add(graph.value(graph.inputs().get(input.graphInputIndex())).descriptor());
            }
            var publications = computation.graph().forwardOutputs();
            var declaredOutputs = publications.subList(0, outputNames.size()).stream()
                    .map(id -> graph.value(id).descriptor()).toList();
            if (!structure.layer().inputs().equals(declaredInputs) || !structure.layer().outputs().equals(declaredOutputs))
                throw new IllegalArgumentException("Authored hierarchy does not match the public graph ports");
            if (modeInputIndex.isPresent()) {
                int mode = modeInputIndex.getAsInt();
                claim(occupied, mode);
                var descriptor = graph.value(graph.inputs().get(mode)).descriptor();
                if (!descriptor.equals(new TensorDescriptor(DataType.BOOL, Shape.scalar())))
                    throw new IllegalArgumentException("Authored mode port must be scalar BOOL");
            }
            var entries = computation.schema().entries();
            if (stateSlots.size() != entries.size())
                throw new IllegalArgumentException("Authored slots must cover the state schema");
            var ownedRoles = new HashSet<Map.Entry<UUID, String>>();
            var updates = new HashSet<Integer>();
            for (int i = 0; i < entries.size(); i++) {
                StateEntry entry = entries.get(i);
                StateSlot slot = stateSlots.get(entry.name());
                if (slot == null || (slot.trainable() && entry.role() != StateRole.PARAMETER)
                        || (slot.initialization().isPresent() && entry.role() != StateRole.RNG)
                        || !ownedRoles.add(Map.entry(slot.ownerId(), slot.localName())))
                    throw new IllegalArgumentException("Invalid authored slot: " + entry.name());
                var binding = computation.bindings().get(i);
                claim(occupied, binding.inputIndex());
                if (binding.updateIndex().isPresent()) {
                    int update = binding.updateIndex().getAsInt();
                    if (update < outputNames.size() || !updates.add(update))
                        throw new IllegalArgumentException("Invalid authored update publication: " + entry.name());
                }
            }
            if (outputNames.size() + updates.size() != publications.size())
                throw new IllegalArgumentException("Unassigned authored publication");
            for (boolean port : occupied)
                if (!port) throw new IllegalArgumentException("Undeclared authored graph input");
            validateUses(structure, graph, stateSlots, new HashSet<>());
            validateComputation(graph, false);
        }

        /** @return the unspecialized authored graph, including aliases */
        public Graph graph() { return computation.graph().graph(); }

        /** @return canonical state names in default optimizer order, excluding frozen parameters */
        public List<String> trainableParameters() {
            var selected = new ArrayList<String>();
            for (var entry : computation.schema().entries()) {
                var name = entry.name();
                if (stateSlots.get(name).trainable()) selected.add(name);
            }
            return trainableOrder(structure, selected);
        }

        private static void claim(boolean[] occupied, int index) {
            if (index < 0 || index >= occupied.length || occupied[index])
                throw new IllegalArgumentException("Invalid or overlapping authored input index: " + index);
            occupied[index] = true;
        }

        private static void validateUses(ModelStructure node, Graph root, Map<String, StateSlot> slots,
                                         HashSet<UUID> useIds) {
            node.useId().ifPresent(id -> {
                if (!useIds.add(id)) throw new IllegalArgumentException("Duplicate authored use ID: " + id);
            });
            for (var name : node.layer().stateNames()) {
                if (!slots.containsKey(name))
                    throw new IllegalArgumentException("Unknown authored state slot at " + node.layer().name() + ": " + name);
            }
            var roles = new HashSet<String>();
            for (var use : node.stateUses()) {
                if (!roles.add(use.role()) || !slots.containsKey(use.slot()))
                    throw new IllegalArgumentException("Invalid state use at " + node.layer().name() + ": " + use);
            }
            node.anchor().ifPresent(anchor -> {
                Graph region = root;
                for (var step : anchor.region()) {
                    if (step.enclosingNode().value() >= region.nodes().size())
                        throw new IllegalArgumentException("Invalid anchor region at " + node.layer().name());
                    region = region.node(step.enclosingNode()).operation().region(step.regionName()).graph();
                }
                if (anchor.result().value() >= region.values().size() || node.layer().outputs().size() != 1
                        || !region.value(anchor.result()).descriptor().equals(node.layer().outputs().getFirst()))
                    throw new IllegalArgumentException("Invalid anchor at " + node.layer().name() + ".output");
            });
            for (var child : node.children()) validateUses(child, root, slots, useIds);
        }

        private static void validateComputation(Graph graph, boolean inScan) {
            for (var node : graph.nodes()) {
                switch (node.operation()) {
                    case GraphOperation.Primitive primitive -> {
                        var inputs = node.inputs().stream().map(id -> graph.value(id).descriptor()).toList();
                        var outputs = node.outputs().stream().map(id -> graph.value(id).descriptor()).toList();
                        if (!OperationInference.matchesResults(primitive.operation(), inputs, outputs))
                            throw new IllegalArgumentException("Invalid authored primitive descriptors at " + node.id());
                    }
                    case GraphOperation.Alias ignored -> {}
                    case GraphOperation.If branch -> {
                        if (!branch.whenTrue().residuals().isEmpty() || !branch.whenFalse().residuals().isEmpty())
                            throw new IllegalArgumentException("Authored If cannot retain residuals at " + node.id());
                        validateComputation(branch.whenTrue().graph(), inScan);
                        validateComputation(branch.whenFalse().graph(), inScan);
                    }
                    case GraphOperation.While loop -> {
                        validateComputation(loop.condition().graph(), inScan);
                        validateComputation(loop.body().graph(), inScan);
                    }
                    case GraphOperation.Scan scan -> {
                        if (scan.lengthAware() || scan.activity().isPresent())
                            throw new IllegalArgumentException("Authored Scan requires a plain step at " + node.id());
                        validateScan(graph, node, scan);
                        validateComputation(scan.body().graph(), true);
                        // Unlike forward binding, admission checks every saved history.
                        // Replaying the enclosing body also validates any nested Scan templates.
                        if (!inScan) ModelAuthoring.scanBody(scan);
                    }
                    default -> throw new IllegalArgumentException("Cannot bind authored operation at " + node.id() + ": " + node.operation());
                }
            }
        }

        private static void validateScan(Graph graph, GraphNode node, GraphOperation.Scan scan) {
            var region = scan.body();
            var step = region.graph();
            int carries = scan.carryCount();
            var firstSequence = graph.value(node.inputs().get(carries)).descriptor().shape();
            if (!firstSequence.isRanked() || firstSequence.rank() == 0)
                throw new IllegalArgumentException("Authored Scan requires a sequence time axis at " + node.id());
            var time = firstSequence.dimension(0);

            for (int i = 0; i < scan.sequenceCount(); i++) {
                int port = carries + i;
                var sequence = graph.value(node.inputs().get(port)).descriptor();
                var slice = step.value(step.inputs().get(port)).descriptor();
                if (!matchesScanStack(sequence, slice, time))
                    throw new IllegalArgumentException("Authored Scan sequence " + i + " descriptor mismatch at " + node.id());
            }
            int results = region.results().size();
            for (int i = carries; i < results; i++) {
                var history = graph.value(node.outputs().get(i)).descriptor();
                var emission = step.value(region.results().get(i)).descriptor();
                if (!matchesScanStack(history, emission, time))
                    throw new IllegalArgumentException("Authored Scan emission " + (i - carries) + " descriptor mismatch at " + node.id());
            }
            for (int i = 0; i < region.residuals().size(); i++) {
                var history = graph.value(node.outputs().get(results + i)).descriptor();
                var residual = step.value(region.residuals().get(i)).descriptor();
                if (!matchesScanStack(history, residual, time))
                    throw new IllegalArgumentException("Authored Scan residual " + i + " descriptor mismatch at " + node.id());
            }
        }

        private static boolean matchesScanStack(TensorDescriptor stacked, TensorDescriptor step, Dimension time) {
            var outer = stacked.shape();
            var inner = step.shape();
            if (!stacked.hasSameElementType(step) || !outer.isRanked() || !inner.isRanked()
                    || outer.rank() - 1 != inner.rank() || !outer.dimension(0).equals(time)) return false;
            for (int i = 0; i < inner.rank(); i++)
                if (!outer.dimension(i + 1).equals(inner.dimension(i))) return false;
            return true;
        }

    }

    /**
     * A named public data port at its position in the authored graph.
     * @param name public port name
     * @param graphInputIndex position in {@link Graph#inputs()}
     * @param policy preparation applied to the declared runtime descriptor
     */
    public record DataInput(String name, int graphInputIndex, InputPolicy policy) {
        /** Validates the port name, position and input policy. */
        public DataInput {
            PublicPortNames.validate(name);
            if (graphInputIndex < 0) throw new IllegalArgumentException("Negative graph input index");
            Objects.requireNonNull(policy, "policy");
        }
    }

    /** Preparation of a user argument before the first authored use. */
    public enum InputPolicy {
        /** Preserves the declared descriptor. */
        EXACT,
        /** Uses the model's frozen input preparation policy. */
        MODEL_PRECISION
    }

    /**
     * State identity and optional portable cold initialization, independent of stored bytes.
     * @param ownerId stable identity of the state owner
     * @param localName local slot name at the owner
     * @param trainable whether default optimization includes the slot
     * @param initialization portable recipe, absent for supplied or legacy initialization
     */
    public record StateSlot(UUID ownerId, String localName, boolean trainable,
                            Optional<InitializationRecipe> initialization) {
        /** Validates the owner, slot name and recipe. */
        public StateSlot {
            Objects.requireNonNull(ownerId, "ownerId");
            StateEntry.validateName(localName);
            Objects.requireNonNull(initialization, "initialization");
        }
    }

    /** Portable descriptions of how to initialize new state, not arbitrary Java callbacks. */
    public sealed interface InitializationRecipe {
        /** @return the fixed seed supplied by the authoring family */
        long seed();

        /**
         * Initializes an RNG state with its derived seed and a zero counter.
         * @param seed derived seed for this slot
         */
        record Rng(long seed) implements InitializationRecipe {}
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
    private final boolean explicitDefinition;
    private final List<LayerInfo> layers;
    private final ModelStructure detachedStructure;
    private final Optional<Source> source;
    private final Set<String> authoredStateDeclarations;

    private record Inspection(ModelStructure tree, List<LayerInfo> rows) {}

    private Model(PrecisionPolicy precision, List<TensorDescriptor> inputs, StateSchema schema,
                  Map<String, Tensor> stateInputs, Map<String, Initialization> initialization,
                  Definition definition) {
        this(precision, inputs, schema, stateInputs, initialization, definition, null, null, null, true,
                boundary -> new Inspection(new ModelStructure(boundary, List.of(), Map.of()), List.of(boundary)));
    }

    Model(PrecisionPolicy precision, List<TensorDescriptor> inputs, StateSchema schema,
          Map<String, Tensor> stateInputs, Map<String, Initialization> initialization,
          Definition definition, List<Tensor> prototypeInputs, ForwardResult prototypeResult,
          List<LayerInfo> layers, List<String> trainableParameters, ModelStructure declaration) {
        this(precision, inputs, schema, stateInputs, initialization, definition, prototypeInputs, prototypeResult,
                trainableParameters, false, boundary -> new Inspection(declaration, layers));
    }

    private Model(PrecisionPolicy precision, List<TensorDescriptor> inputs, StateSchema schema,
                  Map<String, Tensor> stateInputs, Map<String, Initialization> initialization,
                  Definition definition, List<Tensor> prototypeInputs, ForwardResult prototypeResult,
                  List<String> trainableParameters, boolean explicitDefinition,
                  Function<LayerInfo, Inspection> inspect) {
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
        this.explicitDefinition = explicitDefinition;
        this.source = Optional.empty();
        this.authoredStateDeclarations = Set.of();
        List<Tensor> prototypes = prototypeInputs == null
                ? this.inputs.stream().map(Tensor::input).toList() : prototypeInputs;
        ForwardResult result = prototypeResult == null
                ? scope.call(() -> apply(prototypes, ForwardMode.INFERENCE)) : prototypeResult;
        validateResult(prototypes, result, ForwardMode.INFERENCE);
        this.outputs = result.outputs().stream().map(Tensor::descriptor).toList();
        var inspection = inspect.apply(boundary("Custom"));
        this.detachedStructure = inspection.tree();
        this.layers = inspection.rows() == null ? inspectionRows(detachedStructure) : List.copyOf(inspection.rows());
    }

    private Model(Source authored, StateSnapshot state) {
        this.precision = authored.precision();
        this.scope = switch (precision) {
            case MIXED_FLOAT16, MIXED_BFLOAT16 -> Autocast.to(precision.computeType());
            default -> Autocast.disabled();
        };
        this.detachedStructure = null;
        this.inputs = authored.structure().layer().inputs();
        this.outputs = authored.structure().layer().outputs();
        this.schema = authored.computation().schema();
        if (!schema.equals(state.schema()))
            throw new IllegalArgumentException("Snapshot schema differs from the authored model schema");
        var bindings = new LinkedHashMap<String, Tensor>();
        var parameters = new ArrayList<String>();
        for (var entry : schema.entries()) {
            String name = entry.name();
            bindings.put(name, Tensor.input(entry.descriptor()));
            if (entry.role() == StateRole.PARAMETER) parameters.add(name);
        }
        this.stateInputs = Collections.unmodifiableMap(bindings);
        this.parameters = List.copyOf(parameters);
        this.trainableParameters = authored.trainableParameters();
        this.initialization = Map.copyOf(snapshotInitializers(state));
        this.definition = null;
        this.explicitDefinition = false;
        this.layers = inspectionRows(authored.structure());
        this.source = Optional.of(authored);
        this.authoredStateDeclarations = authored.stateSlots().keySet();
    }

    private static Inspection planInspection(DeclaredPlan plan, LayerInfo boundary) {
        var tree = plan.declaration(boundary);
        if (!(plan instanceof MergePlan merge)) return new Inspection(tree, null);

        // A branch's descriptive tree can contain labels that look like composition scopes.
        // Its already declared flat rows decide what belongs in the enclosing summary.
        var rows = new ArrayList<LayerInfo>();
        var children = tree.children();
        for (int i = 0; i < merge.branches().size(); i++) {
            var child = merge.branches().get(i).model();
            var canonical = merge.state().names(child);
            String prefix = children.get(i).layer().name() + "/";
            for (var row : child.layers())
                rows.add(new LayerInfo(prefix + row.name(), row.kind(), row.inputs(), row.outputs(),
                        row.stateNames().stream().map(canonical::get).toList()));
        }
        rows.add(children.getLast().layer());
        return new Inspection(tree, rows);
    }

    private static List<LayerInfo> inspectionRows(ModelStructure tree) {
        var rows = new ArrayList<LayerInfo>();
        inspectionRows(tree, rows);
        return List.copyOf(rows);
    }

    private static void inspectionRows(ModelStructure node, List<LayerInfo> rows) {
        // A scope's wiring markers and a structured block's internal uses are not summary steps.
        switch (node.layer().kind()) {
            case "ScopeInput", "ScopeOutput", "BlockOutput", "OpaqueOutput", "RepeatPort", "RecurrentOutput" -> {}
            case "Sequential", "Branch", "Merging", "Residual" -> {
                if (node.children().isEmpty()) rows.add(node.layer());
                else for (var child : node.children()) inspectionRows(child, rows);
            }
            case "Projection" -> {
                for (var child : node.children()) inspectionRows(child, rows);
                // Detached projections already contain the Select row for their publication.
                if (node.anchor().isPresent()) rows.add(node.layer());
            }
            case "Wired" -> {
                for (var child : node.children())
                    if (!child.layer().kind().equals("ScopeInput") && !child.layer().kind().equals("ScopeOutput"))
                        rows.add(child.layer());
            }
            default -> rows.add(node.layer());
        }
    }

    private Model(Model source, Map<String, Initialization> initialization, List<String> trainableParameters,
                  List<LayerInfo> layers, ModelStructure structure, Optional<Source> authored) {
        this(source, initialization, trainableParameters, layers, structure, authored, source.authoredStateDeclarations);
    }

    private Model(Model source, Map<String, Initialization> initialization, List<String> trainableParameters,
                  List<LayerInfo> layers, ModelStructure structure, Optional<Source> authored,
                  Set<String> authoredStateDeclarations) {
        precision = source.precision;
        scope = source.scope;
        inputs = source.inputs;
        outputs = source.outputs;
        schema = source.schema;
        stateInputs = source.stateInputs;
        parameters = source.parameters;
        this.trainableParameters = trainableParameters;
        this.initialization = Map.copyOf(initialization);
        definition = authored.isEmpty() ? source.definition : null;
        explicitDefinition = source.explicitDefinition;
        this.layers = layers;
        this.detachedStructure = authored.isEmpty() ? structure : null;
        this.source = authored;
        this.authoredStateDeclarations = authoredStateDeclarations;
    }

    boolean hasExplicitDefinition() { return explicitDefinition; }

    boolean declaresAuthoredSlot(String name) { return authoredStateDeclarations.contains(name); }

    Model withSource(Source authored, Set<String> stateDeclarations) {
        var publications = authored.computation().graph().forwardOutputs();
        for (int i = 0; i < outputs.size(); i++)
            if (!outputs.get(i).equals(authored.graph().value(publications.get(i)).descriptor()))
                throw new IllegalArgumentException("Authored output descriptor differs at index " + i);
        return new Model(this, initialization, trainableParameters, layers, null, Optional.of(authored),
                Set.copyOf(stateDeclarations));
    }

    private Optional<Source> configuredSource(List<String> selected, String overriddenInitialization) {
        return source.map(authored -> {
            var slots = new LinkedHashMap<String, StateSlot>();
            var trainable = new HashSet<>(selected);
            authored.stateSlots().forEach((name, slot) -> slots.put(name,
                    new StateSlot(slot.ownerId(), slot.localName(), trainable.contains(name),
                            name.equals(overriddenInitialization) ? Optional.empty() : slot.initialization())));
            var tree = overriddenInitialization == null ? authored.structure()
                    : AuthoredLinear.withoutRecipe(authored.structure(), Set.of(overriddenInitialization));
            return new Source(authored.computation(), withTrainableOrder(tree, schema, slots, selected),
                    authored.precision(), authored.inputs(), authored.outputNames(), authored.modeInputIndex(), slots);
        });
    }

    // Membership remains in the slots; only a noncanonical preference needs descriptive metadata.
    static ModelStructure withTrainableOrder(ModelStructure tree, StateSchema schema, Map<String, StateSlot> slots,
                                             List<String> selected) {
        int position = 0;
        var canonical = true;
        for (var entry : schema.entries()) {
            if (!slots.get(entry.name()).trainable()) continue;
            if (!selected.get(position++).equals(entry.name())) {
                canonical = false;
                break;
            }
        }
        var original = tree.attributes();
        var unordered = withoutTrainableOrder(original);
        if (canonical && unordered == original) return tree;
        var attributes = unordered == original ? new LinkedHashMap<>(original) : unordered;
        if (!canonical) {
            for (int i = 0; i < selected.size(); i++) attributes.put(OPTIMIZER_ORDER + i, selected.get(i));
        }
        return new ModelStructure(tree.layer(), tree.children(), attributes, tree.useId(), tree.stateUses(), tree.anchor());
    }

    private static List<String> trainableOrder(ModelStructure tree, List<String> canonical) {
        var attributes = tree.attributes();
        var name = attributes.get(OPTIMIZER_ORDER + "0");
        if (name == null) return List.copyOf(canonical);
        var remaining = new HashSet<>(canonical);
        var selected = new ArrayList<String>(canonical.size());
        for (int next = 1; name != null; next++) {
            if (remaining.remove(name)) selected.add(name);
            name = attributes.get(OPTIMIZER_ORDER + next);
        }
        // Revisions may prune slots. The surviving explicit order comes before any new selection.
        for (var slot : canonical) if (remaining.contains(slot)) selected.add(slot);
        return List.copyOf(selected);
    }

    static Map<String, String> withoutTrainableOrder(Map<String, String> attributes) {
        if (!attributes.containsKey(OPTIMIZER_ORDER + "0")) return attributes;
        var nested = new LinkedHashMap<>(attributes);
        nested.keySet().removeIf(key -> key.startsWith(OPTIMIZER_ORDER));
        return nested;
    }

    private LayerInfo boundary(String kind) {
        return new LayerInfo("model", kind, inputs, outputs, List.copyOf(stateInputs.keySet()));
    }

    private static ModelStructure validateDetachedDeclaration(StateSchema schema, LayerInfo boundary, ModelStructure tree) {
        Objects.requireNonNull(tree, "declaration result");
        if (!boundary.inputs().equals(tree.layer().inputs()) || !boundary.outputs().equals(tree.layer().outputs()))
            throw new IllegalArgumentException("Declared root boundary does not match model descriptors");
        validateDetachedUses(schema, tree);
        return tree;
    }

    private static void validateDetachedUses(StateSchema schema, ModelStructure node) {
        if (node.useId().isPresent())
            throw new IllegalArgumentException("Detached declaration cannot reference an authored use: " + node.layer().name());
        for (String name : node.layer().stateNames()) schema.entry(name);
        for (ModelStructure child : node.children()) validateDetachedUses(schema, child);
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
     * Opens a symbolic model directly from an authored graph and its detached values.
     * Neither a Java definition nor a fresh initializer is executed. Forward binds the
     * graph to explicit inputs, state and mode; {@link #initialState()} supplies the saved values.
     * @param source immutable authored computation and model declarations
     * @param state exact snapshot of the authored model slots
     * @return symbolic model backed by the authored graph
     */
    public static Model fromSource(Source source, StateSnapshot state) {
        return new Model(Objects.requireNonNull(source, "source"), Objects.requireNonNull(state, "state"));
    }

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
        if (!(definition instanceof DeclaredPlan plan))
            return new Model(precision, inputs, schema, stateInputs, initializations, definition);
        // Retrying a wiring plan as an opaque callback would bypass its child boundaries.
        var model = new Model(precision, inputs, schema, stateInputs, initializations, definition, null, null, null,
                !(plan instanceof MergePlan || plan instanceof WiredPlan),
                boundary -> planInspection(plan, boundary));
        return switch (plan) {
            case EmptyRepeat ignored -> ModelAuthoring.captureEmptyRepeat(model);
            case PositionPlan position -> ModelAuthoring.capturePositions(model, position);
            case LayerBlockPlan block -> model.scope.call(() -> ModelAuthoring.captureBlock(model, block));
            case PrimitiveBlockPlan ignored -> captureFamily(plan, model, ModelAuthoring::capturePrimitive);
            case MergePlan merge -> captureFamily(plan, model, inspected -> ModelAuthoring.captureMerge(inspected, merge));
            case WiredPlan wired -> captureFamily(plan, model, inspected -> ModelAuthoring.captureWired(inspected, wired));
            case RepeatPlan repeat -> captureFamily(plan, model, inspected -> ModelAuthoring.captureRepeat(inspected, repeat));
            case ConditionalPlan branch -> captureFamily(plan, model, inspected -> ModelAuthoring.captureConditional(inspected, branch));
            case WhilePlan loop -> captureFamily(plan, model, inspected -> ModelAuthoring.captureWhile(inspected, loop));
            case ScanPlan scan -> captureFamily(plan, model, inspected -> ModelAuthoring.captureScan(inspected, scan));
            default -> model;
        };
    }

    /**
     * Defines an opaque Java computation with cold initialization recipes and a descriptive declaration.
     * The declaration is invoked exactly once after ordinary inference, receiving the default {@code Custom}
     * layer. Its root must match the inferred model input and output descriptors. All referenced state
     * names must belong to the schema, and no node may claim an authored graph use or anchor. The declaration
     * does not infer connections or make the Java computation editably portable.
     *
     * @param precision canonical-state and forward autocast policy
     * @param inputs nonempty ordered runtime input descriptors, separate from named state
     * @param schema complete canonical state declarations
     * @param stateInputs canonical names bound to distinct matching symbolic input leaves
     * @param initializations canonical names bound to cold initializer/seed recipes; omitted entries require explicit bytes
     * @param definition pure thread-safe symbolic callback that uses only declared input leaves and preserves output descriptors across modes
     * @param declaration builds an immutable descriptive tree from the default inferred layer without executing forward or initializing state
     * @return symbolic model whose flat summary contains its declared opaque boundary
     */
    public static Model define(PrecisionPolicy precision, List<TensorDescriptor> inputs,
                               StateSchema schema, Map<String, Tensor> stateInputs,
                               Map<String, Initialization> initializations, Definition definition,
                               Function<LayerInfo, ModelStructure> declaration) {
        Objects.requireNonNull(declaration, "declaration");
        return new Model(precision, inputs, schema, stateInputs, initializations, definition, null, null, null, true,
                boundary -> {
                    var tree = validateDetachedDeclaration(schema, boundary, declaration.apply(boundary));
                    return new Inspection(tree, List.of(tree.layer()));
                });
    }

    private static Model captureFamily(DeclaredPlan plan, Model inspected, UnaryOperator<Model> capture) {
        try {
            return inspected.scope.call(() -> capture.apply(inspected));
        } catch (UnsupportedOperationException unsupported) {
            // Borrowed graph anchors are not valid in a Java-only fallback.
            var declaration = plan.fallbackDeclaration(inspected.detachedStructure, DetachedPresentation::of);
            return inspected.withDeclaredInspection(inspected.layers, declaration);
        }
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
        if (trainableParameters.equals(selected)) return this;
        var checked = checkedTrainable(parameters, selected);
        return new Model(this, initialization, checked, layers, detachedStructure, configuredSource(checked, null));
    }

    /**
     * Replaces one cold recipe, preserving state identities, precision and selection.
     * In an authored source, this removes the overridden slot's portable initialization recipe.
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
        return new Model(this, recipes, trainableParameters, layers, detachedStructure, configuredSource(trainableParameters, name));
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
     * Explicit declared hierarchy, taken from the authored source when available.
     * Obtaining it never invokes the symbolic definition.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelStructure0"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public ModelStructure structure() { return source.isPresent() ? source.orElseThrow().structure() : detachedStructure; }

    /**
     * Returns the authored computation when it can be bound without invoking its Java definition.
     * An opaque custom declaration does not itself produce a source.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="callModelSource0"}
     * @return the immutable pre-mode source, or empty when no authored computation is available
     */
    public Optional<Source> source() { return source; }

    // Finalize a Java-only fallback after portable capture has failed.
    Model withDeclaredInspection(List<LayerInfo> flatLayers, ModelStructure declaration) {
        var detached = withoutAuthoredUses(declaration);
        if (layers == flatLayers && detachedStructure == detached) return this;
        return new Model(this, initialization, trainableParameters, List.copyOf(flatLayers), detached, Optional.empty());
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
        for (StateEntry entry : schema.entries()) {
            Tensor value = Objects.requireNonNull(state.get(entry.name()), "state value");
            if (!entry.descriptor().equals(value.descriptor()))
                throw new IllegalArgumentException("Model state descriptor mismatch: " + entry.name());
        }
        if (source.isPresent()) {
            Source authored = source.orElseThrow();
            var arguments = new ArrayList<Tensor>(Collections.nCopies(authored.graph().inputs().size(), null));
            for (int i = 0; i < actual.size(); i++)
                arguments.set(authored.inputs().get(i).graphInputIndex(), actual.get(i));
            authored.modeInputIndex().ifPresent(index ->
                    arguments.set(index, Tensor.scalar(ScalarValue.bool(mode == ForwardMode.TRAINING))));
            for (int i = 0; i < schema.entries().size(); i++)
                arguments.set(authored.computation().bindings().get(i).inputIndex(),
                        state.get(schema.entries().get(i).name()));
            var bound = GraphBinding.bind(authored.computation(), arguments);
            return new ForwardResult(bound.outputs(), mode == ForwardMode.TRAINING ? bound.updates() : Map.of());
        }
        var replacements = new IdentityHashMap<Tensor, Tensor>();
        for (StateEntry entry : schema.entries()) {
            Tensor value = state.get(entry.name());
            Tensor original = stateInputs.get(entry.name());
            if (original != value) replacements.put(original, value);
        }
        return scope.call(() -> {
            boolean rebind = !replacements.isEmpty();
            List<Tensor> appliedInputs = rebind ? actual.stream().map(value -> Tensor.input(value.descriptor())).toList() : actual;
            ForwardResult result = apply(appliedInputs, mode);
            if (rebind) {
                for (int index = 0; index < appliedInputs.size(); index++)
                    replacements.put(appliedInputs.get(index), actual.get(index));
                result = rebindResult(result, replacements);
            }
            validateResult(actual, state, result, mode);
            validateOutputs(result);
            return result;
        });
    }

    // Only the independent capture passes private data and state formals here. Comparisons
    // against the original Java definition must not watch caller-owned tensor identities.
    ForwardResult traceDefinition(List<Tensor> inputs, Map<String, Tensor> state, ForwardMode mode) {
        ForwardResult result = scope.call(() -> CallbackProvenance.requireUnobserved(inputs, state.values(),
                () -> apply(inputs, state, mode)));
        if (!state.isEmpty()) {
            var replacements = new IdentityHashMap<Tensor, Tensor>();
            stateInputs.forEach((name, original) -> replacements.put(original, state.get(name)));
            result = rebindResult(result, replacements);
        }
        validateResult(inputs, state, result, mode);
        validateOutputs(result);
        return result;
    }

    private static ForwardResult rebindResult(ForwardResult result, Map<Tensor, Tensor> replacements) {
        var roots = new ArrayList<>(result.outputs());
        roots.addAll(result.updates().values());
        List<Tensor> rebound = TensorExpressions.substitute(roots, replacements);
        var updates = new LinkedHashMap<String, Tensor>();
        int output = result.outputs().size();
        for (String name : result.updates().keySet()) updates.put(name, rebound.get(output++));
        return new ForwardResult(rebound.subList(0, result.outputs().size()), updates);
    }

    private void validateOutputs(ForwardResult result) {
        if (result.outputs().size() != outputs.size()) throw new IllegalArgumentException("Model output count changed");
        for (int i = 0; i < outputs.size(); i++)
            if (!outputs.get(i).equals(result.outputs().get(i).descriptor()))
                throw new IllegalArgumentException("Model output descriptor changed at index " + i);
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
                    // Independent opaque tracing supplies private state formals. Keep them
                    // in the wrapped callback rather than rebinding to the original leaves.
                    ForwardResult result;
                    if (source.isPresent()) result = forward(values, state, mode);
                    else if (explicitDefinition && !stateInputs.equals(state)) result = apply(values, state, mode);
                    else result = forward(values, mode);
                    return new ForwardResult(List.of(transform.apply(result.output())), result.updates());
                }, null, null, trainableParameters, explicitDefinition, this::transformInspection);
    }

    private Inspection transformInspection(LayerInfo boundary) {
        var original = detachedStructure != null ? detachedStructure : withoutAuthoredUses(DetachedPresentation.of(this));
        var transform = new LayerInfo("transform/" + layers.size(), "Transform", outputs, boundary.outputs(), List.of());
        var rows = new ArrayList<>(layers);
        rows.add(transform);
        var step = new ModelStructure(transform, List.of(), Map.of());
        // An opaque declaration can itself be labeled Sequential; do not flatten its descriptive children.
        boolean opaqueBoundary = layers.size() == 1 && layers.getFirst() == original.layer();
        if (original.layer().kind().equals("Sequential") && !opaqueBoundary) {
            var root = original.layer();
            var children = new ArrayList<>(original.children());
            children.add(step);
            return new Inspection(new ModelStructure(new LayerInfo(root.name(), root.kind(), root.inputs(),
                    boundary.outputs(), root.stateNames()), children, original.attributes()), rows);
        }
        var root = new LayerInfo(boundary.name(), "Sequential", boundary.inputs(), boundary.outputs(), boundary.stateNames());
        return new Inspection(new ModelStructure(root, List.of(original, step), Map.of()), rows);
    }

    private static ModelStructure withoutAuthoredUses(ModelStructure node) {
        var attributes = withoutTrainableOrder(node.attributes());
        var children = node.children();
        ArrayList<ModelStructure> detached = null;
        for (int i = 0; i < children.size(); i++) {
            var child = children.get(i);
            var next = withoutAuthoredUses(child);
            if (next != child) {
                if (detached == null) detached = new ArrayList<>(children);
                detached.set(i, next);
            }
        }
        if (detached == null && attributes == node.attributes() && node.useId().isEmpty()) return node;
        return new ModelStructure(node.layer(), detached == null ? children : detached, attributes);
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
        return apply(inputs, stateInputs, mode);
    }

    private ForwardResult apply(List<Tensor> inputs, Map<String, Tensor> state, ForwardMode mode) {
        return Objects.requireNonNull(definition.apply(inputs, state, mode), "forward result");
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
            result.put(entry.name(), new Initialization(new SnapshotInitializer(snapshot, entry), 0));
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
