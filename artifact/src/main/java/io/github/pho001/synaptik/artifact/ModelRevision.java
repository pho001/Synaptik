package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.ProgramCodec;
import io.github.pho001.synaptik.artifact.internal.RevisionCapture;
import io.github.pho001.synaptik.artifact.internal.RevisionModels;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.training.Optimizer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.BiFunction;

/**
 * Cold editing of a model definition and preparation of a separate model artifact.
 * A revision can reuse state with matching canonical declarations. Preparing training captures
 * a fresh objective and fresh optimizer state. Opening an artifact for execution continues to
 * use its stored programs directly.
 *
 * <p>Authored models open directly from their source without reconstructing layer computations.
 * Legacy inspection hierarchies are reconstructed only when their declared configuration
 * reproduces the stored graph. A Wired
 * scope uses ordered children and explicit positional ports. Each child input uses an
 * {@code input/N} attribute and each scope output uses an {@code output/N} attribute. A
 * reference is {@code in:N} (scope input) or {@code out:N:child-name} (child output).
 * Children can use outputs of preceding children. A Captured scope exposes the stored
 * inference outputs via references {@code captured:N} or a saved logical value via
 * {@code value:N}. It is available for prediction and
 * can be replaced by an explicit NN definition before preparing training.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="modelRevision"}
 */
public final class ModelRevision {
    private final ModelArtifact source;
    private final ModelStructure definition;
    private final ModelStructure authoredDefinition;
    private final String importDiagnostic;

    private ModelRevision(ModelArtifact source, ModelStructure definition, String importDiagnostic) {
        this(source, definition, null, importDiagnostic);
    }

    private ModelRevision(ModelArtifact source, ModelStructure definition, ModelStructure authoredDefinition,
                          String importDiagnostic) {
        this.source = source;
        this.definition = Objects.requireNonNull(definition, "definition");
        this.authoredDefinition = authoredDefinition;
        this.importDiagnostic = importDiagnostic;
    }

    /**
     * Opens a new revision from an admitted saved artifact. An authored source supplies its
     * hierarchy directly. A legacy candidate hierarchy must reproduce the inference computation
     * and state schema before it can be edited as NN.
     * Saved softplus, ELU and leaky ReLU layers can be verified against their original
     * expressions. Building a new revision uses the current differentiable expressions.
     * @param source stored model to use as the base of the new version
     * @return revision with a verified NN definition or a captured inference scope
     */
    public static ModelRevision open(ModelArtifact source) {
        Objects.requireNonNull(source, "source");
        var program = source.program();
        if (program.structuredInference().isPresent())
            throw new IllegalArgumentException("NN revisions require a tensor inference graph, not structured inference");
        if (program.source().isPresent()) {
            var authored = program.source().orElseThrow();
            var definition = authoredDefinition(authored.structure(), producers(authored.graph()));
            return new ModelRevision(source, definition, definition, "");
        }
        var structure = program.structure();
        if (structure.isPresent() && !structure.orElseThrow().layer().kind().equals("Captured")) {
            try {
                ModelStructure definition = RevisionModels.importDefinition(source);
                if (RevisionModels.matchesInference(definition, source.program().inference()))
                    return new ModelRevision(source, definition, "");
                return captured(source, "The declared NN hierarchy does not reproduce the saved inference graph.");
            } catch (RuntimeException failure) {
                return captured(source, "NN import: " + failure.getMessage());
            }
        }
        return captured(source, "The saved computation is available as a captured inference block.");
    }

    private static ModelRevision captured(ModelArtifact source, String diagnostic) {
        return new ModelRevision(source, RevisionModels.capturedDefinition(source), diagnostic);
    }

    /**
     * Starts with direct connections from every input to its corresponding output.
     * @param inputs ordered public data inputs
     * @param precision precision policy for layers added to this definition
     * @return new editable definition
     */
    public static ModelRevision create(List<TensorDescriptor> inputs, PrecisionPolicy precision) {
        return new ModelRevision(null, RevisionModels.empty(inputs, precision), "");
    }

    /** {@return the current immutable definition including declared layer and port metadata} */
    public ModelStructure definition() { return definition; }

    /** {@return the reason for using captured inference, or the empty string for an NN import} */
    public String importDiagnostic() { return definition.layer().kind().equals("Captured") ? importDiagnostic : ""; }

    /**
     * Creates a revision draft over the same base state. Descriptors in the draft are hints
     * for the editor; shape and state inference runs on {@link #build}.
     * @param next edited definition in the existing NN hierarchy representation
     * @return revision with the edited definition
     */
    public ModelRevision withDefinition(ModelStructure next) {
        return new ModelRevision(source, next, authoredDefinition, importDiagnostic);
    }

    /**
     * Builds without a runtime. An unchanged authored definition retains the saved phases and
     * state when requested. Computation edits capture a new inference phase; fresh initializers
     * are used only for new slots or when not retaining values.
     * @param reuseState whether to carry compatible model values into the new version
     * @return cold result suitable for inspection, saving, or preparing training
     * @throws IllegalArgumentException if the definition or its connections cannot be built
     */
    public Built build(boolean reuseState) {
        if (source != null && source.program().source().isPresent())
            return buildAuthored(source.program().source().orElseThrow(), reuseState);
        if (definition.layer().kind().equals("Captured")) {
            if (!reuseState && source != null && !source.program().inference().schema().entries().isEmpty())
                throw new IllegalArgumentException("A captured block needs its saved state. Define NN layers to initialize fresh values.");
            var artifact = retainInferencePorts(RevisionModels.capturedArtifact(source, definition), true);
            return new Built(null, artifact, artifact.state().schema().entries(), List.of(), false);
        }
        Model model = RevisionModels.build(definition);
        var initialization = RevisionModels.initialize(model, source, reuseState);
        var original = source == null ? null : source.program();
        var artifact = retainInferencePorts(RevisionCapture.inference(initialization.model(), initialization.state(),
                original == null ? Map.of() : original.dimensions(),
                original == null ? Optional.empty() : original.metadata()), false);
        return new Built(initialization.model(), artifact, initialization.retained(), initialization.initialized(),
                source != null);
    }

    private Built buildAuthored(Model.Source authored, boolean reuseState) {
        var original = source.program();
        var originalTree = authored.structure();
        Model.Source next = authored;
        boolean editedComputation = false;
        if (!definition.equals(authoredDefinition)) {
            var graph = authored.graph();
            var edits = new HashMap<Integer, GraphNode>();
            var nextTree = editAuthoredUse(originalTree, definition, producers(graph), edits);
            editedComputation = !edits.isEmpty();
            if (nextTree != originalTree || editedComputation) {
                var computation = authored.computation();
                if (editedComputation) {
                    var nodes = new ArrayList<>(graph.nodes());
                    edits.forEach(nodes::set);
                    var edited = new Graph(graph.values(), nodes, graph.inputs(), graph.outputs());
                    var capture = new CapturedGraph(edited, computation.graph().forwardOutputs(), List.of());
                    computation = new StatefulGraph(capture, computation.schema(), computation.bindings(), computation.forwardOutputCount());
                }
                next = new Model.Source(computation, nextTree, authored.precision(), authored.inputs(),
                        authored.outputNames(), authored.modeInputIndex(), authored.stateSlots());
            }
        }

        var schema = next.computation().schema();
        StateSnapshot values;
        if (reuseState) {
            values = source.state().project(schema);
        } else {
            var initial = new HashMap<String, byte[]>();
            for (var entry : schema.entries()) {
                var recipe = next.stateSlots().get(entry.name()).initialization().orElseThrow(() ->
                        new IllegalArgumentException("No authored initializer for state: " + entry.name()));
                initial.put(entry.name(), switch (recipe) {
                    case Model.InitializationRecipe.Rng rng -> Initializers.rng().initialize(entry, rng.seed());
                });
            }
            values = StateSnapshot.of(schema, initial);
        }
        var model = Model.fromSource(next, values);
        ModelArtifact artifact;
        if (reuseState && !editedComputation) {
            if (next == authored) {
                artifact = source;
            } else {
                // A presentation edit does not choose new phases or a new training trajectory.
                var program = new ModelProgram(original.tensorInference(), original.training(), original.dimensions(),
                        original.evaluation(), Optional.empty(), original.portNames(), original.metadata(),
                        original.inputDefaults(), original.annotations(), original.structuredInference(),
                        original.statefulTraining(), Optional.of(next), original.phaseOrigins());
                ProgramCodec.requirePhaseOrigins(program);
                artifact = new ModelArtifact(program, source.state(), source.storedValues(), source.runSection());
            }
        } else {
            artifact = retainInferencePorts(RevisionCapture.inference(model, values, original.dimensions(),
                    original.metadata()), false);
        }
        return new Built(model, artifact, reuseState ? schema.entries() : List.of(),
                reuseState ? List.of() : schema.entries(), false);
    }

    private static Map<ValueId, GraphNode> producers(Graph graph) {
        var producers = new HashMap<ValueId, GraphNode>();
        for (var node : graph.nodes())
            for (var result : node.outputs()) producers.put(result, node);
        return producers;
    }

    private static ModelStructure authoredDefinition(ModelStructure use, Map<ValueId, GraphNode> producers) {
        var attributes = use.attributes();
        var dropout = dropout(use, producers);
        if (dropout != null) {
            attributes = new HashMap<>(attributes);
            attributes.put("probability", Double.toString(dropout.probability()));
        }
        return new ModelStructure(use.layer(), use.children().stream().map(child -> authoredDefinition(child, producers)).toList(),
                attributes, use.useId(), use.stateUses(), use.anchor());
    }

    private static ModelStructure editAuthoredUse(ModelStructure use, ModelStructure draft,
                                                  Map<ValueId, GraphNode> producers, Map<Integer, GraphNode> edits) {
        var layer = use.layer();
        var desired = draft.layer();
        if (!layer.kind().equals(desired.kind()) || !layer.inputs().equals(desired.inputs())
                || !layer.outputs().equals(desired.outputs()) || !layer.stateNames().equals(desired.stateNames())
                || use.children().size() != draft.children().size()
                || draft.useId().isPresent() && !use.useId().equals(draft.useId())
                || draft.anchor().isPresent() && !use.anchor().equals(draft.anchor())
                || !draft.stateUses().isEmpty() && !use.stateUses().equals(draft.stateUses()))
            throw new IllegalArgumentException("Cannot replace authored computation through the hierarchy at " + layer.name());

        var attributes = draft.attributes();
        var dropout = dropout(use, producers);
        if (dropout != null && attributes.containsKey("probability")) {
            double probability = Double.parseDouble(attributes.get("probability"));
            if (Double.compare(probability, dropout.probability()) != 0)
                edits.put(dropout.call().id().value(), dropout.withProbability(probability));
            attributes = new HashMap<>(attributes);
            if (use.attributes().containsKey("probability")) attributes.put("probability", use.attributes().get("probability"));
            else attributes.remove("probability");
        }
        if (!use.attributes().equals(attributes))
            throw new IllegalArgumentException("Cannot edit authored attributes through the hierarchy at " + layer.name());

        var children = new ArrayList<ModelStructure>(use.children().size());
        boolean changed = !desired.equals(layer);
        for (int i = 0; i < use.children().size(); i++) {
            var child = use.children().get(i);
            var revised = editAuthoredUse(child, draft.children().get(i), producers, edits);
            children.add(revised);
            changed |= child != revised;
        }
        return changed ? new ModelStructure(desired, children, use.attributes(), use.useId(), use.stateUses(), use.anchor()) : use;
    }

    private static Dropout dropout(ModelStructure use, Map<ValueId, GraphNode> producers) {
        if (!use.layer().kind().equals("Dropout") || use.anchor().isEmpty()) return null;
        var anchor = use.anchor().orElseThrow();
        if (!anchor.region().isEmpty()) return null;
        var call = producers.get(anchor.result());
        if (call == null || !call.outputs().getFirst().equals(anchor.result())
                || !(call.operation() instanceof GraphOperation.If branch)) return null;
        var yes = branch.whenTrue();
        var output = yes.results().getFirst();
        for (var node : yes.graph().nodes()) {
            if (node.outputs().getFirst().equals(output) && node.operation() instanceof GraphOperation.Primitive primitive
                    && primitive.operation() instanceof StructuredOperation.Dropout operation)
                return new Dropout(call, branch, node, operation.probability());
        }
        return null;
    }

    private record Dropout(GraphNode call, GraphOperation.If branch, GraphNode draw, double probability) {
        GraphNode withProbability(double next) {
            var yes = branch.whenTrue();
            var graph = yes.graph();
            var nodes = new ArrayList<>(graph.nodes());
            nodes.set(draw.id().value(), new GraphNode(draw.id(),
                    new GraphOperation.Primitive(new StructuredOperation.Dropout(next)), draw.inputs(), draw.outputs()));
            var edited = new Graph(graph.values(), nodes, graph.inputs(), graph.outputs());
            var region = new GraphRegion(edited, yes.results(), yes.residuals());
            return new GraphNode(call.id(), new GraphOperation.If(region, branch.whenFalse()), call.inputs(), call.outputs());
        }
    }

    private ModelArtifact retainInferencePorts(ModelArtifact artifact, boolean captured) {
        if (source == null) return artifact;
        var original = source.program();
        var program = artifact.program();
        if (original.portNames().isPresent()) {
            var names = original.portNames().orElseThrow();
            var inputs = program.inputNames();
            var outputs = program.outputNames();
            if (inputs.size() == names.inputs().size() || outputs.size() == names.outputs().size()) {
                program = program.withPortNames(inputs.size() == names.inputs().size() ? names.inputs() : inputs,
                        outputs.size() == names.outputs().size() ? names.outputs() : outputs);
            }
        }
        // Captured revisions only reproject outputs. A new NN graph has no declared link to the old defaults.
        if (!original.inputDefaults().isEmpty() && (captured || program.inference().equals(original.inference()))) {
            program = program.withInputDefaults(original.inputDefaults());
        }
        if (original.annotations().isPresent() && (captured || program.inference().equals(original.inference()))) {
            var annotations = original.annotations().orElseThrow();
            if (captured && annotations.exportGraph().isPresent()) {
                var physical = program.inference().graph().graph().outputs();
                var retained = annotations.exportGraph().orElseThrow();
                if (!retained.outputs().equals(physical)) {
                    var projection = new Graph(retained.values(), retained.nodes(), retained.inputs(), physical);
                    annotations = new GraphAnnotations(annotations.nodes(), annotations.configurations(), Optional.of(projection));
                }
            }
            program = program.withAnnotations(annotations);
        }
        return program == artifact.program() ? artifact : new ModelArtifact(program, artifact.state(), artifact.storedValues());
    }

    /**
     * Admitted inference artifact, optional symbolic NN model and model-state transfer report.
     */
    public static final class Built {
        private final Model model;
        private final ModelArtifact artifact;
        private final List<StateEntry> retained, initialized;
        private final boolean fromSavedArtifact;

        private Built(Model model, ModelArtifact artifact, List<StateEntry> retained, List<StateEntry> initialized,
                      boolean fromSavedArtifact) {
            this.model = model;
            this.artifact = artifact;
            this.retained = List.copyOf(retained);
            this.initialized = List.copyOf(initialized);
            this.fromSavedArtifact = fromSavedArtifact;
        }

        /** {@return symbolic NN model with initialization bound to the revision's host state, if defined} */
        public Optional<Model> model() { return Optional.ofNullable(model); }
        /** {@return the artifact for this revision, with only phases valid for its definition} */
        public ModelArtifact artifact() { return artifact; }
        /** {@return exact compatible model state copied from the base artifact} */
        public List<StateEntry> retained() { return retained; }
        /** {@return newly initialized model state} */
        public List<StateEntry> initialized() { return initialized; }

        /**
         * Captures a fresh optimizer program plus loss metrics for training and validation.
         * The training ABI is the model inputs followed by one target. All arguments and the
         * returned loss tensor are symbolic. The mean of the loss tensor is the objective.
         * @param output index of the model output used by the loss
         * @param target descriptor of the supervised target input
         * @param losses symbolic unreduced losses of the selected prediction and target
         * @param optimizer optimizer for the new training program
         * @return trainable artifact with initial optimizer state and the revision's model values
         * @throws IllegalStateException if the revision has no NN definition or that definition
         *         comes from a saved artifact and requires explicit selection for training
         */
        public ModelArtifact prepareTraining(int output, TensorDescriptor target,
                                             BiFunction<Tensor, Tensor, Tensor> losses, Optimizer optimizer) {
            return prepareTraining(output, target, losses, optimizer, false);
        }

        /**
         * Captures a new training program using the revision's current NN definition.
         * For an imported model, choosing this definition explicitly acknowledges that
         * a matching saved prediction graph does not establish the original training behavior.
         * @param output index of the model output used by the loss
         * @param target descriptor of the supervised target input
         * @param losses symbolic unreduced losses of the selected prediction and target
         * @param optimizer optimizer for the new training program
         * @param useRevisionDefinition whether to explicitly use this NN definition for training
         * @return trainable artifact with fresh optimizer state
         * @throws IllegalStateException if the model requires an explicit training definition
         */
        public ModelArtifact prepareTraining(int output, TensorDescriptor target,
                                             BiFunction<Tensor, Tensor, Tensor> losses, Optimizer optimizer,
                                             boolean useRevisionDefinition) {
            if (model == null) throw new IllegalStateException("Replace the captured block with an NN definition to configure training.");
            if (fromSavedArtifact && !useRevisionDefinition)
                throw new IllegalStateException("Choose the current NN definition explicitly before preparing new training.");
            return RevisionCapture.training(model, artifact, output, target, losses, optimizer);
        }
    }
}
