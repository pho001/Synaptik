package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.RevisionCapture;
import io.github.pho001.synaptik.artifact.internal.RevisionModels;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.training.Optimizer;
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
 * <p>The definition uses the existing NN hierarchy. Standard sequential and nested layers
 * are reconstructed when their declared configuration reproduces the stored graph. A Wired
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
    private final String importDiagnostic;

    private ModelRevision(ModelArtifact source, ModelStructure definition, String importDiagnostic) {
        this.source = source;
        this.definition = Objects.requireNonNull(definition, "definition");
        this.importDiagnostic = importDiagnostic;
    }

    /**
     * Opens a new revision from an admitted saved artifact. A candidate NN hierarchy must
     * reproduce the inference computation and the state schema before it can be edited as NN.
     * Saved softplus, ELU and leaky ReLU layers can be verified against their original
     * expressions. Building a new revision uses the current differentiable expressions.
     * @param source stored model to use as the base of the new version
     * @return revision with a verified NN definition or a captured inference scope
     */
    public static ModelRevision open(ModelArtifact source) {
        Objects.requireNonNull(source, "source");
        if (source.program().structuredInference().isPresent())
            throw new IllegalArgumentException("NN revisions require a tensor inference graph, not structured inference");
        var structure = source.program().structure();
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
        return new ModelRevision(source, next, importDiagnostic);
    }

    /**
     * Checks the definition and captures a new inference artifact without a runtime. Fresh
     * initializers supply new or incompatible state. Only unchanged state declarations with
     * known corresponding layer identities can be copied from the base.
     * @param reuseState whether to carry compatible model values into the new version
     * @return cold result suitable for inspection, saving, or preparing training
     * @throws IllegalArgumentException if the definition or its connections cannot be built
     */
    public Built build(boolean reuseState) {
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
        /** {@return inference artifact including the edit definition} */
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
