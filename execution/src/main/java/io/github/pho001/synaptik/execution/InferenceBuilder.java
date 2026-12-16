package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;

import java.util.ArrayList;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Supplier;

/**
 * Cold model capture configuration; compiled sessions retain no frontend model or host values.
 *
 * <p>Compilation captures INFERENCE mode and owns the resulting code/state in a session. Fresh device initialization runs once, not per inference call; explicit state wins. Polymorphism uses bounded concrete compiled signatures with one logical state rather than dynamically shaped native code.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class InferenceBuilder {
    private final Execution execution;
    private final Model model;
    private StateSnapshot initial;
    private ShapeBindings shapes = ShapeBindings.empty();
    private int maxSpecializations = StatefulSpecializations.DEFAULT_CACHE_LIMIT;
    private boolean initializeOnDevice;

    /**
     * Executes symbolic initialization once; supplied state always takes precedence.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return this builder configured to evaluate fresh missing initializers once on the device
     */
    public InferenceBuilder initializeOnDevice() {
        execution.runtime().checkAccess();
        initializeOnDevice = true;
        return this;
    }

    /**
     * Limits the number of retained variants when the graph needs specialization (default eight).
     * This does not select a compilation mode.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param maxSpecializations positive upper bound on retained variants
     * @return this builder with the cache capacity set
     */
    public InferenceBuilder specializationLimit(int maxSpecializations) {
        if (maxSpecializations <= 0) throw new IllegalArgumentException("Specialization bound must be positive");
        this.maxSpecializations = maxSpecializations;
        return this;
    }

    InferenceBuilder(Execution execution, Model model) {
        this.execution = execution;
        this.model = model;
    }

    /**
     * Supplies exact model/inference bytes instead of fresh model initialization.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param values detached values whose named schema exactly matches the inference state declaration
     * @return this builder with fresh exact-schema model values recorded
     */
    public InferenceBuilder initialState(StateSnapshot values) {
        execution.runtime().checkAccess();
        initial = Objects.requireNonNull(values, "values");
        return this;
    }

    /**
     * Fixes named dimensions for lowering and subsequent concrete-signature admission.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @param shapes fixed named-dimension bindings used during concrete lowering and specialization admission
     * @return this builder with fixed named dimensions recorded
     */
    public InferenceBuilder shapes(ShapeBindings shapes) {
        execution.runtime().checkAccess();
        this.shapes = Objects.requireNonNull(shapes, "shapes");
        return this;
    }

    /**
     * Captures inference and opens its state. Static graphs compile immediately; graphs that need
     * input descriptors or shape values specialize on demand.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="inferenceAndFunctions"}
     * @return the owned compiled function/session, borrowing its runtime
     */
    public InferenceSession compile() {
        return execution.runtime().withOperation(() -> {
            var data = model.inputDescriptors().stream().map(Tensor::input).toList();
            var inputs = new ArrayList<>(data);
            for (var entry : model.schema().entries()) inputs.add(model.stateInputs().get(entry.name()));
            var outputs = model.forward(data, ForwardMode.INFERENCE).outputs();
            var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs),
                    model.schema(), model.stateInputs(), Map.of(), execution.trace());
            Supplier<DeviceState> initialization;
            if (initializeOnDevice && initial == null) {
                initialization = () -> DeviceInitialization.create(execution, model.schema(), model.schema(),
                        model.initializations(), null, Map.of());
            } else {
                StateSnapshot values = initial == null ? model.initialState() : initial;
                if (!model.schema().equals(values.schema())) {
                    throw new IllegalArgumentException("Initial values must exactly match the model schema");
                }
                initialization = () -> execution.runtime().uploadState(values);
            }
            var program = new ModelProgram(graph, Optional.empty(), shapes.dimensions(),
                    Optional.empty(), Optional.of(model.structure()));
            return ArtifactBuilder.compileInference(execution, program, initialization, shapes, maxSpecializations);
        });
    }
}
