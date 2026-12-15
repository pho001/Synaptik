package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.graph.specialization.GraphSpecializer;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Artifact-backed input admission using the same specialization path as a live training session.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class ArtifactInputValidation {
    private ArtifactInputValidation() {}

    /**
     * Validates the complete transient ABI, including targets, without native code or state mutation.
     * Checks intermediate shapes and state bindings when descriptors suffice for specialization.
     * A session checks value-dependent shapes when it receives the inputs.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param model detached frozen inference/training program and complete matching named values
     * @param actual ordered concrete logical input descriptors to admit without execution or compilation
     * @param validation true to admit the frozen read-only evaluation ABI, false to admit training inputs including targets; synthetic accumulation control is supplied internally
     */
    public static void validate(ModelArtifact model, List<TensorDescriptor> actual, boolean validation) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(actual, "actual");
        var program = model.program();
        var graph = validation
                ? program.evaluation().orElseThrow(() -> new IllegalArgumentException(
                        "Validation requires an artifact with a stored evaluation graph and named metrics")).graph()
                : program.training().orElseThrow(() -> new IllegalArgumentException(
                        "Training requires a captured training program")).graph();
        var expected = StatefulSpecializations.descriptors(graph);
        List<TensorDescriptor> controlled = actual;
        if (!validation && program.training().orElseThrow().accumulationClear().isPresent()) {
            // TrainingSession supplies this captured control input, never the dataset.
            var withMode = new ArrayList<>(actual);
            withMode.add(expected.getLast());
            controlled = withMode;
        }
        var bindings = ShapeBindings.infer(expected, controlled, new ShapeBindings(program.dimensions()));
        if (!StatefulSpecializations.requiresRuntime(graph)) {
            new StatefulGraph(GraphSpecializer.specialize(graph.graph(), bindings),
                    graph.schema(), graph.bindings(), graph.forwardOutputCount());
        }
    }
}
