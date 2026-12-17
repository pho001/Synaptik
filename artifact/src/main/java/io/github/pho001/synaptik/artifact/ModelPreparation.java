package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.RevisionCapture;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.training.Optimizer;
import io.github.pho001.synaptik.training.schedule.LearningRateSchedule;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.BiFunction;

/**
 * Freezes a symbolic model and caller-supplied host values without compiling or opening a runtime.
 * Prepared artifacts retain captured graphs, not their symbolic callbacks.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="hostTrainingPreparation"}
 */
public final class ModelPreparation {
    private ModelPreparation() {}

    /**
     * Captures read-only inference and retains the exact supplied model values.
     * No model initializer runs.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="hostTrainingPreparation"}
     * @param model symbolic model definition
     * @param values detached host values matching the entire model schema exactly
     * @return inference-only artifact, including the model's inspection structure
     * @throws IllegalArgumentException if the values do not match the model schema
     */
    public static ModelArtifact inference(Model model, StateSnapshot values) {
        requireModelValues(model, values);
        return RevisionCapture.inference(model, values, Map.of(), Optional.empty());
    }

    /**
     * Captures the training objective, read-only inference, and optional read-only evaluation.
     * The model's trainable selection receives optimizer updates; explicit training-mode model
     * updates are preserved. Supplied model values are kept bit-for-bit and auxiliary training
     * slots are initialized afresh on the host. This does not resume a training checkpoint.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="hostTrainingPreparation"}
     * @param model symbolic model definition with at least one selected trainable parameter
     * @param values detached host values matching the entire model schema exactly
     * @param training training-mode objective and optional metric publications
     * @param evaluation optional inference-mode metric program with its own appended target input
     * @param optimizer optimizer for the selected parameters
     * @param accumulation whether to capture persistent SUM-gradient accumulation controls
     * @param schedule optional learning-rate policy indexed by accepted optimizer updates
     * @return artifact with frozen programs and complete fresh training state
     * @throws IllegalArgumentException if a schema, output index, objective or captured program is invalid
     */
    public static ModelArtifact training(Model model, StateSnapshot values, Objective training,
                                         Optional<Evaluation> evaluation, Optimizer optimizer, boolean accumulation,
                                         Optional<LearningRateSchedule> schedule) {
        requireModelValues(model, values);
        var phases = RevisionCapture.phases(model, training, evaluation, optimizer, model.trainableParameters(),
                List.of(), Optional.empty(), schedule, accumulation, TraceContext.disabled());
        var step = phases.training();
        var program = new ModelProgram(phases.inference(), Optional.of(step), Map.of(),
                phases.evaluation(), Optional.of(model.structure()));
        return new ModelArtifact(program, step.initialState(values));
    }

    /**
     * Selects one training-mode prediction and an additional target input after the model inputs.
     * All callbacks receive symbolic prediction then target with autocast disabled.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="hostTrainingPreparation"}
     * @param output zero-based model output index
     * @param target logical descriptor of the training target
     * @param loss callback returning a floating scalar objective
     * @param metrics named callbacks returning metric totals and counts, snapshotted in iteration order
     */
    public record Objective(int output, TensorDescriptor target, BiFunction<Tensor, Tensor, Tensor> loss,
                            Map<String, BiFunction<Tensor, Tensor, MetricValue>> metrics) {
        /**
         * Snapshots the training specification.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="hostTrainingPreparation"}
         * @param output zero-based model output index
         * @param target logical descriptor of the training target
         * @param loss symbolic floating scalar objective callback
         * @param metrics nonblank names mapped to symbolic metric callbacks, in publication order
         */
        public Objective {
            Objects.requireNonNull(target, "target");
            Objects.requireNonNull(loss, "loss");
            metrics = copyMetrics(metrics);
        }
    }

    /**
     * Selects one inference-mode prediction and an additional target input after the model inputs.
     * Its output selection, target descriptor and metrics can differ from training's. Callbacks
     * receive symbolic prediction then target with autocast disabled.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="hostTrainingPreparation"}
     * @param output zero-based model output index
     * @param target logical descriptor of the evaluation target
     * @param metrics nonempty named callbacks returning metric totals and counts, snapshotted in iteration order
     */
    public record Evaluation(int output, TensorDescriptor target,
                             Map<String, BiFunction<Tensor, Tensor, MetricValue>> metrics) {
        /**
         * Snapshots the read-only evaluation specification.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="hostTrainingPreparation"}
         * @param output zero-based model output index
         * @param target logical descriptor of the evaluation target
         * @param metrics nonempty set of nonblank names mapped to symbolic metric callbacks, in publication order
         */
        public Evaluation {
            Objects.requireNonNull(target, "target");
            metrics = copyMetrics(metrics);
            if (metrics.isEmpty()) throw new IllegalArgumentException("evaluation requires metrics");
        }
    }

    private static void requireModelValues(Model model, StateSnapshot values) {
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(values, "values");
        if (!model.schema().equals(values.schema())) {
            throw new IllegalArgumentException("Values must exactly match the model schema");
        }
    }

    private static Map<String, BiFunction<Tensor, Tensor, MetricValue>> copyMetrics(
            Map<String, BiFunction<Tensor, Tensor, MetricValue>> metrics) {
        if (metrics.isEmpty()) return Map.of();
        var snapshot = new LinkedHashMap<String, BiFunction<Tensor, Tensor, MetricValue>>();
        metrics.forEach((name, callback) -> {
            Objects.requireNonNull(name, "metric name");
            if (name.isBlank()) throw new IllegalArgumentException("Metric name must not be blank");
            snapshot.put(name, Objects.requireNonNull(callback, "metric callback: " + name));
        });
        return Collections.unmodifiableMap(snapshot);
    }
}
