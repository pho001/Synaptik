package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.tensor.Gradients;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataTypeRules;

import java.util.IdentityHashMap;
import java.util.List;
import java.util.Objects;

/**
 * Ordered symbolic derivative selections. Requests borrow frontend tensors; captured
 * results retain only graph metadata. Targets are floating and identity-distinct within
 * each request, not globally across requests. Gradient roles can share a captured value
 * with another gradient role or a forward publication.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="preparedGradients"}
 * @see CaptureRequest#fromGradients(List, Gradients, List)
 * @see GraphCapture#capture(CaptureRequest)
 */
public sealed interface GradientRequest {
    /**
     * Returns differentiation targets in stable publication order.
     * @return immutable nonempty list of distinct floating tensors
     */
    List<Tensor> targets();

    /**
     * Requests symbolic reverse-mode differentiation of a floating scalar loss.
     * Capture constructs the derivative set and selects targets in the supplied order;
     * constructing this record validates metadata but does not differentiate.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="preparedGradients"}
     * @param loss scalar floating expression differentiated during capture
     * @param targets nonempty identity-distinct floating targets
     * @see Prepared
     * @see CaptureRequest#withGradients(Tensor, List)
     */
    record Automatic(Tensor loss, List<Tensor> targets) implements GradientRequest {
        /**
         * Validates the scalar loss and snapshots target selection.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="preparedGradients"}
         * @param loss non-null floating scalar
         * @param targets nonempty identity-distinct floating tensors
         * @throws IllegalArgumentException if loss is nonscalar, dtype is invalid or targets are empty/duplicate
         * @throws NullPointerException if loss, targets or an element is null
         * @see CaptureRequest#withGradients(List, Tensor, List)
         */
        public Automatic {
            Objects.requireNonNull(loss, "loss");
            DataTypeRules.requireFloating(loss.descriptor().dataType(), "gradient loss");
            if (loss.descriptor().shape().rank() != 0) {
                throw new IllegalArgumentException("gradient loss must be scalar");
            }
            targets = snapshotTargets(targets);
        }
    }

    /**
     * Selects already constructed derivatives without running differentiation again.
     * This also permits capture of derivatives built from a previous derivative expression.
     * During capture, each target is selected through {@link Gradients#get(Tensor)} in
     * list order. Construction does not check membership in the derivative set.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="preparedGradients"}
     * @param gradients existing symbolic derivative set
     * @param targets nonempty identity-distinct floating targets
     * @see CaptureRequest#fromGradients(List, Gradients, List)
     * @see Automatic
     */
    record Prepared(Gradients gradients, List<Tensor> targets) implements GradientRequest {
        /**
         * Snapshots target selection while borrowing the existing derivative set.
         * Target lookup is deferred to capture; this constructor does not rebuild derivatives.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="preparedGradients"}
         * @param gradients non-null prepared derivatives
         * @param targets nonempty identity-distinct floating tensors
         * @throws IllegalArgumentException if targets are empty, duplicate or nonfloating
         * @throws NullPointerException if gradients, targets or an element is null
         * @see Gradients#get(Tensor)
         * @see CaptureRequest#fromGradients(List, Gradients, List)
         */
        public Prepared {
            Objects.requireNonNull(gradients, "gradients");
            targets = snapshotTargets(targets);
        }
    }

    private static List<Tensor> snapshotTargets(List<Tensor> targets) {
        List<Tensor> snapshot = List.copyOf(targets);
        if (snapshot.isEmpty()) throw new IllegalArgumentException("gradient targets must not be empty");
        var seen = new IdentityHashMap<Tensor, Boolean>();
        for (Tensor target : snapshot) {
            DataTypeRules.requireFloating(target.descriptor().dataType(), "gradient target");
            if (seen.put(target, Boolean.TRUE) != null) {
                throw new IllegalArgumentException("duplicate gradient target");
            }
        }
        return snapshot;
    }
}
